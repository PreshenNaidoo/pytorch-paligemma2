import torch
import torch.nn as nn
import torch.nn.functional as F

from typing import Dict, List, Tuple

from utils import KVCache, softcap

'''
There are two cases:
Field is missing from paligemma2_weights/config.json: Hugging Face uses the default declared in Gemma2Config.
Field is present in paligemma2_weights/config.json: its value overrides the default.
'''

class Gemma2Config:
    vocab_size: int = 257216
    hidden_size: int = 2304
    intermediate_size: int = 9216
    head_dim: int = 256    
    num_attention_heads: int = 8
    num_key_value_heads: int = 4
    num_hidden_layers: int = 26
    num_image_tokens: int = 256
    query_pre_attn_scalar: int = 256
    sliding_window: int = 4096
    attn_logit_softcapping: float | None = 50.0
    final_logit_softcapping: float | None = 30.0
    eos_token_id: List = [1, 107]
    pad_token_id = None
    rms_norm_eps: float = 1e-6
    attention_dropout: float = 0.0
    attention_bias: bool = False

class Gemma2RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(hidden_size))

    def forward(self, x: torch.Tensor):
        rms = torch.sqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        output = x / rms
        output = output * (1.0 + self.weight.float())
        return output.type_as(x)


def build_rope(hidden_states: torch.Tensor,
               position_ids: torch.LongTensor,
               head_dim: int,
               base=10000):

    pair_positions = torch.arange(start=0, end=head_dim, step=2, device=hidden_states.device, dtype=torch.float32)
    inverse_frequencies = 1.0 / (base ** (pair_positions / head_dim))

    angles = position_ids.to(hidden_states.device)[..., None].float() * inverse_frequencies[None, None, :]
    # [batch, sequence_length, 1] * [1, 1, head_dim / 2]  → [batch, sequence_length, head_dim / 2]
    angles = torch.cat([angles, angles], dim=-1)

    return (angles.cos().unsqueeze(1).to(hidden_states.dtype),
            angles.sin().unsqueeze(1).to(hidden_states.dtype))
    

def rotate_half(x: torch.Tensor):
    first_half, second_half = x.chunk(chunks=2, dim=-1)
    x_rotated = torch.cat([-second_half, first_half], dim=-1)
    return x_rotated

def apply_rope(queries: torch.Tensor,
               keys: torch.Tensor,
               cos_angles: torch.Tensor,
               sin_angles: torch.Tensor):
    q = (cos_angles * queries) + (rotate_half(queries) * sin_angles)
    k = (cos_angles * keys) + (rotate_half(keys) * sin_angles)
    return q, k


class Gemma2MLP(nn.Module):
    def __init__(self, config: Gemma2Config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        # For a linear layer, bias=False means it computes Wx instead of Wx + b
        # In Gemma 2, the attention and MLP projections follow an architecture designed 
        # without those bias terms. The model already has other ways to shift and reshape 
        # its activations, so the extra parameters were not part of its design. Omitting 
        # them also saves a small amount of memory and computation.

    def forward(self, x):
        gate = self.gate_proj(x)
        value = self.up_proj(x)
        output = F.gelu(gate, approximate="tanh") * value
        proj = self.down_proj(output)
        return proj

class Gemma2Attention(nn.Module):
    def __init__(self, config: Gemma2Config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = config.query_pre_attn_scalar ** -0.5
        self.attention_dropout = config.attention_dropout
        self.attn_logit_softcapping = config.attn_logit_softcapping        

        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias)    

    def forward(self,
                hidden_states: torch.Tensor,
                position_embeddings: Tuple[torch.Tensor, torch.Tensor] | None = None,
                attention_mask: torch.Tensor | None = None,
                kv_cache: KVCache | None = None,
                ) -> Tuple[torch.Tensor, torch.Tensor]:

        batch_size, seq_len, embed_dim = hidden_states.shape

        queries = self.q_proj(hidden_states).view(batch_size, seq_len, -1, self.head_dim) # out -> # [batch_size, seq_len, num_heads, head_dim]
        keys = self.k_proj(hidden_states).view(batch_size, seq_len, -1, self.head_dim)
        values = self.v_proj(hidden_states).view(batch_size, seq_len, -1, self.head_dim)

        queries = queries.permute(0, 2, 1, 3)  # out -> [batch_size, num_heads, seq_len, head_dim]
        keys = keys.permute(0, 2, 1, 3)
        values = values.permute(0, 2, 1, 3)

        cos_angles, sin_angles = position_embeddings
        queries, keys = apply_rope(queries, keys, cos_angles, sin_angles)

        if kv_cache is not None:
            keys, values = kv_cache.update(keys, values, self.layer_idx)

        # group query attention (GQA)
        # Repeat the key and values to match the number of heads of the query
        keys = torch.repeat_interleave(keys, repeats=self.num_key_value_groups, dim=1)
        values = torch.repeat_interleave(values, repeats=self.num_key_value_groups, dim=1)

        # Perform the calculation as usual, Q * K^T / sqrt(head_dim).
        scores = queries @ keys.transpose(-2, -1) # out -> [batch_size, num_heads, seq_len, seq_len]
        scores = scores * self.scaling

        # Softcapping applies cap * tanh(score / cap) to each attention score.
        # Small scores change little, while very large positive or negative
        # scores approach +/-cap instead of growing without bound. This keeps
        # the attention softmax from becoming too sharply concentrated.
        if self.attn_logit_softcapping is not None:
            scores = softcap(scores, self.attn_logit_softcapping)

        # Here, attention_mask is an additive mask: allowed positions contain 0, and blocked positions 
        # contain a very large negative number.
        # It has 0 where attention is allowed and a very negative value where attention is blocked.
        # Adding it leaves allowed scores alone and makes blocked scores effectively zero after softmax.
        # masked_fill could do the same job, but it would need a Boolean mask and a fill value, which would 
        # require more memory and computation. Adding the mask is more efficient.        
        if attention_mask is not None:
            scores = scores + attention_mask

        # Compute attention weights and apply dropout.
        attn_weights = torch.softmax(scores, dim=-1, dtype=torch.float32).to(queries.dtype)
        attn_weights = F.dropout(attn_weights, self.attention_dropout, training=self.training)

        # Apply the attention weights to the values. The result is a weighted sum of the values.
        attn_output = attn_weights @ values
        attn_output = attn_output.permute(0, 2, 1, 3)
        attn_output = attn_output.reshape(batch_size, seq_len, -1).contiguous()
        attn_output = self.o_proj(attn_output)        

        return attn_output, attn_weights


class Gemma2DecoderLayer(nn.Module):
    def __init__(self, config: Gemma2Config, layer_idx: int):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.self_attn = Gemma2Attention(config=config, layer_idx=layer_idx)
        self.mlp = Gemma2MLP(config)
        self.input_layernorm = Gemma2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Gemma2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.pre_feedforward_layernorm = Gemma2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_feedforward_layernorm = Gemma2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self,
                hidden_states: torch.Tensor,
                position_embeddings: Tuple[torch.Tensor, torch.Tensor] | None = None,
                attention_mask: torch.Tensor | None = None,                
                kv_cache: KVCache | None = None,
                ) -> torch.Tensor:

        residule = hidden_states

        # With two pre-norms, attention and the MLP can control both the direction 
        # and the size of their proposed changes.
        # Why use this instead of the common two? 
        # It gives the model more control over activation scale, which can help 
        # keep a deep network stable during training.
        # With four norms, each proposed change is normalized before it is added.
        # So the MLP can still change what it adds, but it has less direct control 
        # over the update’s overall size. That may make training more stable, but 
        # it can also restrict a useful way for the model to represent information. 
        # The extra norms are therefore a tradeoff: they change the computation, 
        # rather than simply making the same computation safer.
        # Even with four norms, the residual path itself still stays direct, so 
        # information and gradients can still pass through it. That direct route 
        # is a major reason pre-norm layouts are easier to train when stacked deeply.

        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(hidden_states=hidden_states,
                                       position_embeddings=position_embeddings,
                                       attention_mask=attention_mask,                                       
                                       kv_cache=kv_cache,)
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = residule + hidden_states

        residule = hidden_states
        hidden_states = self.pre_feedforward_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.post_feedforward_layernorm(hidden_states)
        hidden_states = residule + hidden_states

        return hidden_states
        

class Gemma2Model(nn.Module):
    def __init__(self, config: Gemma2Config):
        super().__init__()
        self.config = config
        self.padding_idx = None
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(self.vocab_size, embedding_dim=config.hidden_size, padding_idx=config.pad_token_id)
        self.layers = nn.ModuleList([Gemma2DecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)])
        self.norm = Gemma2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)    

    def forward(self,
                attention_masks: Dict[str, torch.Tensor],
                position_ids: torch.LongTensor | None = None,
                kv_cache: KVCache | None = None,
                inputs_embeds: torch.Tensor | None = None,
                ):

        hidden_states = inputs_embeds
        # Scale token embeddings by sqrt(hidden_size) before the decoder layers.
        # The embedding table's vectors can have small values. Multiplying by
        # sqrt(hidden_size) sets their scale before they enter the decoder layers.
        hidden_states = hidden_states * torch.tensor(self.config.hidden_size ** 0.5)
        
        if position_ids is None:
            raise ValueError("position_ids must be provided")
                    
        position_embeddings = build_rope(hidden_states, position_ids, self.config.head_dim)
        
        for layer_idx, decoder_layer in enumerate(self.layers):

            # Use both, alternating by decoder layer. For Gemma 2, layer 0 uses 
            # sliding-window attention, layer 1 uses full attention, layer 2 uses sliding-window 
            # attention, and so on.
            mask_type = "sliding_attention" if layer_idx % 2 == 0 else "full_attention"

            hidden_states = decoder_layer(hidden_states,
                                          attention_mask=attention_masks[mask_type],
                                          position_embeddings = position_embeddings,
                                          kv_cache=kv_cache)

        hidden_states = self.norm(hidden_states)

        return hidden_states, kv_cache


class Gemma2ForCausalLM(nn.Module):
    def __init__(self, config: Gemma2Config):
        super().__init__()
        self.config = config
        self.model = Gemma2Model(config)

    def get_input_embeddings(self):
            return self.model.embed_tokens

    def forward(
        self,
        attention_masks: Dict[str, torch.Tensor],
        inputs_embeds: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        kv_cache: KVCache | None = None,
    ) -> Tuple[torch.Tensor, KVCache | None]:
        
        hidden_states, kv_cache = self.model(            
            inputs_embeds=inputs_embeds,
            attention_masks=attention_masks,
            position_ids=position_ids,
            kv_cache=kv_cache,
        )
        # Weight tying: This ties the output projection to the input embeddings.
        # On input, embed_tokens(input_ids) selects rows from that table to turn 
        # token IDs into vectors.
        # On output, F.linear uses the same table as a matrix to turn each hidden 
        # vector into one score per vocabulary token.
        # F.linear uses that existing table; it does not create another weight matrix.
        # This checkpoint has no separate lm_head.weight to load.
        logits = F.linear(hidden_states, self.model.embed_tokens.weight)
        if self.config.final_logit_softcapping is not None:
            logits = softcap(logits, self.config.final_logit_softcapping)
        return logits, kv_cache
