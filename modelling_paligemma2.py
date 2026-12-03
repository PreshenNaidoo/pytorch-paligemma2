import torch
import torch.nn as nn
import torch.nn.functional as F

from modelling_siglip import SiglipVisionConfig, SiglipVisionTower
from modelling_gemma2 import Gemma2Config, Gemma2ForCausalLM
from utils import KVCache, softcap, create_bidir_sliding_window_mask

from PIL import Image


class PaliGemmaConfig:
    image_token_index: int = 257152
    bos_token_id: int = 2
    eos_token_id: int = 1
    num_hidden_layers: int = 26
    pad_token_id: int = 0
    projection_dim: int = 2304
    vision_config: SiglipVisionConfig = SiglipVisionConfig()
    text_config: Gemma2Config = Gemma2Config()



class PaliGemma2MultiModalProjector(nn.Module):
    def __init__(self, config: PaliGemmaConfig):
        super().__init__()
        self.linear = nn.Linear(config.vision_config.hidden_size, config.projection_dim)

    def forward(self, image_features):
        # [Batch_Size, Num_Patches, Embed_Dim] -> [Batch_Size, Num_Patches, Projection_Dim]
        hidden_states = self.linear(image_features)
        return hidden_states


class PaliGemma2ForConditionalGeneration(nn.Module):
    '''
        “Conditional generation” means the model generates text conditioned on an input. 
        In this case, the input is an image plus a text prompt, and the generated tokens depend on both.
        For example, given an image and the prompt “Describe this image,” PaliGemma generates a description.
    '''

    def __init__(self, config: PaliGemmaConfig):
        super().__init__()
        self.config = config
        self.vision_tower = SiglipVisionTower(config.vision_config)
        self.multi_modal_projector = PaliGemma2MultiModalProjector(config)
        self.vocab_size = config.text_config.vocab_size
        self.language_model = Gemma2ForCausalLM(config.text_config)
        

    def get_image_features(self, pixel_values: torch.Tensor):
            image_features = self.vision_tower(pixel_values)
            proj_image_features = self.multi_modal_projector(image_features)
            return proj_image_features

    def forward(self,
                input_ids: torch.LongTensor,
                pixel_values: torch.Tensor | None = None,
                attention_mask: torch.Tensor | None = None,
                token_type_ids: torch.LongTensor | None = None,
                kv_cache: KVCache | None = None):

        # attention_mask says whether a position contains a real token: 1 means real, 0 means padding.
        # token_type_ids says how a real token participates in PaliGemma’s attention pattern: 0 means 
        # part of the bidirectional prefix, 1 means part of the generated suffix.
        # We will handle this in the future.
        # Example with prefix tokens P0, P1, P2 and answer tokens A0, A1.
        # 'P' tokens have token_type_id 0; 'A' tokens have token_type_id 1.
        # Each row is a query; each column is a key. 'X' means visible, '.' means blocked.
        # The prefix can see all of itself, but it cannot see answer tokens.
        # In a full-attention layer, each answer token sees the prefix and earlier answers:
        #              P0 P1 P2 A0 A1  <- keys
        # query P0      X  X  X  .  .
        # query P1      X  X  X  .  .
        # query P2      X  X  X  .  .
        # query A0      X  X  X  X  .
        # query A1      X  X  X  X  X
        # In a sliding-attention layer with window size 2, answer tokens see
        # only themselves and the preceding token. The prefix remains bidirectional:
        #              P0 P1 P2 A0 A1  <- keys
        # query P0      X  X  X  .  .
        # query P1      X  X  X  .  .
        # query P2      X  X  X  .  .
        # query A0      .  .  X  X  .
        # query A1      .  .  .  X  X

        if input_ids.shape[0] != 1:
            raise ValueError("This implementation currently supports batch size 1")
        
        if attention_mask is not None and not torch.all(attention_mask == 1):
            raise ValueError("Padding is not supported yet")  

        # input_ids has shape [batch_size, sequence_length]. Each element is one integer token ID.
        # input_ids came from a PaliGemma processor. It contains one image-placeholder token ID for 
        # each image patch—256.  The sequence might look like:
        # [257152, 257152, 257152, ... 256 times ..., prompt token, prompt token]
        # Those image-placeholder 257152 IDs reserve positions in the sequence. This forward pass 
        # replaces their ordinary token embeddings with the 256 vectors from SigLIP        

        # 1. Look up a vector for each token ID, including the image placeholders.
        inputs_embeds = self.language_model.get_input_embeddings()(input_ids) # shape: [batch_size, seq_length, hidden_size]

        # 2. Encode and project image patches so they can then replace the placeholder vectors.
        if pixel_values is not None:            
            image_embeds = self.get_image_features(pixel_values)
            # Gemma 2 later multiplies every input vector by sqrt(hidden_size).
            # Text embeddings need that scaling, but projected image vectors do not.
            # Divide the image vectors here so that later multiplication cancels out.
            image_embeds = image_embeds / (self.config.text_config.hidden_size ** 0.5)
            image_mask = input_ids == self.config.image_token_index  # [batch, sequence]

            if not torch.all(image_mask.sum(dim=1) == image_embeds.shape[1]):
                raise ValueError("Each image needs one placeholder per image patch")

            batch_size, num_image_patches, hidden_size = image_embeds.shape
            image_vectors = image_embeds.reshape(batch_size * num_image_patches, hidden_size)

            inputs_embeds = inputs_embeds.clone()
            inputs_embeds[image_mask] = image_vectors

        # 3. Assign a position to each token, continuing after cached tokens when present.
        # Example: 256 image tokens + 3 prompt tokens get positions 1..259.
        # The next generated token gets position 260 when those 259 tokens are cached.
        # PaliGemma uses 1-indexed positions
        batch_size, seq_len = input_ids.shape
        past_length = kv_cache.num_items() if kv_cache is not None else 0        
        position_ids = torch.arange(start=past_length + 1,
                                    end=past_length + seq_len + 1,
                                    device=input_ids.device).unsqueeze(0).expand(batch_size, -1)

        # 4. Build additive masks: 0 keeps an attention score; -inf hides that key.
        if past_length == 0:
            # First call (prefill): the image and prompt form a bidirectional prefix.
            # Every one of the seq_len queries can see all seq_len prefix keys.
            # Shape [batch, 1, queries, keys]; the 1 shares the mask across heads.
            full_mask = torch.zeros(size=(batch_size, 1, seq_len, seq_len),
                                    device=inputs_embeds.device,
                                    dtype=inputs_embeds.dtype)
            # Sliding layers also see the entire prefix on this first call.
            sliding_mask = full_mask
        else:
            # The cache already contains the prefix and any earlier generated tokens.
            # This path adds one new query token, its keys include itself and the cache.
            if seq_len != 1:
                raise ValueError("Pass one new token per cached call.")

            key_len = past_length + 1
            # The newest query may see every key in a full-attention layer.
            # Example: 5 cached tokens + 1 new token gives shape [batch, 1, 1, 6].
            full_mask = torch.zeros(size=(batch_size, 1, 1, key_len),
                                    device=inputs_embeds.device,
                                    dtype=inputs_embeds.dtype)
            # Key slots are 0..key_len-1; keep only the last sliding_window slots.
            # Example: key_len=6, window=3 blocks slots 0, 1, 2 and keeps 3, 4, 5.
            key_positions = torch.arange(key_len, device=inputs_embeds.device)
            blocked = key_positions <= (key_len - 1 - self.config.text_config.sliding_window)
            # For that example, blocked is [True, True, True, False, False, False].
            sliding_mask = full_mask.clone()
            # -inf makes blocked keys receive zero probability after softmax.
            sliding_mask[:, :, :, blocked] = float("-inf")
            
        attention_masks = {"full_attention": full_mask, "sliding_attention": sliding_mask}

        # 5. Run the merged sequence through Gemma 2 to obtain token logits and update the cache.
        logits, kv_cache = self.language_model(
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            attention_masks=attention_masks,
            kv_cache=kv_cache,
        )

        return logits, kv_cache
