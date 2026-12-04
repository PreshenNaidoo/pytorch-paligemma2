import torch
import torch.nn as nn
import torch.nn.functional as F


class SiglipVisionConfig:

    hidden_size: int = 1152
    intermediate_size: int = 4304
    num_hidden_layers: int = 27
    num_attention_heads: int = 16
    num_channels: int = 3
    image_size: int = 224
    patch_size: int = 14    
    layer_norm_eps: float = 1e-6
    attention_dropout: float | int = 0.0    


class SiglipAttention(nn.Module):
    def __init__(self, config: SiglipVisionConfig):
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.embed_dim // self.num_heads
        if self.embed_dim % self.num_heads != 0:
            raise ValueError(f"Embedded dimension must be divisible by number of heads: embed_dim={self.embed_dim}"
                             f" and num_heads={self.num_heads}")

        self.scale = self.head_dim**-0.5
        self.dropout = config.attention_dropout

        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim)

    def forward(self, 
                hidden_states: torch.Tensor, 
                attention_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        # Takes in [batch_size, num_patches, embed_dim] -> returns [batch_size, num_patches, embed_dim]

        batch_size, num_patches, embed_dim = hidden_states.shape

        queries = self.q_proj(hidden_states)
        keys = self.k_proj(hidden_states)
        values = self.v_proj(hidden_states)

        #[batch_size, num_patches, embed_dim] -> [batch_size, num_patches, num_heads, head_dim] -> [batch_size, num_heads, num_patches, head_dim]
        queries = queries.reshape(batch_size, num_patches, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        keys = keys.reshape(batch_size, num_patches, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        values = values.reshape(batch_size, num_patches, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        scores = queries @ keys.transpose(-2, -1)
        scores = scores * self.scale

        if attention_mask is not None:
            scores = scores.masked_fill(attention_mask, value=float("-inf"))

        weights = torch.softmax(scores, dim=-1)
        weights = F.dropout(weights, p=self.dropout, training=self.training)
        attn_output = weights @ values

        attn_output = attn_output.permute(0, 2, 1, 3).reshape(batch_size, num_patches, embed_dim)
        attn_output = self.out_proj(attn_output)

        return attn_output, weights
        



class SiglipMLP(nn.Module):
    def __init__(self, config: SiglipVisionConfig):
        super().__init__()
        self.config = config
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Takes in [batch_size, num_patches, embed_dim] -> returns [batch_size, num_patches, embed_dim]
        hidden_states = self.fc1(hidden_states)
        hidden_states = F.gelu(input=hidden_states, approximate="tanh")
        hidden_states = self.fc2(hidden_states)
        return hidden_states


class SiglipEncoderLayer(nn.Module):
    def __init__(self, config: SiglipVisionConfig):
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.layer_norm1 = nn.LayerNorm(self.embed_dim, eps=config.layer_norm_eps)
        self.self_attn = SiglipAttention(config)
        self.layer_norm2 = nn.LayerNorm(self.embed_dim, eps=config.layer_norm_eps)
        self.mlp = SiglipMLP(config)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        # Takes in [batch_size, num_patches, embed_dim] -> returns [batch_size, num_patches, embed_dim]
        residule = hidden_states
        x = self.layer_norm1(hidden_states)
        x, _ = self.self_attn(hidden_states=x, attention_mask=attention_mask)
        hidden_states = residule + x

        residule = hidden_states
        x = self.layer_norm2(hidden_states)
        x = self.mlp(x)
        hidden_states = residule + x

        return hidden_states


class SiglipEncoder(nn.Module):
    
    def __init__(self, config: SiglipVisionConfig):
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList([SiglipEncoderLayer(config) for _ in range(config.num_hidden_layers)])

    def forward(self, embeddings: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        # Takes in [batch_size, num_patches, embed_dim] -> returns [batch_size, num_patches, embed_dim]
        hidden_states = embeddings
        for encoder_layer in self.layers:
            hidden_states = encoder_layer(hidden_states, attention_mask)
        return hidden_states


class SiglipVisionEmbeddings(nn.Module):
    def __init__(self, config: SiglipVisionConfig):
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.image_size = config.image_size
        self.patch_size = config.patch_size

        # padding="valid" means no padding is added around the image. It’s equivalent to padding=0
        self.patch_embedding = nn.Conv2d(in_channels=config.num_channels, 
                                         out_channels=self.embed_dim, 
                                         kernel_size=self.patch_size,
                                         stride=self.patch_size,
                                         padding="valid")

        self.num_patches = (self.image_size // self.patch_size) ** 2
        self.num_positions = self.num_patches
        self.position_embedding = nn.Embedding(num_embeddings=self.num_positions,
                                               embedding_dim=self.embed_dim)
        # nn.Buffer(...) attaches the IDs to the module, so they move with it to the CPU or GPU. 
        # persistent=False keeps them out of state_dict()
        # The 1 adds a batch dimension; -1 keeps the existing length:
        self.position_ids = nn.Buffer(data=torch.arange(self.num_positions).expand(size=(1,-1)), persistent=False)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        # Takes in [batch_size, channels, image_height, image_width] -> returns [batch_size, num_patches, embed_dim]
        # self.patch_embedding returns shape [batch_size, embed_dim, grid]
        # for 224×224 images and 14×14 patches: [batch_size, 1152, 16, 16]
        patch_embeddings = self.patch_embedding(pixel_values)                       # shape = [1, 1152, 16, 16]
        patch_embeddings = patch_embeddings.flatten(start_dim=2).transpose(1, 2)    # shape = [1, 256, 1152]
        embeddings = patch_embeddings + self.position_embedding(self.position_ids)
        return embeddings


class SiglipVisionModel(nn.Module):
    
    def __init__(self, config: SiglipVisionConfig):
        super().__init__()
        self.config = config
        embed_dim = config.hidden_size

        self.embeddings = SiglipVisionEmbeddings(config)
        self.encoder = SiglipEncoder(config)
        self.post_layernorm = nn.LayerNorm(embed_dim, eps=config.layer_norm_eps)

    def forward(self,  pixel_values: torch.Tensor) -> torch.Tensor:
        # Takes in [batch_size, channels, image_height, image_width] -> returns [batch_size, num_patches, embed_dim]

        hidden_states = self.embeddings(pixel_values)
        encoder_outputs = self.encoder(embeddings=hidden_states)
        last_hidden_state = self.post_layernorm(encoder_outputs)
        return last_hidden_state
    

class SiglipVisionTower(nn.Module):
    def __init__(self, config: SiglipVisionConfig):
        super().__init__()
        self.vision_model = SiglipVisionModel(config)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.vision_model(pixel_values)