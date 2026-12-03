import torch
import torch.nn as nn
import torch.nn.functional as F

from typing import List, Tuple


def softcap(x, cap):
        # Softcapping gently limits very large positive or negative values 
        # while leaving values near zero nearly unchanged.
        return cap * torch.tanh(x/cap)

def create_causal_mask(seq_len: int, device: torch.device, dtype: torch.dtype):
    mask = torch.full(size=[seq_len, seq_len], fill_value=float("-inf"), device=device, dtype=dtype)
    mask = torch.triu(mask, diagonal=1)
    # Example output:
    # [  0, -inf, -inf]
    # [  0,    0, -inf]
    # [  0,    0,    0]
    return mask    

def create_bidir_sliding_window_mask(seq_len: int, window: int, device: torch.device, dtype: torch.dtype):
    idx = torch.arange(seq_len, device=device)
    distance = (idx.unsqueeze(0) - idx.unsqueeze(1)).abs()
    blocked = distance > window
    mask = torch.full(size=[seq_len, seq_len], fill_value=0, device=device, dtype=dtype)
    mask[blocked] = torch.tensor(float("-inf"), dtype=dtype)
    return mask


class KVCache():

    def __init__(self) -> None:
        # The cache has two lists, with one entry in each list for every decoder layer.
        # Each layer computes its own keys and values, so it must reuse its own saved 
        # tensors on the next generation call. 
        # list index i belongs to decoder layer i
        self.key_cache: List[torch.Tensor] = []
        self.value_cache: List[torch.Tensor] = []
    
    def num_items(self) -> int:
        if len(self.key_cache) == 0:
            return 0
        else:
            # Read the cached sequence length from layer 0's keys.
            # This uses layer 0 only to measure the cached sequence length.
            # After a complete forward pass, every decoder layer has processed 
            # the same number of tokens, so their key caches should have the 
            # same length.
            # Shape: [batch, kv_heads, cached_tokens, head_dim].
            return self.key_cache[0].shape[-2]

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if len(self.key_cache) <= layer_idx:
            # Store the first chunk for this layer. Layers must be added in order.
            self.key_cache.append(key_states)
            self.value_cache.append(value_states)
        else:
            # Append new tokens along the sequence dimension of both tensors.
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key_states], dim=-2)
            self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value_states], dim=-2)

        # Return all keys and values cached for this layer, including this chunk.
        return self.key_cache[layer_idx], self.value_cache[layer_idx]
