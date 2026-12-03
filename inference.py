import json
from pathlib import Path

import torch
from PIL import Image
from safetensors.torch import load_file
from transformers import AutoTokenizer

from modelling_paligemma2 import PaliGemmaConfig, PaliGemma2ForConditionalGeneration
from processing_paligemma2 import PaliGemma2Processor
from utils import KVCache


WEIGHTS_DIR = Path("paligemma2_weights")


def load_weights(model: torch.nn.Module) -> None:
    index_path = WEIGHTS_DIR / "model.safetensors.index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))

    # The index maps each parameter name to one of the checkpoint files.
    shard_names = set(index["weight_map"].values())
    state_dict = {}

    for shard_name in shard_names:
        state_dict.update(load_file(str(WEIGHTS_DIR / shard_name), device="cpu"))

    # strict=True checks that our parameter names match the checkpoint.
    model.load_state_dict(state_dict, strict=True)


@torch.inference_mode()
def run_inference(
    image_path: str = "test_image.jpg",
    prompt: str = "caption en",
    max_new_tokens: int = 50,
) -> str:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(str(WEIGHTS_DIR))
    processor = PaliGemma2Processor(
        tokenizer=tokenizer,
        num_image_tokens=256,
        image_size=224,
    )

    model = PaliGemma2ForConditionalGeneration(PaliGemmaConfig())
    load_weights(model)
    model = model.to(device=device, dtype=torch.bfloat16).eval()

    with Image.open(image_path) as image:
        inputs = processor(image, prompt)

    input_ids = inputs["input_ids"].to(device)
    pixel_values = inputs["pixel_values"].to(device=device, dtype=torch.bfloat16)
    attention_mask = inputs["attention_mask"].to(device)

    cache = KVCache()

    # Prefill: process the image and the entire prompt.
    logits, cache = model(
        input_ids=input_ids,
        pixel_values=pixel_values,
        attention_mask=attention_mask,
        kv_cache=cache,
    )

    generated_ids = []
    eos_ids = {1, 107}  # From this checkpoint's text_config.eos_token_id.

    for _ in range(max_new_tokens):
        # The last prompt position predicts the first answer token.
        next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        token_id = next_token.item()

        #if not generated_ids:
            #print(f"First predicted token: {token_id} {tokenizer.convert_ids_to_tokens(token_id)!r}")

        if token_id in eos_ids:
            break

        generated_ids.append(token_id)

        # Cached call: feed only the new token. Do not process the image again.
        logits, cache = model(input_ids=next_token, kv_cache=cache)

    return tokenizer.decode(generated_ids, skip_special_tokens=True)


if __name__ == "__main__":
    print(run_inference())
