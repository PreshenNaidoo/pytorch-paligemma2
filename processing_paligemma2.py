import torch
import numpy as np
from PIL import Image
from typing import Dict

# SigLIP's vision encoder expects image pixels in the range [-1, 1].
# First scale each RGB channel from [0, 255] to [0, 1]. Then normalize
# each channel with (pixel - 0.5) / 0.5, which equals 2 * pixel - 1.
# The three 0.5 values apply the same conversion to red, green, and blue.
# One value per RGB channel. After pixels are scaled to [0, 1],
# (pixel - mean) / std maps each channel to approximately [-1, 1].
IMAGE_MEAN = [0.5, 0.5, 0.5]
IMAGE_STD = [0.5, 0.5, 0.5]
# Pillow's resampling value 3 means bicubic interpolation when resizing.
RESAMPLE = 3

IMAGE_TOKEN = "<image>"


class PaliGemma2Processor:
    '''
        The processor has one job: turn a PIL image and a prompt string into the 
        tensors that PaliGemma2ForConditionalGeneration.forward expects.
    '''

    def __init__(self, tokenizer, num_image_tokens: int, image_size: int):
        self.tokenizer = tokenizer
        self.num_image_tokens = num_image_tokens
        self.image_size = image_size

        self.image_token_id = tokenizer.convert_tokens_to_ids(IMAGE_TOKEN)
        if self.image_token_id != 257152:
            raise ValueError(f"Unexpected <image> token ID: {self.image_token_id}")

    def __call__(self, image: Image.Image, text: str) -> Dict[str, torch.Tensor]:
        # Prepare one image for SigLIP: [height, width, RGB] -> [1, RGB, height, width].
        image = image.convert("RGB")
        image = image.resize((self.image_size, self.image_size), resample=Image.Resampling.BICUBIC)

        pixels = np.array(image, dtype=np.float32) / 255.0      # scaled to [0, 1]
        pixel_values = torch.from_numpy(pixels).permute(2, 0, 1) # -> [RGB, height, width]
        mean = torch.tensor(IMAGE_MEAN, dtype=pixel_values.dtype, device=pixel_values.device)
        std = torch.tensor(IMAGE_STD, dtype=pixel_values.dtype, device=pixel_values.device)
        pixel_values = (pixel_values - mean[:, None, None]) / std[:, None, None]
        pixel_values = pixel_values.unsqueeze(0)  # [1, 3, height, width]

        # Each <image> ID reserves one position for a projected image patch.
        # <bos> means "beginning of sequence"; here it marks where the text
        # starts after the image placeholders.
        prompt = (
            "<image>" * self.num_image_tokens
            + self.tokenizer.bos_token
            + text
            + "\n"
        )

        # add_special_tokens=False stops the tokenizer from adding its own
        # <bos> or <eos>; the prompt already contains <bos> in the right place.
        # It still recognizes the <image> and <bos> tokens already in the prompt.
        # Padding adds <pad> tokens to make sequences the same length in a batch.
        # There is only one prompt here, and the model does not support padding yet.
        # Truncation cuts off tokens when a sequence exceeds a length limit.
        # With truncation=False, the tokenizer returns the full input sequence.
        # When we add support for batching, padding="longest" can make every prompt 
        # in the batch as long as the longest one. Truncation is a separate choice:
        # enable it only if we decide to limit how long prompts can be.
        text_inputs = self.tokenizer(
            prompt,
            add_special_tokens=False,
            return_tensors="pt",
            padding=False,
            truncation=False,
        )
        input_ids = text_inputs["input_ids"]

        image_token_count = (input_ids == self.image_token_id).sum().item()

        if image_token_count != self.num_image_tokens:
            raise ValueError(f"Expected {self.num_image_tokens} image tokens, got {image_token_count}")

        return {
            "input_ids": input_ids,
            "pixel_values": pixel_values,
            "attention_mask": text_inputs["attention_mask"],
        }

