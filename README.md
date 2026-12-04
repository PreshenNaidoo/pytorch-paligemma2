# PaliGemma 2 from scratch

A readable implementation of Google's [PaliGemma 2](https://arxiv.org/abs/2412.03555) in pure PyTorch, compatible with official Hugging Face pretrained weights. The focus is on architectural clarity with minimal abstractions, and straightforward inference.

The idea is simple: take an image and a text prompt, and follow the computation all the way from pixels to generated tokens. The vision encoder, language decoder and multimodal fusion are organised into separate PyTorch modules, without hiding the model architecture behind the Hugging Face model API.

Easy to run in a debugger, so you can step through the code and see how the components fit together.


## Architecture

![PaliGemma 2 architecture](architecture.png)

PaliGemma 2 brings together three main components:

- **SigLIP** — encodes a 224 × 224 image into 256 visual tokens using 14 × 14 pixel patches.
- **Multimodal projector** — maps the visual embeddings from 1152 to 2304 dimensions, matching the language model's hidden size.
- **Gemma 2** — processes the combined image and text embeddings and generates the answer one token at a time.

The projected visual embeddings replace the image placeholders in the input sequence. The image and prompt form a prefix that uses bidirectional attention, while the answer is generated causally.

## Setup

Python 3.12+ and [uv](https://docs.astral.sh/uv/) are required for the setup below.

```bash
uv sync
```

The project is configured to use PyTorch with CUDA 12.6. Adjust the PyTorch index in `pyproject.toml` if you are using a different CUDA version or running on CPU.

### Model weights

The target checkpoint is [`google/paligemma2-3b-pt-224`](https://huggingface.co/google/paligemma2-3b-pt-224). Accept the model terms on Hugging Face, then download the weights into `paligemma2_weights` at the repository root. For example, if the repository is at `/home/you/projects/pytorch-paligemma2`, the checkpoint files should be in `/home/you/projects/pytorch-paligemma2/paligemma2_weights`.

```bash
hf auth login
hf download google/paligemma2-3b-pt-224 --local-dir paligemma2_weights
```

This is the 3B pretrained base model, not an instruction-tuned chat model.

## Inference

After downloading the weights, run:

```bash
uv run python inference.py
```

The script uses `test_image.jpg` and the `caption en` prompt by default. To use another image or prompt, change the `image_path` and `prompt` defaults in `run_inference()` in `inference.py`.

## Code overview

| File | Component |
| --- | --- |
| `modelling_siglip.py` | SigLIP vision encoder |
| `modelling_gemma2.py` | Gemma 2 configuration and language decoder |
| `modelling_paligemma2.py` | PaliGemma 2 configuration, projector and multimodal model |
| `processing_paligemma2.py` | Image and text preprocessing |
| `inference.py` | Checkpoint loading and autoregressive inference |

## References

- [PaliGemma 2: A Family of Versatile VLMs for Transfer](https://arxiv.org/abs/2412.03555)
- Hugging Face: [PaliGemma2](https://huggingface.co/google/paligemma2-3b-pt-224)

## Licence

The code is released under the [MIT licence](LICENSE). The pretrained weights are subject to Google's [Gemma terms](https://ai.google.dev/gemma/terms).
