# nanoVLM Code Structure & Usage Guide

This document provides a concise map of the nanoVLM repository and walks through
the typical workflow for running training and inference.

## Repository Layout

| Path | Description |
| --- | --- |
| `models/` | Core model components including the SigLIP vision encoder, SmolLM2 language model, the modality projector, and the high-level `VisionLanguageModel` wrapper. |
| `data/` | Dataset wrappers, preprocessing utilities, and collators used during training and evaluation. |
| `train.py` | End-to-end training loop with distributed support, logging, and checkpointing. |
| `generate.py` | Lightweight CLI for running image-conditioned text generation. |
| `eval/` & `evaluation.py` | Integration with `lmms-eval` plus helper scripts to launch benchmark jobs. |
| `utils/` | Helper utilities for logging, evaluation, and configuration management. |

## Key Components

1. **Vision encoder (`models/vision_transformer.py`)**
   * Loads SigLIP weights and returns either CLS or grid features.
   * Exposes a `from_pretrained` constructor to fetch weights from the Hugging Face Hub.

2. **Modality projector (`models/modality_projector.py`)**
   * Pixel-shuffles the ViT grid and linearly maps it into the language space.

3. **Language model (`models/language_model.py`)**
   * Implements a decoder-only architecture with grouped-query attention and rotary embeddings.
   * Provides both training (`forward`) and autoregressive generation (`generate`).

4. **Vision-language wrapper (`models/vision_language_model.py`)**
   * Handles token/image fusion, loss computation, and greedy or sampling-based generation.

## Running nanoVLM

### 1. Environment Setup

```bash
pip install -r requirements.txt  # ensure data + training deps are available
```

### 2. Training

```bash
python train.py \
  --train_dataset_path HuggingFaceM4/FineVision_concat_shuffled_2 \
  --lr_mp 5.12e-3 \
  --lr_vision_backbone 5e-5 \
  --lr_language_backbone 5e-5
```

*Additional flags*: `--compile` to enable `torch.compile`, `--no_log_wandb` to disable
Weights & Biases logging, and `--resume_from_vlm_checkpoint` to continue from a
previously saved model.

### 3. Inference

```bash
python generate.py \
  --hf_model lusxvr/nanoVLM-230M-8k \
  --image assets/image.png \
  --prompt "Describe the chart." \
  --max_new_tokens 64
```

Use `--checkpoint` instead of `--hf_model` to load a local directory containing
`config.json` and `model.safetensors`.

### 4. Evaluation (optional)

`train.py` can launch `lmms-eval` benchmark jobs automatically when
`TrainConfig.use_lmms_eval` is set. Generated results are stored in `eval_results/`
for later analysis.

## Tips

* Configure extra tokens or tokenizer behaviour via `VLMConfig.vlm_extra_tokens`.
* `models/utils.py::top_k_top_p_filtering` mirrors Hugging Face sampling logic and
  can be tuned to adjust decoding behaviour.
* Keep an eye on VRAM by running `generate.py` with `--measure_vram` when
  experimenting on constrained GPUs.

