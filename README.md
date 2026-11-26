# Domain-Specific Quality Estimation with LoRMA-Extended ALOPE

Implementation of training and inference code for the **ALOPE** framework extended with **LoRMA** (Low-Rank Multiplicative Adaptation), used for domain-specific Quality Estimation (QE) in low-resource English→Indic machine translation scenarios.

This repository accompanies the paper:

> **Domain-Specific Quality Estimation for Machine Translation in Low-Resource Scenarios**
> Namrata Patil Gurav, Akashdeep Ranu, Archchana Sindhujan, Diptesh Kanojia
> *EACL 2026 LoResLM Workshop*
> [arXiv:2603.07372](https://arxiv.org/abs/2603.07372) · [Official ALOPE Repo](https://github.com/surrey-nlp/ALOPE)

---

## Overview

Quality Estimation (QE) predicts the quality of machine translation output without requiring reference translations, making it especially valuable in low-resource and domain-sensitive settings. This codebase extends the ALOPE framework, which attaches lightweight regression heads to intermediate Transformer layers of an open-weight LLM, by introducing LoRMA adapters as an alternative to the original LoRA-based fine-tuning.

Unlike standard LoRA, which additively injects low-rank weight updates, **LoRMA modulates existing weights multiplicatively**, providing a different regularisation dynamic during fine-tuning. A key finding of the paper is that intermediate Transformer layers (particularly layers −9 and −11) consistently produce stronger cross-lingual QE signals than the final layer, even across typologically distant language pairs such as English→Tamil and English→Gujarati.

---

## Key Components

### LoRMA Implementation
A custom `LormaLinear_plus` module replaces target linear layers with a multiplicative low-rank adaptation. Unlike additive LoRA updates, LoRMA modulates the original weight matrix directly:

- **Pre-mode:** `W' = (B @ (A @ W)) * scaling + W`
- **Post-mode:** `W' = ((W @ B) @ A) * scaling + W`

Supports RRI (Random Right Inverse) initialisation for stable training, configurable rank, scaling factor, dropout, and target module selection.

### Custom Regression Trainer
Extends HuggingFace's `Trainer` class to handle:
- **Weighted mean pooling** over attention masks for sequence-level regression
- **Separate parameter groups** for LoRMA adapters, regression heads, and base model parameters
- **MSE loss** against human Direct Assessment (DA) scores

### Layer-wise Evaluation
Regression heads are attached to selected intermediate Transformer layers (`−1, −7, −9, −11`) to evaluate which layer representations produce the strongest QE correlation signals. Results are reported using both Spearman's rank correlation (ρ) and Pearson's correlation (r).

---

## Configuration

- **Base Model:** `meta-llama/Llama-3.2-3B-Instruct` (`bfloat16`)
- **LoRMA Setup:** `r=128`, `alpha=32`, `mode="post"`, `do_rri=True`, `dropout=0.05`
- **Target Modules:** `q_proj`, `k_proj`, `v_proj`, `o_proj`, `up_proj`, `down_proj`, `gate_proj`
- **Training:** 2 epochs, batch size 32, cosine LR schedule (`2e-4`, 5% warmup), `max_length=256`, gradient checkpointing enabled
- **Languages:** English → Hindi, Marathi, Telugu (trained jointly; evaluated per language pair)

---

## Data Format

Training and test files are tab-separated (`.tsv`) with the columns: `original`, `translation`, `mean` (human Direct Assessment score, 0–100), `source_lang`, and `target_lang`.

Each example is formatted with the prompt:
> `Score the following translation from {src} to {tgt} on a scale 0–100. {src} source: "{source}" {tgt} translation: "{target}" Score: `

---

## Usage

### Requirements
`torch`, `transformers`, `datasets`, `transformer-heads`, `safetensors`, `pandas`, `numpy`, `scipy`

### Training
Update `TRAIN_FILES`, `OUTPUT_DIR`, and `layer_hook` (`-1`, `-7`, `-9`, or `-11`) in the training script, then run:
```bash
python ALOPE_LoRMA/ALOPE_with_LoRMA_training.py
```

### Inference & Evaluation
Point `TRAINED_MODEL_PATH` to the saved checkpoint (`safetensors` or `.bin`) and run:
```bash
python ALOPE_LoRMA/ALOPE_with_LoRMA_inference.py
```
This outputs per-language prediction CSVs (`{lang}_preds.csv`) and an aggregated `correlation_summary.csv` (Pearson *r* and Spearman *ρ*).

---

## Engineering Notes

- **Gradient Checkpointing with `HeadedModel`:** Delegated `gradient_checkpointing_enable/disable` to the underlying LLaMA backbone and registered input-embedding grad hooks to support memory-efficient training with frozen base weights.
- **Attention & RoPE Compatibility:** Patched `HeadedModel` to use eager attention (avoiding SDPA dispatch issues with intermediate layer hooks) and normalised `LlamaConfig` RoPE scaling validation across `transformers` versions.
- **Sharded Checkpoint Loading:** Inference automatically resolves sharded `model.safetensors.index.json`, single-file `safetensors`, or legacy `pytorch_model.bin` weights.

