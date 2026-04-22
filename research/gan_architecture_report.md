# Best GAN Architecture Under ~1 Hour Budget

## Goal
Pick an architecture that jointly optimizes:
1. Short training time
2. High image quality
3. Low inference latency

## Short answer
If you need **from-scratch training on small datasets under ~1 hour**, choose **FastGAN-style lightweight GANs** first.

If you can use transfer learning and can spend a bit more compute for quality, choose **StyleGAN2-ADA transfer**.

## Evidence from primary sources

### 1) FastGAN (few-shot image synthesis)
- FastGAN reports convergence in a few hours on a single RTX 2080 for high-resolution generation and focuses on low compute settings.
- It is specifically designed for limited data and lower compute budgets compared to large-style GAN training setups.
- Source: https://arxiv.org/abs/2101.04775

### 2) StyleGAN2-ADA (limited-data quality baseline)
- StyleGAN2-ADA is a strong quality baseline with adaptive augmentation to stabilize training when data is limited.
- It is often used as the quality reference point; FastGAN papers compare against it under constrained settings.
- Source: https://arxiv.org/abs/2006.06676

### 3) GAN Compression (inference-speed oriented deployment)
- GAN Compression shows significant generator compute reduction (e.g., 9x-29x across tasks) while preserving quality.
- This supports a two-stage strategy: train a quality model, then compress for low-latency inference.
- Source: https://arxiv.org/abs/2003.08936

## Decision framework (practical)

### Case A: hard cap ~1 hour, small dataset, single GPU
- Pick: **FastGAN architecture** (or FastGAN-inspired lightweight generator/discriminator).
- Why: best chance to reach useful visual quality quickly without large hardware.

### Case B: highest quality is critical, still time-constrained
- Pick: **StyleGAN2-ADA with transfer learning** (initialize from a pretrained source close to domain).
- Why: usually better final fidelity than tiny models, but may need more setup/tuning and memory.

### Case C: product deployment where latency dominates
- Pick: **compressed generator** (GAN Compression / distillation / channel-pruned generator).
- Why: keeps latency low at serving time while retaining quality.

## Recommended stack for your requirement
1. Train a FastGAN-like model for fast initial convergence.
2. If quality is still below target, run short transfer fine-tuning with StyleGAN2-ADA.
3. Distill/compress final generator for inference speed.

This sequence gives the best chance to satisfy all three goals under strict wall-clock constraints.
