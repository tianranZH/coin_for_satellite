# COIN++ Implicit Neural Compression for Satellite Imagery

Applying [COIN++](https://arxiv.org/abs/2201.12904) (COmpression with Implicit Neural representations) to compress Landsat thermal band (B10) GeoTIFFs. This repo explores single-image and dataset-level pretraining approaches, with findings on architecture choices, tiling strategies, and practical failure modes.

## Results at a Glance

![Dataset Comparison](docs/figures/dataset_comparison.png)

**Pretrained COIN++** on 32 Landsat B10 images achieves **37.7 dB mean PSNR** at **30.6× compression** in **85 minutes total** (including pretraining). Single-image MAML takes ~17 hours for the same dataset with lower quality.

![Per-image PSNR](docs/figures/psnr_distribution.png)

|  | Pretrained (dataset) | Single-image MAML |
|--|---------------------|-------------------|
| Mean PSNR | **37.7 dB** | 35.0 dB |
| Total time (32 images) | **~85 min** (40 min pretrain + 45 min encode) | ~17 hrs |
| Compression ratio | **30.6×** | 25.9× |
| Per-image encode | 85s | ~30 min train + 90s encode |
| Per-image decode | 2.6s | ~3s |
| Total storage | **118.6 MB** | ~140.2 MB |

## Architecture

SIREN-based INR with latent modulation (COIN++ style):

- **Model**: 3-layer, 128 hidden features, w0=30
- **Latent**: 256-dim per tile, 8-bit quantized
- **Tiles**: 64×64 pixels, non-overlapping
- **Modulation**: Linear projection (`mod_layers=1`)

The model learns a shared coordinate→pixel mapping, conditioned on a per-tile latent vector. At encode time, only the latent codes are optimized (20 gradient steps); the model weights are frozen.

## Key Findings

### 1. Latent Capacity > Model Size

![Architecture Tradeoff](docs/figures/architecture_tradeoff.png)

Doubling the latent dimension (256→512) improved PSNR by +2 dB while the archive actually shrank. Quadrupling model parameters (3×128→5×256) only added +1.2 dB but tripled the archive size, since `model.pth` dominates storage for large models.

**Takeaway**: Invest in latent capacity, not model depth. The 3×128 + latent=256 config is the sweet spot — 1.4 MB archive at 14.3× compression (single image) or 3.7 MB per image at 30.6× (pretrained, codes only).

### 2. Tiling Artifacts Are a Perception Problem, Not a Merge Problem

![Tiling Comparison](docs/figures/tiling_comparison.png)

We tested 7 tile merge strategies on overlapping tiles (stride=44, overlap=20px):

| Strategy | PSNR |
|----------|------|
| Crop margin | 36.0 dB |
| Uniform mean | 36.0 dB |
| Linear feather | 36.2 dB |
| Cosine/Hann window | 36.2 dB |
| Gaussian | 36.2 dB |
| SDF (distance-from-edge) | 36.3 dB |
| Cubic B-spline | 36.2 dB |

**All strategies are within 0.3 dB.** The visible tile seams at ~30 dB PSNR come from interior per-tile reconstruction error, not edge blending. Fancier blending smooths the seams visually but doesn't improve measured quality. Non-overlapping tiles avoid the complexity entirely.

**Margin safety rule**: When using crop margin with overlapping tiles, margin must be ≤ `(tile_size - stride) / 2`, otherwise gaps appear between tiles.

### 3. Modulation Collapse with Deep Modulation Networks

![Modulation Collapse](docs/figures/modulation_collapse.png)

The COIN++ paper uses a 3-layer MLP to map latent codes to SIREN shift vectors (`mod_layers=3`). During pretraining, the final layer weights collapsed to ~0.001 (20× smaller than earlier layers), making latent codes effectively ignored. The model learned the "average tile" in its base weights and let the modulation pathway atrophy.

| Config | Output sensitivity | Gradient norm (step 4) | Result |
|--------|-------------------|----------------------|--------|
| mod_layers=1 (linear) | 0.52 | 0.089 | 37 dB |
| mod_layers=3 (MLP) | 0.018 | 0.0001 | 22.7 dB |

**Fix**: Use `mod_layers=1` (linear projection). Simple, effective, no collapse.

### 4. SIREN Phase Transitions

SIREN training loss plateaus at ~0.004 for thousands of steps, then suddenly drops 6–13× when frequency components lock in (around step 5–6K). This has practical implications:

- **Early stopping must be patient enough** to survive the plateau (≥3K patience)
- **Cosine LR schedule** helps (prevents LR from being too high when the transition happens)
- **Pretrained models can't fine-tune past this transition** — the weights are locked into a frequency configuratio


## Usage

```bash
# Pretrain on a dataset of GeoTIFFs
python src/pretrain.py \
    --data-dir data/gee_downloads/202_023 \
    --cache data/tile_cache_64.npy \
    --output data/pretrained \
    --hidden-features 128 --hidden-layers 3 \
    --latent-dim 256 --modulation-layers 1 \
    --meta-steps 30000 --meta-lr 1e-4 --meta-lr-min 1e-5

# Encode a new image (pretrained)
python src/encode.py \
    --input image.tif \
    --output compressed/ \
    --pretrained data/pretrained \
    --inner-steps-encode 20 --bits 8

# Encode from scratch (single image)
python src/encode.py \
    --input image.tif \
    --output compressed/ \
    --meta-steps 12000 --meta-lr 1e-4 --meta-lr-min 1e-5

# Decode
python src/decode.py --input compressed/ --output reconstructed.tif

# Evaluate
python src/evaluate.py --original image.tif --compressed compressed/
```

## Archive Format

Each compressed image produces a zip containing:

| File | Content | Typical size |
|------|---------|-------------|
| `model.pth` | SIREN weights | 715 KB (shared for pretrained) |
| `phi_codes.npy` | Quantized latent codes | 3.7 MB (15K tiles × 256 dims × 8 bits) |
| `meta.json` | Tiling/normalization params | <1 KB |

## Project Structure

```
src/
  model.py      # SIREN + latent modulation
  encode.py     # Single-image MAML training + encoding
  pretrain.py   # Multi-image pretraining
  decode.py     # Reconstruct from archive
  evaluate.py   # PSNR/SSIM + JP2 comparison
  tiling.py     # Tile/untile with overlap support
  quantize.py   # Uniform quantization
notebooks/      # Exploration notebooks
```
