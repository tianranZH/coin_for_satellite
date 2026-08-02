"""Pre-train a COIN++ model on a multi-image dataset.

Two stages:
  1. Cache: read all GeoTIFFs, extract random tiles (skipping nodata),
     normalise globally, and save as a single .npy file.
  2. Meta-train: load the cache and run the MAML-style outer loop.

Usage:
  python src/pretrain.py --data-dir data/gee_downloads/202_023 \
      --cache data/tile_cache.npy --output data/pretrained
"""

import argparse
import io
import json
import zipfile
from glob import glob
from pathlib import Path

import numpy as np
import rasterio
import torch

from model import INRSiren

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── Stage 1: build tile cache ────────────────────────────────────────────────

def extract_tiles_from_image(path, tile_size, n_per_image, nodata_thresh=0.05):
    with rasterio.open(path) as src:
        img = src.read(1).astype(np.float32)

    valid = np.isfinite(img)
    if valid.sum() == 0:
        return []

    h, w = img.shape
    tiles = []
    attempts = 0
    max_attempts = n_per_image * 20

    while len(tiles) < n_per_image and attempts < max_attempts:
        y = np.random.randint(0, max(1, h - tile_size))
        x = np.random.randint(0, max(1, w - tile_size))
        patch = img[y:y + tile_size, x:x + tile_size]
        if patch.shape != (tile_size, tile_size):
            attempts += 1
            continue
        nodata_frac = (~np.isfinite(patch)).sum() / patch.size
        if nodata_frac > nodata_thresh:
            attempts += 1
            continue
        patch = np.where(np.isfinite(patch), patch, np.nanmedian(patch))
        tiles.append(patch)
        attempts += 1

    return tiles


def build_cache(data_dir, cache_path, tile_size, n_per_image):
    paths = sorted(glob(f"{data_dir}/*.tif"))
    if not paths:
        raise FileNotFoundError(f"No .tif files in {data_dir}")
    print(f"Found {len(paths)} images in {data_dir}")

    all_tiles = []
    for i, p in enumerate(paths):
        tiles = extract_tiles_from_image(p, tile_size, n_per_image)
        all_tiles.extend(tiles)
        print(f"  [{i+1}/{len(paths)}] {Path(p).name}: {len(tiles)} tiles")

    all_tiles = np.stack(all_tiles).astype(np.float32)

    vmin, vmax = float(all_tiles.min()), float(all_tiles.max())
    rng = vmax - vmin
    if rng == 0:
        raise ValueError("All tiles have identical values")
    all_tiles = (all_tiles - vmin) / rng

    Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, all_tiles)

    meta_path = str(cache_path).replace(".npy", "_meta.json")
    cache_meta = {"vmin": vmin, "vmax": vmax, "n_tiles": len(all_tiles),
                  "tile_size": tile_size, "n_images": len(paths)}
    with open(meta_path, "w") as f:
        json.dump(cache_meta, f, indent=2)

    print(f"Cached {len(all_tiles)} tiles → {cache_path} "
          f"({all_tiles.nbytes / 1e6:.1f} MB)")
    print(f"Global range: [{vmin:.4f}, {vmax:.4f}]")
    return all_tiles, cache_meta


# ── Stage 2: meta-train ──────────────────────────────────────────────────────

def make_grid(tile_size):
    x = torch.linspace(-1, 1, tile_size)
    y = torch.linspace(-1, 1, tile_size)
    gx, gy = torch.meshgrid(x, y, indexing="xy")
    return torch.stack((gx, gy), dim=-1).reshape(-1, 2).to(device)


def inner_loop(model, coords, targets, latent_dim,
               n_steps=3, lr=1e-2, create_graph=False):
    B = targets.shape[0]
    phi = torch.zeros(B, latent_dim, device=targets.device, requires_grad=True)
    coords_exp = coords.unsqueeze(0).expand(B, -1, -1)
    for _ in range(n_steps):
        pred = model(coords_exp, phi)
        loss = (pred - targets).pow(2).mean(dim=(1, 2)).sum()
        g = torch.autograd.grad(loss, phi, create_graph=create_graph)[0]
        phi = phi - lr * g
    return phi


def meta_train(tiles_np, args):
    tile_size = tiles_np.shape[1]
    grid = make_grid(tile_size)
    tiles = torch.from_numpy(tiles_np).to(device)
    print(f"Meta-training on {len(tiles)} tiles from cache")

    model = INRSiren(
        in_features=2, hidden_features=args.hidden_features,
        hidden_layers=args.hidden_layers, out_features=1,
        w0=args.w0, latent_dim=args.latent_dim,
        modulation_layers=args.modulation_layers,
        use_scale=getattr(args, 'scale_shift', False),
        output_bias=getattr(args, 'output_bias', 0.0),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.meta_lr)

    best_loss = float("inf")
    best_state = None
    no_improve = 0
    start_step = 0

    resume_path = getattr(args, 'resume', None)
    if resume_path:
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        if isinstance(ckpt, dict) and "model" in ckpt:
            model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            for pg in optimizer.param_groups:
                pg["lr"] = args.meta_lr
            best_loss = ckpt.get("best_loss", float("inf"))
            start_step = ckpt.get("step", 0)
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            print(f"Resumed from step {start_step}, best_loss={best_loss:.6f}, lr={args.meta_lr:.2e}", flush=True)
        else:
            model.load_state_dict(ckpt)
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            print(f"Loaded weights from checkpoint (no optimizer state, restarting from step 0)")

    remaining_steps = args.meta_steps - start_step
    scheduler = None
    if getattr(args, 'meta_lr_min', None) is not None and remaining_steps > 0:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=remaining_steps, eta_min=args.meta_lr_min)
        print(f"Cosine LR: {args.meta_lr:.2e} → {args.meta_lr_min:.2e} over {remaining_steps} steps", flush=True)

    for step in range(start_step, args.meta_steps):
        optimizer.zero_grad()
        idx = np.random.choice(len(tiles), args.meta_batch, replace=False)
        batch = tiles[idx].reshape(args.meta_batch, -1, 1)

        phi = inner_loop(model, grid, batch, args.latent_dim,
                         n_steps=args.inner_steps_train,
                         lr=args.inner_lr, create_graph=True)
        coords_exp = grid.unsqueeze(0).expand(args.meta_batch, -1, -1)
        pred = model(coords_exp, phi)
        loss = torch.nn.functional.mse_loss(pred, batch)

        if loss.item() < best_loss - args.delta_mse:
            best_loss = loss.item()
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= args.early_stop:
                print(f"Early stop at step {step} "
                      f"(no improvement for {args.early_stop} steps)")
                break

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        if step % 200 == 0:
            lr_now = optimizer.param_groups[0]["lr"]
            print(f"  step {step:>6d}  loss={loss.item():.6f}  "
                  f"best={best_loss:.6f}  lr={lr_now:.2e}",
                  flush=True)

        if step >= 200 and step % 200 == 0 and best_state is not None:
            ckpt_path = Path(args.output) / "checkpoint_best.pth"
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "model": best_state,
                "optimizer": optimizer.state_dict(),
                "best_loss": best_loss,
                "step": step,
            }, ckpt_path)

    model.load_state_dict(best_state)
    print(f"Meta-training done. Best outer loss: {best_loss:.6f}")
    return model


def save_pretrained(path, model, args):
    Path(path).mkdir(parents=True, exist_ok=True)

    cache_meta_path = str(args.cache).replace(".npy", "_meta.json")
    meta = {
        "tile_size": args.tile_size,
        "latent_dim": args.latent_dim,
        "hidden_features": args.hidden_features,
        "hidden_layers": args.hidden_layers,
        "modulation_layers": args.modulation_layers,
        "w0": args.w0,
        "use_scale": getattr(args, 'scale_shift', False),
        "output_bias": getattr(args, 'output_bias', 0.0),
        "cache_meta": cache_meta_path,
    }
    with open(Path(path) / "pretrain_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    torch.save(model.state_dict(), Path(path) / "pretrained.pth")

    print(f"Saved pretrained model → {path}")


def main():
    p = argparse.ArgumentParser(
        description="Pre-train COIN++ on a multi-image dataset")

    g = p.add_argument_group("data")
    g.add_argument("--data-dir", required=True,
                   help="Directory of GeoTIFF images")
    g.add_argument("--cache", default="data/tile_cache.npy",
                   help="Path for cached tile .npy file")
    g.add_argument("--n-per-image", type=int, default=2000,
                   help="Random tiles to extract per image")
    g.add_argument("--nodata-thresh", type=float, default=0.05,
                   help="Max fraction of nodata pixels per tile")

    g = p.add_argument_group("tiling")
    g.add_argument("--tile-size", type=int, default=64)

    g = p.add_argument_group("model")
    g.add_argument("--latent-dim", type=int, default=256)
    g.add_argument("--hidden-features", type=int, default=128)
    g.add_argument("--hidden-layers", type=int, default=3)
    g.add_argument("--modulation-layers", type=int, default=1)
    g.add_argument("--w0", type=float, default=30.0)
    g.add_argument("--scale-shift", action="store_true",
                   help="Use COIN++ scale+shift modulation")
    g.add_argument("--output-bias", type=float, default=0.0,
                   help="Add constant bias to model output (COIN++ uses 0.5)")

    g = p.add_argument_group("meta-training")
    g.add_argument("--meta-steps", type=int, default=100000)
    g.add_argument("--meta-batch", type=int, default=64)
    g.add_argument("--meta-lr", type=float, default=1e-4)
    g.add_argument("--inner-steps-train", type=int, default=3)
    g.add_argument("--inner-lr", type=float, default=1e-2)
    g.add_argument("--early-stop", type=int, default=5000)
    g.add_argument("--delta-mse", type=float, default=1e-6)
    g.add_argument("--meta-lr-min", type=float, default=None,
                   help="Min LR for cosine schedule (None=flat LR)")

    g = p.add_argument_group("output")
    g.add_argument("--output", required=True,
                   help="Directory to save pretrained model")
    g.add_argument("--resume", type=str, default=None,
                   help="Path to checkpoint_best.pth to resume training from")

    g = p.add_argument_group("reproducibility")
    g.add_argument("--seed", type=int, default=42)

    args = p.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    cache_path = Path(args.cache)
    if cache_path.exists():
        print(f"Loading cached tiles from {cache_path}")
        tiles = np.load(cache_path)
    else:
        tiles, _ = build_cache(args.data_dir, args.cache,
                               args.tile_size, args.n_per_image)

    model = meta_train(tiles, args)
    save_pretrained(args.output, model, args)


if __name__ == "__main__":
    main()
