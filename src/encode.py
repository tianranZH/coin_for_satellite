import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
import rasterio
from scipy.ndimage import median_filter

from model import INRSiren
from tiling import tile_image, sample_random_tiles
from quantize import quantize_phi

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_image(path):
    with rasterio.open(path) as src:
        nodata = src.nodata
        img = src.read(1).astype(np.float32)
        profile = dict(src.profile)
    invalid = ~np.isfinite(img)
    if nodata is not None:
        invalid |= (img == nodata)
    n_nodata = int(invalid.sum())
    if n_nodata > 0:
        valid = ~invalid
        img[invalid] = median_filter(img, size=3)[invalid]
        still_bad = ~np.isfinite(img)
        if still_bad.any():
            img[still_bad] = np.median(img[valid])
    print(f"Loaded {path}: {img.shape}, dtype={img.dtype}, nodata pixels filled={n_nodata}")
    profile["transform"] = list(profile["transform"])[:6]
    return img, profile


def normalise(x, a=0.0, b=1.0):
    x = np.asarray(x, dtype=np.float32)
    x_min, x_max = float(x.min()), float(x.max())
    rng = x_max - x_min
    if rng == 0:
        return np.full_like(x, a), 0.0, x_min
    normed = (a + (x - x_min) * (b - a) / rng).astype(np.float32)
    scale = rng / (b - a)
    offset = x_min - a * scale
    return normed, scale, offset


def make_grid(tile_size):
    x = torch.linspace(-1, 1, tile_size)
    y = torch.linspace(-1, 1, tile_size)
    gx, gy = torch.meshgrid(x, y, indexing="xy")
    return torch.stack((gx, gy), dim=-1).reshape(-1, 2).to(device)


def inner_loop_batched(model, coords, targets, latent_dim,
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


def meta_train(img_norm, args):
    grid = make_grid(args.tile_size)
    tiles_np = sample_random_tiles(img_norm, args.tile_size,
                                   n_tiles=args.n_train_tiles)
    tiles = torch.from_numpy(tiles_np).to(device)
    print(f"Meta-training on {tiles.shape[0]} random tiles")

    model = INRSiren(
        in_features=2, hidden_features=args.hidden_features,
        hidden_layers=args.hidden_layers, out_features=1,
        w0=args.w0, latent_dim=args.latent_dim,
        modulation_layers=args.modulation_layers,
        use_scale=args.scale_shift, output_bias=args.output_bias,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.meta_lr)
    scheduler = None
    if args.meta_lr_min is not None:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.meta_steps, eta_min=args.meta_lr_min)

    best_loss = float("inf")
    best_state = None
    no_improve = 0

    for step in range(args.meta_steps):
        optimizer.zero_grad()
        idx = np.random.choice(len(tiles), args.meta_batch, replace=False)
        batch = tiles[idx].reshape(args.meta_batch, -1, 1)

        phi = inner_loop_batched(model, grid, batch, args.latent_dim,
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
                print(f"Early stop at step {step} (no improvement for {args.early_stop} steps)")
                break

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        if step % 100 == 0:
            lr_now = optimizer.param_groups[0]["lr"]
            print(f"  step {step:>5d}  loss={loss.item():.6f}  best={best_loss:.6f}  lr={lr_now:.2e}",
                  flush=True)

        if step >= 500 and step % 500 == 0 and best_state is not None:
            ckpt_path = Path(args.output) / "checkpoint_best.pth"
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(best_state, ckpt_path)

    model.load_state_dict(best_state)
    print(f"Meta-training done. Best outer loss: {best_loss:.6f}")
    return model, grid


def encode_tiles(model, grid, img_norm, args):
    stride = args.stride or args.tile_size
    tiles_np, spatial_shape = tile_image(
        img_norm, args.tile_size, stride=stride,
    )
    n_tiles = tiles_np.shape[0]
    targets = torch.from_numpy(tiles_np).to(device).reshape(n_tiles, -1, 1)
    phi_map = torch.zeros(n_tiles, args.latent_dim, device=device)
    model.eval()

    print(f"Encoding {n_tiles} tiles (stride={stride})...")
    for start in range(0, n_tiles, args.encode_batch):
        end = min(start + args.encode_batch, n_tiles)
        batch = targets[start:end]
        phi_batch = inner_loop_batched(
            model, grid, batch, args.latent_dim,
            n_steps=args.inner_steps_encode, lr=args.inner_lr,
            create_graph=False,
        )
        phi_map[start:end] = phi_batch
        if (start // args.encode_batch) % 20 == 0:
            print(f"  encoded {end}/{n_tiles} tiles")

    return phi_map, spatial_shape


def save_archive(path, model, phi_codes, meta):
    buf_model = io.BytesIO()
    torch.save(model.state_dict(), buf_model)

    buf_codes = io.BytesIO()
    np.save(buf_codes, phi_codes)

    # create path if it doesn't exist
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).mkdir(parents=True, exist_ok=True)
    # save json, pth, npy seperately first
    json_path = Path(path) / "meta.json"
    model_path = Path(path) / "model.pth"
    codes_path = Path(path) / "phi_codes.npy"
    with open(json_path, "w") as f:
        json.dump(meta, f, indent=2)
    with open(model_path, "wb") as f:
        f.write(buf_model.getvalue())
    with open(codes_path, "wb") as f:
        f.write(buf_codes.getvalue())

    zip_path = Path(path) / "archive.zip"

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("meta.json", json.dumps(meta, indent=2))
        zf.writestr("model.pth", buf_model.getvalue())
        zf.writestr("phi_codes.npy", buf_codes.getvalue())

    size_kb = zip_path.stat().st_size / 1024
    print(f"Saved archive: {zip_path} ({size_kb:.1f} KB)")


def main():
    p = argparse.ArgumentParser(description="COIN++ INR image encoder")
    p.add_argument("--input", required=True, help="Input GeoTIFF path")
    p.add_argument("--output", required=True, help="Output dir")

    g = p.add_argument_group("tiling")
    g.add_argument("--tile-size", type=int, default=64)
    g.add_argument("--stride", type=int, default=None,
                   help="Tile stride (default: tile-size, i.e. non-overlapping)")
    g.add_argument("--margin", type=int, default=0,
                   help="Edge pixels to discard per side during reassembly")

    g = p.add_argument_group("model")
    g.add_argument("--latent-dim", type=int, default=256)
    g.add_argument("--hidden-features", type=int, default=128)
    g.add_argument("--hidden-layers", type=int, default=3)
    g.add_argument("--modulation-layers", type=int, default=1,
                   help="Layers in latent-to-modulation MLP (1=linear, 3=COIN++ default)")
    g.add_argument("--w0", type=float, default=30.0)
    g.add_argument("--scale-shift", action="store_true",
                   help="Use COIN++ scale+shift modulation instead of shift-only")
    g.add_argument("--output-bias", type=float, default=0.0,
                   help="Add constant bias to model output (COIN++ uses 0.5)")
    g.add_argument("--pretrained", type=str, default=None,
                   help="Path to pretrained model dir (skips meta-training)")

    g = p.add_argument_group("meta-training")
    g.add_argument("--n-train-tiles", type=int, default=4000)
    g.add_argument("--meta-steps", type=int, default=20000)
    g.add_argument("--meta-batch", type=int, default=16)
    g.add_argument("--meta-lr", type=float, default=1e-4)
    g.add_argument("--inner-steps-train", type=int, default=3)
    g.add_argument("--inner-lr", type=float, default=1e-2)
    g.add_argument("--early-stop", type=int, default=1000)
    g.add_argument("--delta-mse", type=float, default=1e-6)
    g.add_argument("--meta-lr-min", type=float, default=None,
                   help="Min LR for cosine schedule (None=flat LR)")

    g = p.add_argument_group("fine-tuning")
    g.add_argument("--finetune-steps", type=int, default=0,
                   help="Fine-tune pretrained model on this image before encoding")

    g = p.add_argument_group("encoding")
    g.add_argument("--inner-steps-encode", type=int, default=20)
    g.add_argument("--encode-batch", type=int, default=64)

    g = p.add_argument_group("quantization")
    g.add_argument("--bits", type=int, default=5)

    g = p.add_argument_group("reproducibility")
    g.add_argument("--seed", type=int, default=42)

    args = p.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # 1. Load & normalise
    img, profile = load_image(args.input)

    # 2. Meta-train or load pretrained
    grid = make_grid(args.tile_size)
    if args.pretrained:
        print(f"Loading pretrained model from {args.pretrained}")
        pt_meta_path = Path(args.pretrained) / "pretrain_meta.json"
        with open(pt_meta_path) as f:
            pt_meta = json.load(f)
        model = INRSiren(
            in_features=2, hidden_features=pt_meta["hidden_features"],
            hidden_layers=pt_meta["hidden_layers"], out_features=1,
            w0=pt_meta["w0"], latent_dim=pt_meta["latent_dim"],
            modulation_layers=pt_meta.get("modulation_layers", 1),
            use_scale=pt_meta.get("use_scale", False),
            output_bias=pt_meta.get("output_bias", 0.0),
        ).to(device)
        state = torch.load(Path(args.pretrained) / "pretrained.pth",
                           map_location=device, weights_only=True)
        model.load_state_dict(state)
        args.latent_dim = pt_meta["latent_dim"]
        args.hidden_features = pt_meta["hidden_features"]
        args.hidden_layers = pt_meta["hidden_layers"]
        args.modulation_layers = pt_meta.get("modulation_layers", 1)
        args.w0 = pt_meta["w0"]
        args.scale_shift = pt_meta.get("use_scale", False)
        args.output_bias = pt_meta.get("output_bias", 0.0)

        # Use the same normalization the model was pretrained with
        cache_meta_path = pt_meta.get("cache_meta")
        cache_meta = None
        if cache_meta_path and Path(cache_meta_path).exists():
            with open(cache_meta_path) as f:
                cache_meta = json.load(f)
        else:
            for search_dir in [Path(args.pretrained).parent, Path("data")]:
                for cp in sorted(search_dir.glob("*_meta.json")):
                    if cp.name == "pretrain_meta.json":
                        continue
                    with open(cp) as f:
                        candidate = json.load(f)
                    if "vmin" in candidate:
                        cache_meta = candidate
                        print(f"Found cache meta at {cp}")
                        break
                if cache_meta:
                    break
        if cache_meta and "vmin" in cache_meta:
            vmin, vmax = cache_meta["vmin"], cache_meta["vmax"]
            rng = vmax - vmin
            img_f = img.astype(np.float32)
            img_min, img_max = float(img_f.min()), float(img_f.max())
            if img_min < vmin or img_max > vmax:
                pct_outside = ((img_f < vmin) | (img_f > vmax)).sum() / img_f.size * 100
                print(f"WARNING: image range [{img_min:.2f}, {img_max:.2f}] "
                      f"exceeds pretrain range [{vmin:.2f}, {vmax:.2f}] "
                      f"({pct_outside:.1f}% of pixels will be clipped)")
            img_norm = ((img_f - vmin) / rng).clip(0, 1).astype(np.float32)
            scale = rng
            offset = vmin
            print(f"Using pretrain normalization: [{vmin:.2f}, {vmax:.2f}]")
        else:
            img_norm, scale, offset = normalise(img)
            print("WARNING: cache meta not found, using per-image normalization")
    else:
        img_norm, scale, offset = normalise(img)
        model, grid = meta_train(img_norm, args)

    # 2b. Optional fine-tune on this image
    if args.finetune_steps > 0:
        print(f"Fine-tuning on test image for {args.finetune_steps} steps...")
        model.train()
        ft_tiles_np = sample_random_tiles(img_norm, args.tile_size,
                                          n_tiles=args.n_train_tiles)
        ft_tiles = torch.from_numpy(ft_tiles_np).to(device)
        ft_opt = torch.optim.Adam(model.parameters(), lr=args.meta_lr)
        ft_scheduler = None
        if args.meta_lr_min is not None:
            ft_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                ft_opt, T_max=args.finetune_steps, eta_min=args.meta_lr_min)
        ft_best_loss = float("inf")
        ft_best_state = None
        ft_no_improve = 0
        ft_patience = min(args.early_stop, max(2000, args.finetune_steps // 3))
        for step in range(args.finetune_steps):
            ft_opt.zero_grad()
            idx = np.random.choice(len(ft_tiles), args.meta_batch, replace=False)
            batch = ft_tiles[idx].reshape(args.meta_batch, -1, 1)
            phi = inner_loop_batched(model, grid, batch, args.latent_dim,
                                     n_steps=args.inner_steps_train,
                                     lr=args.inner_lr, create_graph=True)
            coords_exp = grid.unsqueeze(0).expand(args.meta_batch, -1, -1)
            pred = model(coords_exp, phi)
            loss = torch.nn.functional.mse_loss(pred, batch)
            if loss.item() < ft_best_loss - args.delta_mse:
                ft_best_loss = loss.item()
                ft_best_state = {k: v.clone() for k, v in model.state_dict().items()}
                ft_no_improve = 0
            else:
                ft_no_improve += 1
                if ft_no_improve >= ft_patience:
                    print(f"  Fine-tune early stop at step {step}")
                    break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            ft_opt.step()
            if ft_scheduler is not None:
                ft_scheduler.step()
            if step % 100 == 0:
                lr_now = ft_opt.param_groups[0]["lr"]
                print(f"  ft step {step:>5d}  loss={loss.item():.6f}  best={ft_best_loss:.6f}  lr={lr_now:.2e}",
                      flush=True)
        if ft_best_state:
            model.load_state_dict(ft_best_state)
        print(f"Fine-tuning done. Best loss: {ft_best_loss:.6f}")

    # 3. Encode all tiles
    phi_map, spatial_shape = encode_tiles(model, grid, img_norm, args)

    # 4. Quantize
    codes, lo, hi = quantize_phi(phi_map, args.bits)
    print(f"Quantized to {args.bits}b: codes shape={codes.shape}, "
          f"unique bins={len(np.unique(codes))}/{2**args.bits}")

    # 5. Pack metadata & save archive
    stride = args.stride or args.tile_size
    meta = {
        "tile_size": args.tile_size,
        "stride": stride,
        "margin": args.margin,
        "spatial_shape": list(spatial_shape),
        "latent_dim": args.latent_dim,
        "hidden_features": args.hidden_features,
        "hidden_layers": args.hidden_layers,
        "modulation_layers": args.modulation_layers,
        "w0": args.w0,
        "use_scale": args.scale_shift,
        "output_bias": args.output_bias,
        "bits": args.bits,
        "quant_lo": lo,
        "quant_hi": hi,
        "scale": float(scale),
        "offset": float(offset),
        "profile": {k: v for k, v in profile.items()
                    if k in ("driver", "dtype", "width", "height", "count",
                             "crs", "transform", "nodata")},
    }
    if meta["profile"].get("crs"):
        meta["profile"]["crs"] = str(meta["profile"]["crs"])

    save_archive(args.output, model, codes, meta)


if __name__ == "__main__":
    main()
