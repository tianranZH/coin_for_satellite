import argparse
import os
import tempfile
from pathlib import Path

import numpy as np
import rasterio

from decode import decode_image, load_archive, build_model, make_grid, \
    decode_tiles, _resolve_archive
from tiling import tile_image, _pad_amount
from quantize import dequantize_phi


def load_original(path):
    with rasterio.open(path) as src:
        img = src.read(1).astype(np.float32)
        nodata = src.nodata
        orig_profile = dict(src.profile)
    return img, nodata, orig_profile


def compute_metrics(original, reconstructed, file_bytes, nodata=None):
    h, w = reconstructed.shape
    orig = original[:h, :w].copy()
    recon = reconstructed.copy()

    valid = np.isfinite(orig)
    if nodata is not None:
        valid &= orig != nodata
    if valid.all():
        orig = orig.ravel()
        recon = recon.ravel()
    else:
        orig = orig[valid]
        recon = recon[valid]

    n_pixels = len(orig)
    signed_diff = recon - orig
    diff = np.abs(signed_diff)
    mse = float(np.mean(signed_diff ** 2))
    peak = float(orig.max() - orig.min())
    psnr = 10 * np.log10(peak ** 2 / mse) if mse > 0 else float("inf")

    raw_bytes = n_pixels * 2  # int16 baseline
    return {
        "file_bytes": file_bytes,
        "file_kb": file_bytes / 1024,
        "raw_bytes": raw_bytes,
        "compression_ratio": raw_bytes / file_bytes if file_bytes > 0 else 0,
        "bpp": file_bytes * 8 / n_pixels,
        "psnr": psnr,
        "mean_dn_orig": float(orig.mean()),
        "mean_dn_recon": float(recon.mean()),
        "mean_bias": float(signed_diff.mean()),
        "mean_ad": float(diff.mean()),
        "max_ad": float(diff.max()),
    }


def diagnose_tiles(archive_path, original, batch_size=64, top_k=10):
    """Find the worst-reconstructed tiles, duplicate codes, and nodata tiles."""
    meta, state_dict, codes = load_archive(archive_path)
    model = build_model(meta)
    model.load_state_dict(state_dict)

    phi_map = dequantize_phi(codes, meta["bits"], meta["quant_lo"],
                             meta["quant_hi"], device="cpu")

    tile_size = meta["tile_size"]
    stride = meta["stride"]
    grid = make_grid(tile_size)

    recon_tiles = decode_tiles(model, phi_map.to(grid.device), grid, tile_size,
                               batch_size=batch_size)

    # Fill nodata same way encoder did, for fair comparison
    orig_filled = original.copy()
    nodata = meta["profile"].get("nodata")
    invalid_mask = ~np.isfinite(orig_filled)
    if nodata is not None:
        invalid_mask |= (orig_filled == nodata)
    if invalid_mask.any():
        from scipy.ndimage import median_filter
        valid_vals = orig_filled[~invalid_mask]
        orig_filled[invalid_mask] = median_filter(orig_filled, size=3)[invalid_mask]
        still_bad = ~np.isfinite(orig_filled)
        if still_bad.any():
            orig_filled[still_bad] = np.median(valid_vals)

    orig_tiles, _ = tile_image(orig_filled, tile_size, stride=stride)

    # Also tile the raw original to detect nodata tiles
    raw_tiles, _ = tile_image(original, tile_size, stride=stride)

    n_tiles = recon_tiles.shape[0]
    tile_mad = np.zeros(n_tiles, dtype=np.float32)
    tile_max = np.zeros(n_tiles, dtype=np.float32)
    tile_nodata_frac = np.zeros(n_tiles, dtype=np.float32)
    for i in range(n_tiles):
        diff = np.abs(recon_tiles[i] * meta["scale"] + meta["offset"]
                      - orig_tiles[i])
        tile_mad[i] = diff.mean()
        tile_max[i] = diff.max()
        raw_t = raw_tiles[i]
        tile_nodata_frac[i] = (~np.isfinite(raw_t)).sum() / raw_t.size
        if nodata is not None:
            tile_nodata_frac[i] = max(tile_nodata_frac[i],
                                      (raw_t == nodata).sum() / raw_t.size)

    # tile grid dimensions
    h, w = meta["spatial_shape"]
    pad_h = _pad_amount(h, tile_size, stride)
    pad_w = _pad_amount(w, tile_size, stride)
    padded_h, padded_w = h + pad_h, w + pad_w
    n_cols = (padded_w - tile_size) // stride + 1

    # --- Duplicate code analysis ---
    codes_flat = codes.reshape(n_tiles, -1)
    _, inverse, counts = np.unique(codes_flat, axis=0,
                                   return_inverse=True, return_counts=True)
    dup_groups = np.where(counts > 1)[0]
    n_dup_tiles = counts[counts > 1].sum()

    print(f"\n{'='*70}")
    print("DUPLICATE CODE ANALYSIS")
    print(f"{'='*70}")
    print(f"Quantization: {meta['bits']} bits ({2**meta['bits']} bins), "
          f"latent_dim={meta['latent_dim']}")
    print(f"Phi range: [{meta['quant_lo']:.6f}, {meta['quant_hi']:.6f}] "
          f"(span={meta['quant_hi']-meta['quant_lo']:.6f})")
    print(f"Unique code vectors: {len(counts)} / {n_tiles} "
          f"({len(counts)/n_tiles*100:.1f}%)")
    print(f"Tiles with duplicate codes: {n_dup_tiles} "
          f"({n_dup_tiles/n_tiles*100:.1f}%)")

    if len(dup_groups) > 0:
        print(f"\nDuplicate groups (top 5):")
        top_dups = np.argsort(counts)[::-1]
        for rank, g in enumerate(top_dups[:5]):
            if counts[g] <= 1:
                break
            members = np.where(inverse == g)[0]
            nd_frac = tile_nodata_frac[members].mean()
            mean_val = orig_tiles[members].mean()
            mean_std = orig_tiles[members].std(axis=(1, 2)).mean()
            print(f"  Group {rank+1}: {counts[g]} tiles, "
                  f"avg nodata={nd_frac:.0%}, "
                  f"mean value={mean_val:.2f}, "
                  f"within-tile std={mean_std:.4f}")
            if nd_frac > 0.5:
                print(f"    → These are nodata-filled tiles (all reconstructed identically)")

    # --- Nodata tile summary ---
    full_nodata = tile_nodata_frac >= 1.0
    partial_nodata = (tile_nodata_frac > 0) & (tile_nodata_frac < 1.0)
    print(f"\nNodata tiles: {full_nodata.sum()} fully nodata, "
          f"{partial_nodata.sum()} partial, "
          f"{(tile_nodata_frac == 0).sum()} clean")

    # --- Valid-only error stats ---
    valid_tiles = tile_nodata_frac == 0
    if valid_tiles.any():
        v_mad = tile_mad[valid_tiles]
        print(f"\nError (valid tiles only, n={valid_tiles.sum()}):")
        print(f"  MeanAD: median={np.median(v_mad):.2f}, "
              f"p95={np.percentile(v_mad, 95):.2f}, "
              f"p99={np.percentile(v_mad, 99):.2f}, "
              f"max={v_mad.max():.2f}")

    # --- Worst tiles ---
    worst = np.argsort(tile_max)[::-1][:top_k]
    print(f"\nTop {top_k} worst tiles (by MaxAD):")
    print(f"{'Rank':>4s} {'Tile#':>6s} {'Row':>5s} {'Col':>5s} {'Y':>6s} {'X':>6s} "
          f"{'MeanAD':>8s} {'MaxAD':>8s} {'TileMean':>10s} {'TileStd':>10s} "
          f"{'Nodata%':>8s}")
    print("-" * 85)
    for rank, idx in enumerate(worst):
        row = idx // n_cols
        col = idx % n_cols
        y, x = row * stride, col * stride
        t = orig_tiles[idx]
        print(f"{rank+1:>4d} {idx:>6d} {row:>5d} {col:>5d} {y:>6d} {x:>6d} "
              f"{tile_mad[idx]:>8.1f} {tile_max[idx]:>8.1f} "
              f"{t.mean():>10.1f} {t.std():>10.1f} "
              f"{tile_nodata_frac[idx]:>7.0%}")

    print(f"\nAll tiles error distribution: "
          f"median MeanAD={np.median(tile_mad):.2f}, "
          f"p95={np.percentile(tile_mad, 95):.2f}, "
          f"p99={np.percentile(tile_mad, 99):.2f}, "
          f"max={tile_mad.max():.2f}")


def evaluate_jp2(original, nodata, qualities, orig_dtype="int16",
                 save_dir=None, profile=None):
    h, w = original.shape
    results = {}

    img_clean = original.copy()
    if nodata is not None:
        invalid = ~np.isfinite(img_clean) | (img_clean == nodata)
    else:
        invalid = ~np.isfinite(img_clean)
    if invalid.any():
        fill_val = np.median(img_clean[~invalid]) if (~invalid).any() else 0
        img_clean[invalid] = fill_val

    needs_scaling = np.dtype(orig_dtype).kind == "f" or np.dtype(orig_dtype) not in (
        np.dtype("int16"), np.dtype("uint16"), np.dtype("int32"),
        np.dtype("uint32"), np.dtype("uint8"),
    )
    if needs_scaling:
        vmin = float(img_clean.min())
        vmax = float(img_clean.max())
        jp2_scale = 65534.0 / (vmax - vmin) if vmax > vmin else 1.0
        jp2_offset = vmin
        jp2_dtype = "uint16"
    else:
        jp2_scale = None
        jp2_offset = None
        jp2_dtype = orig_dtype

    geo_kwargs = {}
    if profile:
        if profile.get("crs"):
            geo_kwargs["crs"] = profile["crs"]
        if profile.get("transform"):
            from rasterio.transform import Affine
            t = profile["transform"]
            geo_kwargs["transform"] = Affine(*t[:6]) if not isinstance(t, Affine) else t

    tmpdir_ctx = None if save_dir else tempfile.TemporaryDirectory()
    outdir = save_dir if save_dir else tmpdir_ctx.__enter__()
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    try:
        for q in qualities:
            jp2_path = os.path.join(outdir, f"q{q}.jp2")
            if jp2_scale is not None:
                img_int = np.round((img_clean - jp2_offset) * jp2_scale).clip(
                    0, 65534).astype(jp2_dtype)
            else:
                img_int = img_clean.astype(jp2_dtype)
            with rasterio.open(jp2_path, "w", driver="JP2OpenJPEG",
                               height=h, width=w, count=1,
                               dtype=jp2_dtype, quality=q,
                               **geo_kwargs) as dst:
                dst.write(img_int, 1)

            file_bytes = os.path.getsize(jp2_path)

            with rasterio.open(jp2_path) as src:
                jp2_recon = src.read(1).astype(np.float32)
            if jp2_scale is not None:
                jp2_recon = jp2_recon / jp2_scale + jp2_offset

            metrics = compute_metrics(original, jp2_recon, file_bytes, nodata)
            results[f"JP2 q={q}"] = metrics
            if save_dir:
                print(f"  Saved {jp2_path}")
    finally:
        if tmpdir_ctx:
            tmpdir_ctx.__exit__(None, None, None)

    return results


def print_table(results):
    header = (f"{'Method':<25s} {'Size KB':>10s} {'Ratio':>8s} {'bpp':>8s} "
              f"{'PSNR':>8s} {'MeanOrig':>10s} {'MeanRecon':>10s} "
              f"{'Bias':>8s} {'MeanAD':>8s} {'MaxAD':>8s}")
    print(header)
    print("-" * len(header))
    for name, m in results.items():
        ratio = f"{m['compression_ratio']:.1f}x" if m["compression_ratio"] else "N/A"
        psnr = f"{m['psnr']:.1f}" if m["psnr"] != float("inf") else "inf"
        print(f"{name:<25s} {m['file_kb']:>10.1f} {ratio:>8s} {m['bpp']:>8.3f} "
              f"{psnr:>8s} {m['mean_dn_orig']:>10.2f} {m['mean_dn_recon']:>10.2f} "
              f"{m['mean_bias']:>8.2f} {m['mean_ad']:>8.2f} {m['max_ad']:>8.2f}")


def main():
    p = argparse.ArgumentParser(description="Evaluate INR compression vs JPEG2000")
    p.add_argument("--original", required=True, help="Original GeoTIFF")
    p.add_argument("--compressed", required=True, help="Compressed archive (dir or .zip)")
    p.add_argument("--jp2-qualities", type=str, default="5,10,20,40,80",
                   help="Comma-separated JP2K quality levels")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--diagnose", action="store_true",
                   help="Print per-tile error diagnostic to find bad tiles")
    p.add_argument("--save-jp2", type=str, default=None,
                   help="Save JP2 outputs to this directory (georeferenced, for QGIS)")
    args = p.parse_args()

    # Load original
    original, nodata, orig_profile = load_original(args.original)
    print(f"Original: {original.shape}, dtype range [{original.min():.0f}, {original.max():.0f}]")

    # Decode INR
    recon, meta = decode_image(args.compressed, batch_size=args.batch_size)
    zip_path = _resolve_archive(args.compressed)
    inr_bytes = os.path.getsize(zip_path)
    inr_metrics = compute_metrics(original, recon, inr_bytes, nodata)

    # Evaluate JP2K
    qualities = [int(q) for q in args.jp2_qualities.split(",")]
    orig_dtype = meta["profile"].get("dtype", "int16")
    jp2_results = evaluate_jp2(original, nodata, qualities, orig_dtype,
                              save_dir=args.save_jp2, profile=orig_profile)

    # Print comparison table
    print()
    all_results = {f"INR {meta['bits']}b": inr_metrics, **jp2_results}
    print_table(all_results)

    # Per-tile diagnostic
    if args.diagnose:
        diagnose_tiles(args.compressed, original, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
