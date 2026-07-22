import argparse
import os
import tempfile
from pathlib import Path

import numpy as np
import rasterio

from decode import decode_image, load_archive, build_model, make_grid, \
    decode_tiles, _resolve_archive
from tiling import tile_image
from quantize import dequantize_phi


def load_original(path):
    with rasterio.open(path) as src:
        img = src.read(1).astype(np.float32)
        nodata = src.nodata
    return img, nodata


def compute_metrics(original, reconstructed, file_bytes, nodata=None):
    h, w = reconstructed.shape
    orig = original[:h, :w].copy()
    recon = reconstructed.copy()

    if nodata is not None:
        valid = orig != nodata
        orig = orig[valid]
        recon = recon[valid]
    else:
        orig = orig.ravel()
        recon = recon.ravel()

    n_pixels = len(orig)
    diff = np.abs(orig - recon)
    mse = float(np.mean((orig - recon) ** 2))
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
        "mean_ad": float(diff.mean()),
        "max_ad": float(diff.max()),
    }


def diagnose_tiles(archive_path, original, batch_size=64, top_k=10):
    """Find the worst-reconstructed tiles and report their locations."""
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
    if nodata is not None:
        from scipy.ndimage import median_filter
        invalid = orig_filled == nodata
        orig_filled[invalid] = median_filter(orig_filled, size=3)[invalid]
        orig_filled[orig_filled == nodata] = np.median(orig_filled[~invalid])

    orig_tiles, _ = tile_image(orig_filled, tile_size, stride=stride)

    n_tiles = recon_tiles.shape[0]
    tile_mad = np.zeros(n_tiles, dtype=np.float32)
    tile_max = np.zeros(n_tiles, dtype=np.float32)
    for i in range(n_tiles):
        diff = np.abs(recon_tiles[i] * meta["scale"] + meta["offset"]
                      - orig_tiles[i])
        tile_mad[i] = diff.mean()
        tile_max[i] = diff.max()

    # tile grid dimensions
    h, w = meta["spatial_shape"]
    pad_h = (tile_size - h % tile_size) % tile_size if stride == tile_size else (tile_size - (h - tile_size) % stride) % stride
    pad_w = (tile_size - w % tile_size) % tile_size if stride == tile_size else (tile_size - (w - tile_size) % stride) % stride
    padded_h, padded_w = h + pad_h, w + pad_w
    n_cols = (padded_w - tile_size) // stride + 1

    worst = np.argsort(tile_max)[::-1][:top_k]
    print(f"\nTop {top_k} worst tiles (by MaxAD):")
    print(f"{'Rank':>4s} {'Tile#':>6s} {'Row':>5s} {'Col':>5s} {'Y':>6s} {'X':>6s} "
          f"{'MeanAD':>8s} {'MaxAD':>8s} {'TileMean':>10s} {'TileStd':>10s}")
    print("-" * 75)
    for rank, idx in enumerate(worst):
        row = idx // n_cols
        col = idx % n_cols
        y, x = row * stride, col * stride
        t = orig_tiles[idx]
        print(f"{rank+1:>4d} {idx:>6d} {row:>5d} {col:>5d} {y:>6d} {x:>6d} "
              f"{tile_mad[idx]:>8.1f} {tile_max[idx]:>8.1f} "
              f"{t.mean():>10.1f} {t.std():>10.1f}")

    print(f"\nTile error distribution: "
          f"median MeanAD={np.median(tile_mad):.1f}, "
          f"p95={np.percentile(tile_mad, 95):.1f}, "
          f"p99={np.percentile(tile_mad, 99):.1f}, "
          f"max={tile_mad.max():.1f}")


def evaluate_jp2(original, nodata, qualities, orig_dtype="int16"):
    h, w = original.shape
    results = {}

    with tempfile.TemporaryDirectory() as tmpdir:
        for q in qualities:
            jp2_path = os.path.join(tmpdir, f"q{q}.jp2")
            img_int = original.astype(orig_dtype)
            with rasterio.open(jp2_path, "w", driver="JP2OpenJPEG",
                               height=h, width=w, count=1,
                               dtype=orig_dtype, quality=q) as dst:
                dst.write(img_int, 1)

            file_bytes = os.path.getsize(jp2_path)

            with rasterio.open(jp2_path) as src:
                jp2_recon = src.read(1).astype(np.float32)

            metrics = compute_metrics(original, jp2_recon, file_bytes, nodata)
            results[f"JP2 q={q}"] = metrics

    return results


def print_table(results):
    header = f"{'Method':<25s} {'Size KB':>10s} {'Ratio':>8s} {'bpp':>8s} {'PSNR':>8s} {'MeanAD':>8s} {'MaxAD':>8s}"
    print(header)
    print("-" * len(header))
    for name, m in results.items():
        ratio = f"{m['compression_ratio']:.1f}x" if m["compression_ratio"] else "N/A"
        psnr = f"{m['psnr']:.1f}" if m["psnr"] != float("inf") else "inf"
        print(f"{name:<25s} {m['file_kb']:>10.1f} {ratio:>8s} {m['bpp']:>8.3f} "
              f"{psnr:>8s} {m['mean_ad']:>8.1f} {m['max_ad']:>8.1f}")


def main():
    p = argparse.ArgumentParser(description="Evaluate INR compression vs JPEG2000")
    p.add_argument("--original", required=True, help="Original GeoTIFF")
    p.add_argument("--compressed", required=True, help="Compressed archive (dir or .zip)")
    p.add_argument("--jp2-qualities", type=str, default="5,10,20,40,80",
                   help="Comma-separated JP2K quality levels")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--diagnose", action="store_true",
                   help="Print per-tile error diagnostic to find bad tiles")
    args = p.parse_args()

    # Load original
    original, nodata = load_original(args.original)
    print(f"Original: {original.shape}, dtype range [{original.min():.0f}, {original.max():.0f}]")

    # Decode INR
    recon, meta = decode_image(args.compressed, batch_size=args.batch_size)
    zip_path = _resolve_archive(args.compressed)
    inr_bytes = os.path.getsize(zip_path)
    inr_metrics = compute_metrics(original, recon, inr_bytes, nodata)

    # Evaluate JP2K
    qualities = [int(q) for q in args.jp2_qualities.split(",")]
    orig_dtype = meta["profile"].get("dtype", "int16")
    jp2_results = evaluate_jp2(original, nodata, qualities, orig_dtype)

    # Print comparison table
    print()
    all_results = {f"INR {meta['bits']}b": inr_metrics, **jp2_results}
    print_table(all_results)

    # Per-tile diagnostic
    if args.diagnose:
        diagnose_tiles(args.compressed, original, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
