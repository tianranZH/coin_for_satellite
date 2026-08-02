import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
import rasterio
from rasterio.transform import Affine

from model import INRSiren
from tiling import untile_image
from quantize import dequantize_phi

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _resolve_archive(path):
    """Accept either a .zip file or a directory containing archive.zip."""
    p = Path(path)
    if p.is_dir():
        return p / "archive.zip"
    return p


def load_archive(path):
    zip_path = _resolve_archive(path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        meta = json.loads(zf.read("meta.json"))

        buf = io.BytesIO(zf.read("model.pth"))
        state_dict = torch.load(buf, map_location=device, weights_only=True)

        buf = io.BytesIO(zf.read("phi_codes.npy"))
        codes = np.load(buf)

    return meta, state_dict, codes


def build_model(meta):
    model = INRSiren(
        in_features=2,
        hidden_features=meta["hidden_features"],
        hidden_layers=meta["hidden_layers"],
        out_features=1,
        modulation_layers=meta.get("modulation_layers", 1),
        w0=meta["w0"],
        latent_dim=meta["latent_dim"],
        use_scale=meta.get("use_scale", False),
        output_bias=meta.get("output_bias", 0.0),
    ).to(device)
    return model


def make_grid(tile_size):
    x = torch.linspace(-1, 1, tile_size)
    y = torch.linspace(-1, 1, tile_size)
    gx, gy = torch.meshgrid(x, y, indexing="xy")
    return torch.stack((gx, gy), dim=-1).reshape(-1, 2).to(device)


def decode_tiles(model, phi_map, grid, tile_size, batch_size=64):
    n_tiles = phi_map.shape[0]
    recon = np.zeros((n_tiles, tile_size, tile_size), dtype=np.float32)
    model.eval()

    for start in range(0, n_tiles, batch_size):
        end = min(start + batch_size, n_tiles)
        coords_exp = grid.unsqueeze(0).expand(end - start, -1, -1)
        with torch.no_grad():
            pred = model(coords_exp, phi_map[start:end])
        recon[start:end] = pred.reshape(-1, tile_size, tile_size).cpu().numpy()

    return recon


def decode_image(archive_path, batch_size=64):
    meta, state_dict, codes = load_archive(archive_path)

    model = build_model(meta)
    model.load_state_dict(state_dict)

    phi_map = dequantize_phi(codes, meta["bits"], meta["quant_lo"],
                             meta["quant_hi"], device=device)

    tile_size = meta["tile_size"]
    grid = make_grid(tile_size)

    recon_tiles = decode_tiles(model, phi_map, grid, tile_size,
                               batch_size=batch_size)

    spatial_shape = tuple(meta["spatial_shape"])
    stride = meta["stride"]
    margin = meta.get("margin", 0)
    recon_norm = untile_image(recon_tiles, spatial_shape, tile_size,
                              stride=stride, margin=margin)

    recon_dn = recon_norm * meta["scale"] + meta["offset"]
    return recon_dn, meta


def write_geotiff(path, img, meta):
    profile = meta["profile"]
    h, w = img.shape
    write_profile = {
        "driver": profile.get("driver", "GTiff"),
        "dtype": profile.get("dtype", "float32"),
        "width": w,
        "height": h,
        "count": 1,
        "nodata": profile.get("nodata"),
    }
    if profile.get("crs"):
        write_profile["crs"] = profile["crs"]
    if profile.get("transform"):
        write_profile["transform"] = Affine(*profile["transform"][:6])

    out_dtype = np.dtype(write_profile["dtype"])
    if np.issubdtype(out_dtype, np.integer):
        img = np.round(img).astype(out_dtype)

    with rasterio.open(path, "w", **write_profile) as dst:
        dst.write(img[:h, :w], 1)

    print(f"Wrote {path}: {w}x{h}, dtype={write_profile['dtype']}")


def main():
    p = argparse.ArgumentParser(description="COIN++ INR image decoder")
    p.add_argument("--input", required=True, help="Compressed .zip archive")
    p.add_argument("--output", required=True, help="Output GeoTIFF path")
    p.add_argument("--batch-size", type=int, default=64)
    args = p.parse_args()

    recon, meta = decode_image(args.input, batch_size=args.batch_size)
    write_geotiff(args.output, recon, meta)


if __name__ == "__main__":
    main()
