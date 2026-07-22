"""Fetch satellite imagery from Google Earth Engine.

Usage examples:
    # Match HLS tile/date, download S2 L1C ±3 months (default), max 20 images
    python src/fetch_s2.py --match-hls HLS.L30.T30UXD.2026145T105715.v2.0.B10.tif

    # Same but try HLS collection first
    python src/fetch_s2.py --match-hls HLS.L30.T30UXD.2026145T105715.v2.0.B10.tif --collection hls_l30

    # Download S2 L1C for all AOIs for a full year
    python src/fetch_s2.py --aoi all --collection s2_l1c --year 2025

    # Download Landsat 9 L1 for a specific MGRS tile and date range
    python src/fetch_s2.py --tile 30UXD --collection landsat9 --start 2025-03-01 --end 2025-09-01
"""

import os
import ee
import geedim as gd
from loguru import logger
from pathlib import Path
import json
import yaml
import argparse
from datetime import datetime, timedelta


AOI_FILE = Path(__file__).parent / "aois.geojson"
CONFIG_FILE = Path(__file__).resolve().parent.parent / "config_gee.yaml"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "gee_downloads"


def load_project_id() -> str | None:
    if CONFIG_FILE.exists():
        with open(CONFIG_FILE) as f:
            cfg = yaml.safe_load(f)
        return cfg.get("gee", {}).get("project_id")
    return None

COLLECTIONS = {
    "hls_l30": "NASA/HLS/HLSL30/v002",
    "hls_s30": "NASA/HLS/HLSS30/v002",
    "s2_l1c": "COPERNICUS/S2_HARMONIZED",
    "landsat9": "LANDSAT/LC09/C02/T1_TOA",
    "landsat8": "LANDSAT/LC08/C02/T1_TOA",
}

CLOUD_PROP = {
    "hls_l30": "CLOUD_COVERAGE",
    "hls_s30": "CLOUD_COVERAGE",
    "s2_l1c": "CLOUDY_PIXEL_PERCENTAGE",
    "landsat9": "CLOUD_COVER",
    "landsat8": "CLOUD_COVER",
}


def load_aois(aoi_filter: str | None = None) -> list[dict]:
    with open(AOI_FILE) as f:
        fc = json.load(f)
    features = fc["features"]
    if aoi_filter:
        features = [ft for ft in features if ft["properties"]["id"] == aoi_filter]
        if not features:
            raise ValueError(f"AOI '{aoi_filter}' not found in {AOI_FILE}")
    return features


def parse_hls_filename(filename: str) -> dict:
    parts = Path(filename).stem.split(".")
    tile = parts[2][1:]  # T30UXD -> 30UXD
    date_str = parts[3]
    year, doy = int(date_str[:4]), int(date_str[4:7])
    date = datetime(year, 1, 1) + timedelta(days=doy - 1)
    return {"sensor": parts[1], "tile": tile, "date": date}


def mgrs_to_epsg(tile_id: str) -> str:
    zone = int(tile_id[:2])
    is_north = tile_id[2] >= "N"
    return f"EPSG:{32600 + zone}" if is_north else f"EPSG:{32700 + zone}"


def coords_to_epsg(coords: list[list[float]]) -> str:
    lons = [c[0] for c in coords]
    lats = [c[1] for c in coords]
    lon = sum(lons) / len(lons)
    lat = sum(lats) / len(lats)
    zone = int((lon + 180) / 6) + 1
    return f"EPSG:{32600 + zone}" if lat >= 0 else f"EPSG:{32700 + zone}"


def get_tile_geometry(tile_id: str) -> ee.Geometry:
    sample = (
        ee.ImageCollection("COPERNICUS/S2_HARMONIZED")
        .filter(ee.Filter.eq("MGRS_TILE", tile_id))
        .limit(1)
        .first()
    )
    geom = sample.geometry()
    if geom.getInfo() is None:
        raise RuntimeError(f"Could not find MGRS tile {tile_id} in S2 collection")
    return geom


def query_images(
    collection_key: str,
    region: ee.Geometry,
    start_date: str,
    end_date: str,
    max_images: int = 20,
    tile_id: str | None = None,
    cloud_cover_max: float = 50.0,
) -> list[str]:
    coll_id = COLLECTIONS[collection_key]
    coll = (
        ee.ImageCollection(coll_id)
        .filterBounds(region)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lte(CLOUD_PROP[collection_key], cloud_cover_max))
    )

    if tile_id and collection_key in ("hls_l30", "hls_s30", "s2_l1c"):
        coll = coll.filter(ee.Filter.eq("MGRS_TILE", tile_id))

    coll = coll.sort("system:time_start").limit(max_images)
    ids = coll.aggregate_array("system:id").getInfo()
    logger.info(f"Found {len(ids)} images in {coll_id}")
    return ids


def download_images(
    image_ids: list[str],
    region: ee.Geometry,
    output_dir: Path,
    scale: int = 30,
    crs: str | None = None,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    for i, img_id in enumerate(image_ids):
        safe_name = img_id.replace("/", "_") + ".tif"
        out_path = output_dir / safe_name
        if out_path.exists():
            logger.info(f"[{i+1}/{len(image_ids)}] Skipping {safe_name} (exists)")
            continue
        logger.info(f"[{i+1}/{len(image_ids)}] Downloading {img_id}...")
        gd_img = gd.MaskedImage(ee.Image(img_id))
        kwargs: dict = dict(region=region, scale=scale, dtype="float32")
        if crs:
            kwargs["crs"] = crs
        gd_img.download(str(out_path), **kwargs)
        logger.info(f"Saved {out_path.name}")


def run_tile(
    tile_id: str,
    collection: str,
    start_date: str,
    end_date: str,
    max_images: int,
    scale: int,
    cloud_cover: float,
    output_dir: Path,
):
    region = get_tile_geometry(tile_id)
    crs = mgrs_to_epsg(tile_id)
    logger.info(f"Tile {tile_id} | {collection} | {start_date} to {end_date} | CRS {crs}")
    ids = query_images(
        collection, region, start_date, end_date,
        max_images=max_images, tile_id=tile_id, cloud_cover_max=cloud_cover,
    )
    if not ids:
        logger.warning(f"No images found for tile {tile_id}")
        return
    download_images(ids, region, output_dir / tile_id, scale, crs)


def run_aoi(
    aoi_filter: str | None,
    collection: str,
    start_date: str,
    end_date: str,
    max_images: int,
    scale: int,
    cloud_cover: float,
    output_dir: Path,
):
    features = load_aois(None if aoi_filter == "all" else aoi_filter)
    for feat in features:
        aoi_id = feat["properties"]["id"]
        region = ee.Geometry(feat["geometry"])
        crs = coords_to_epsg(feat["geometry"]["coordinates"][0])
        logger.info(f"AOI {aoi_id} | {collection} | {start_date} to {end_date} | CRS {crs}")
        ids = query_images(
            collection, region, start_date, end_date,
            max_images=max_images, cloud_cover_max=cloud_cover,
        )
        if not ids:
            logger.warning(f"No images found for AOI {aoi_id}")
            continue
        download_images(ids, region, output_dir / aoi_id, scale, crs)


def main():
    parser = argparse.ArgumentParser(description="Fetch imagery from Google Earth Engine")

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--match-hls", metavar="FILENAME",
        help="HLS filename to match tile and date (e.g. HLS.L30.T30UXD.2026145T105715.v2.0.B10.tif)",
    )
    mode.add_argument(
        "--aoi", metavar="ID",
        help="AOI id from aois.geojson, or 'all' for every AOI",
    )
    mode.add_argument(
        "--tile", metavar="MGRS_TILE",
        help="MGRS tile id (e.g. 30UXD)",
    )

    parser.add_argument("--collection", default="s2_l1c", choices=list(COLLECTIONS.keys()))
    parser.add_argument("--start", help="Start date YYYY-MM-DD")
    parser.add_argument("--end", help="End date YYYY-MM-DD")
    parser.add_argument("--year", type=int, help="Shorthand for --start YYYY-01-01 --end YYYY-12-31")
    parser.add_argument("--window-months", type=int, default=3,
                        help="±months around the HLS date (default: 3)")
    parser.add_argument("--max-images", type=int, default=20)
    parser.add_argument("--scale", type=int, default=30)
    parser.add_argument("--cloud-cover", type=float, default=50.0,
                        help="Max cloud cover %% (default: 50)")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--project",
                        default=os.environ.get("EE_PROJECT") or load_project_id(),
                        help="GEE Cloud project ID (default: config_gee.yaml / EE_PROJECT)")

    args = parser.parse_args()

    if args.year:
        args.start = f"{args.year}-01-01"
        args.end = f"{args.year}-12-31"

    if not args.project:
        parser.error("No GEE project ID found. Set --project, EE_PROJECT env var, or config_gee.yaml")
    gd.Initialize(project=args.project)

    if args.match_hls:
        info = parse_hls_filename(args.match_hls)
        start = (info["date"] - timedelta(days=30 * args.window_months)).strftime("%Y-%m-%d")
        end = (info["date"] + timedelta(days=30 * args.window_months)).strftime("%Y-%m-%d")
        run_tile(
            info["tile"], args.collection, start, end,
            args.max_images, args.scale, args.cloud_cover, args.output_dir,
        )

    elif args.tile:
        if not (args.start and args.end):
            parser.error("--tile requires --start/--end or --year")
        run_tile(
            args.tile, args.collection, args.start, args.end,
            args.max_images, args.scale, args.cloud_cover, args.output_dir,
        )

    elif args.aoi:
        if not (args.start and args.end):
            parser.error("--aoi requires --start/--end or --year")
        run_aoi(
            args.aoi, args.collection, args.start, args.end,
            args.max_images, args.scale, args.cloud_cover, args.output_dir,
        )


if __name__ == "__main__":
    main()
