"""Build the shared sample data set in sample_data/ (see "Sample data" in spec.md).

Samples page images from the NARA Revolutionary War pension files dataset on
Hugging Face, writes sample_data/catalog.csv, and downloads resized copies of
each page into sample_data/example_pension_files/.

Usage (from anywhere; paths are resolved relative to the repo root):
    python scripts/make_sample_data.py
    python scripts/make_sample_data.py --samples 50
    python scripts/make_sample_data.py --samples 50 --example
"""
# pip install polars huggingface_hub requests pillow
import argparse
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import polars as pl
import requests
from PIL import Image

# Line-buffer stdout so progress shows up in log files immediately
sys.stdout.reconfigure(line_buffering=True)

parser = argparse.ArgumentParser(description="Build sample_data/ from sampled NARA pension pages.")
parser.add_argument("--workers", type=int, default=8, help="Number of parallel download threads (default: 8)")
parser.add_argument("--samples", type=int, default=500,
                    help="Number of pages to sample from EACH set (first pages and other pages) (default: 500)")
parser.add_argument("--example", action="store_true",
                    help="Resize each image so its longest side is a random value between 500 and 1000 px, "
                         "and save it in a randomly chosen format (JPG, PNG, TIF, or JP2)")
args = parser.parse_args()

if args.samples < 1:
    parser.error("--samples must be at least 1")

# Paths are anchored to the repo root (this file lives in scripts/), so the
# script writes to the same place no matter which directory it is run from.
REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DIR = REPO_ROOT / "sample_data"
IMAGES_DIR = SAMPLE_DIR / "example_pension_files"
CATALOG_CSV = SAMPLE_DIR / "catalog.csv"
MANIFEST_CSV = SAMPLE_DIR / "example_manifest.csv"

DATA = "hf://datasets/RevolutionCrossroads/nara_revolutionary_war_pension_files/**/*.parquet"
COLS = ["NAID", "pageObjectId", "pageNumber", "pageImageURL", "pageLink"]
SEED = 42

DEFAULT_SIZE = 512
EXAMPLE_SIZE_RANGE = (500, 1000)

# extension -> (Pillow format name, save kwargs)
FORMATS = {
    "jpg": ("JPEG", {"quality": 90}),
    "png": ("PNG", {"optimize": True}),
    "tif": ("TIFF", {"compression": "tiff_lzw"}),
    "jp2": ("JPEG2000", {"quality_mode": "rates", "quality_layers": [10], "irreversible": True}),
}

print(f"Reading dataset columns: {COLS}", flush=True)
# Only the 4 needed columns are read (avoids pulling the big text columns)
df = pl.scan_parquet(DATA).select(COLS).collect()
print(f"Loaded {df.height} rows", flush=True)


def sample_set(frame, n, label):
    if n > frame.height:
        print(f"Warning: only {frame.height} {label} pages available; using all of them", flush=True)
        n = frame.height
    return frame.sample(n, seed=SEED)


first = sample_set(df.filter(pl.col("pageNumber") == 1), args.samples, "first")
other = sample_set(df.filter(pl.col("pageNumber") != 1), args.samples, "non-first")
sample = pl.concat([first, other]).with_columns(
    pl.when(pl.col("pageNumber") == 1)
    .then(pl.lit("yes"))
    .otherwise(pl.lit("no"))
    .alias("first_page")
).drop("pageNumber")

SAMPLE_DIR.mkdir(exist_ok=True)
IMAGES_DIR.mkdir(exist_ok=True)

sample.write_csv(CATALOG_CSV)
print(f"Wrote {CATALOG_CSV.relative_to(REPO_ROOT)} "
      f"({sample.height} rows: {first.height} first, {other.height} other)", flush=True)


def fetch(row):
    obj_id, url = row
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    img = Image.open(BytesIO(r.content)).convert("RGB")

    if args.example:
        # Per-image RNG seeded from the object id: reproducible and thread-safe
        rng = random.Random(f"{SEED}-{obj_id}")
        size = rng.randint(*EXAMPLE_SIZE_RANGE)
        ext = rng.choice(list(FORMATS))
    else:
        size = DEFAULT_SIZE
        ext = "jpg"

    img.thumbnail((size, size), Image.LANCZOS)  # longest side -> size, aspect preserved
    fmt, save_kwargs = FORMATS[ext]
    filename = f"{obj_id}.{ext}"
    img.save(IMAGES_DIR / filename, fmt, **save_kwargs)
    return obj_id, filename, ext, size, img.width, img.height


mode = "example mode (random 500-1000 px, random format)" if args.example else f"{DEFAULT_SIZE} px JPG"
print(f"Downloading images into {IMAGES_DIR.relative_to(REPO_ROOT)}/ "
      f"with {args.workers} workers, {mode}", flush=True)

rows = sample.select("pageObjectId", "pageImageURL").iter_rows()
results = []
with ThreadPoolExecutor(max_workers=args.workers) as pool:
    for i, result in enumerate(pool.map(fetch, rows), 1):
        results.append(result)
        if i % 50 == 0:
            print(f"{i}/{sample.height} images done", flush=True)

if args.example:
    manifest = pl.DataFrame(
        results,
        schema=["pageObjectId", "filename", "format", "targetSize", "width", "height"],
        orient="row",
    )
    manifest.write_csv(MANIFEST_CSV)
    print(f"Wrote {MANIFEST_CSV.relative_to(REPO_ROOT)}", flush=True)
    print(manifest.group_by("format").len().sort("format"), flush=True)

print("Done.", flush=True)
