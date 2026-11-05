"""Convert a directory of images into a single Parquet file for Apple's Embedding Atlas.

Requires the libvips shared library on your system (e.g. `brew install vips` or
`apt install libvips`) plus the `pyvips` Python package.
"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from typing import Iterator, Optional, Tuple

import pyarrow as pa
import pyarrow.parquet as pq
import typer

os.environ.setdefault("VIPS_CONCURRENCY", "1")  # must be set before importing pyvips

SUPPORTED_EXTENSIONS = {".jp2", ".j2k", ".tif", ".tiff", ".jpg", ".jpeg", ".png"}

SCHEMA = pa.schema([
    ("filename", pa.string()),
    ("image", pa.binary()),
])


def find_images(image_dir: Path) -> list[Path]:
    """Recursively find all supported image files in the directory, sorted by path."""
    files = [
        p for p in image_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    files.sort()
    return files


def batched(iterable, n: int) -> Iterator[list]:
    """Yield lists of length n from iterable (keeps memory usage bounded)."""
    it = iter(iterable)
    while batch := list(islice(it, n)):
        yield batch


def process_single_image(
    path: Path, base_dir: Path, max_dim: int, jpg_q: int
) -> Optional[Tuple[str, bytes]]:
    """
    Downscale an image and encode it as an in-memory JPEG buffer.
    Returns (relative_filename, jpeg_bytes) or None if processing fails.
    """
    import pyvips  # lazy: keeps `--help` working without libvips installed

    try:
        # thumbnail() decodes and shrinks in one pass (shrink-on-load), saving RAM and CPU
        thumb = pyvips.Image.thumbnail(str(path), max_dim, height=max_dim)

        # Ensure image is compatible with standard 3-channel or 1-channel 8-bit JPEG
        if thumb.hasalpha():
            thumb = thumb.flatten(background=[255, 255, 255])
        if thumb.bands > 3:
            thumb = thumb.colourspace("srgb")

        # Export directly to an in-memory JPEG byte buffer
        jpeg_bytes = thumb.write_to_buffer(f".jpg[Q={jpg_q}]")

        rel_name = str(path.relative_to(base_dir))
        return rel_name, jpeg_bytes

    except Exception as exc:
        print(f"[WARN] Skipping {path.name}: {exc}", file=sys.stderr)
        return None


def run(
    image_dir: Path = typer.Argument(
        ..., help="Input directory containing images (.jp2, .j2k, .tif, .tiff, .jpg, .jpeg, .png)."
    ),
    output_parquet: Path = typer.Option(..., "--output", "-o", help="Destination .parquet file path."),
    max_dimension: int = typer.Option(512, help="Max width or height for thumbnails."),
    chunk_size: int = typer.Option(250, help="Number of records per Parquet row group flush."),
    num_workers: int = typer.Option(4, help="Worker threads for concurrent image processing."),
    jpg_q: int = typer.Option(80, help="JPEG quality factor 1-100."),
) -> None:
    """Convert a directory of images into a Parquet file with a resized JPEG image column."""
    if not image_dir.is_dir():
        typer.echo(f"Error: Input directory does not exist: {image_dir}", err=True)
        raise typer.Exit(1)

    if not (1 <= jpg_q <= 100):
        typer.echo("Error: --jpg-q must be between 1 and 100.", err=True)
        raise typer.Exit(1)

    image_paths = find_images(image_dir)
    total_found = len(image_paths)
    if total_found == 0:
        typer.echo(f"No supported images found in {image_dir}", err=True)
        raise typer.Exit(1)

    typer.echo(f"Found {total_found} images. Processing with {num_workers} workers...")
    output_parquet.parent.mkdir(parents=True, exist_ok=True)

    written_count = 0
    skipped_count = 0

    def worker_fn(p: Path) -> Optional[Tuple[str, bytes]]:
        return process_single_image(p, image_dir, max_dimension, jpg_q)

    # Stream batches through the thread pool and flush each chunk to Parquet
    with pq.ParquetWriter(output_parquet, SCHEMA, compression="snappy") as writer:
        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            for chunk_paths in batched(image_paths, chunk_size):
                results = pool.map(worker_fn, chunk_paths)

                filenames: list[str] = []
                images: list[bytes] = []

                for res in results:
                    if res is None:
                        skipped_count += 1
                    else:
                        fname, img_bytes = res
                        filenames.append(fname)
                        images.append(img_bytes)

                if filenames:
                    batch_table = pa.Table.from_pydict(
                        {"filename": filenames, "image": images},
                        schema=SCHEMA,
                    )
                    writer.write_table(batch_table)
                    written_count += len(filenames)

                typer.echo(
                    f"Progress: {written_count + skipped_count}/{total_found} "
                    f"(written: {written_count}, skipped: {skipped_count})"
                )

    typer.echo(
        f"Done. rows in: {total_found}, rows out: {written_count}, "
        f"skipped: {skipped_count}, output: {output_parquet}"
    )
