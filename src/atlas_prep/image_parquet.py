"""Convert images (a directory, or a CSV/Parquet table of paths/URLs) into a single Parquet file
for Apple's Embedding Atlas.

Requires the libvips shared library (`mamba install libvips pyvips`, `brew install vips`,
`apt install libvips-dev`, or the bundled wheel from `pip install "atlas_prep[binary]"`).
"""
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
import os
from pathlib import Path
from typing import NamedTuple, Optional
from urllib.parse import urlparse

import pyarrow as pa
import pyarrow.parquet as pq
import requests
import typer

from atlas_prep.io import read_table, require_columns

os.environ.setdefault("VIPS_CONCURRENCY", "1")  # must be set before importing pyvips

SUPPORTED_EXTENSIONS = {".jp2", ".j2k", ".tif", ".tiff", ".jpg", ".jpeg", ".png"}
TABLE_EXTENSIONS = {".csv", ".parquet"}

IMAGE_TYPE = pa.struct([("bytes", pa.binary()), ("path", pa.string())])  # Hugging Face Image layout
BASE_SCHEMA_FIELDS = [
    ("id", pa.int64()),
    ("image", IMAGE_TYPE),
    ("filepath", pa.string()),
    ("width", pa.int32()),
    ("height", pa.int32()),
]
BASE_COLUMNS = {name for name, _ in BASE_SCHEMA_FIELDS}


class SourceItem(NamedTuple):
    row_index: int  # index into the input table or directory listing
    source: Optional[str]  # resolved local path or URL, or None if missing
    filepath: str  # value recorded in the output `filepath` column


class ProcessedImage(NamedTuple):
    jpeg_bytes: bytes
    width: int
    height: int


def find_images(image_dir: Path, recursive: bool = True) -> list[Path]:
    """Find all supported image files in the directory, sorted by path."""
    candidates = image_dir.rglob("*") if recursive else image_dir.glob("*")
    files = [p for p in candidates if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS]
    files.sort()
    return files


def batched(iterable, n: int) -> Iterator[list]:
    """Yield lists of length n from iterable (keeps memory usage bounded)."""
    it = iter(iterable)
    while batch := list(islice(it, n)):
        yield batch


def is_url(source: str) -> bool:
    return source.lower().startswith(("http://", "https://"))


def display_name(source: str) -> str:
    """Original file name for a path or URL (goes in the image struct's `path`)."""
    if is_url(source):
        return Path(urlparse(source).path).name or "image"
    return Path(source).name


def load_pyvips():
    """Import pyvips lazily so `--help` works without libvips installed."""
    try:
        import pyvips
    except (ImportError, OSError) as exc:
        typer.echo(
            f"Error: could not load pyvips/libvips ({exc}).\n"
            "Install with conda (`mamba install -c conda-forge libvips pyvips`), "
            "a system package (`brew install vips` / `apt install libvips-dev`), "
            'or `pip install -e ".[binary]"` (no JP2 support).',
            err=True,
        )
        raise typer.Exit(1)
    return pyvips


def collect_sources(
    input_path: Path, image_column: str, recursive: bool
) -> tuple[list[SourceItem], Optional[pa.Table]]:
    """Gather image sources from a directory or a CSV/Parquet table."""
    if input_path.is_dir():
        items = [
            SourceItem(i, str(p), str(p.relative_to(input_path)))
            for i, p in enumerate(find_images(input_path, recursive))
        ]
        return items, None

    if input_path.is_file() and input_path.suffix.lower() in TABLE_EXTENSIONS:
        df = read_table(input_path)
        require_columns(df, [image_column])
        table_dir = input_path.resolve().parent

        items: list[SourceItem] = []
        for i, value in enumerate(df[image_column]):
            if isinstance(value, str) and value.strip():
                value = value.strip()
                if is_url(value):
                    source = value
                else:
                    path = Path(value)
                    source = str(path if path.is_absolute() else table_dir / path)
                items.append(SourceItem(i, source, value))
            else:
                items.append(SourceItem(i, None, ""))

        # Original columns come after ours; rename any that would collide.
        clash = {c: f"orig_{c}" for c in df.columns if c in BASE_COLUMNS}
        if clash:
            typer.echo(f"Note: renaming input columns that clash with output columns: {clash}", err=True)
            df = df.rename(columns=clash)
        return items, pa.Table.from_pandas(df, preserve_index=False)

    typer.echo(
        f"Error: input must be a directory or a .csv / .parquet file: {input_path}", err=True
    )
    raise typer.Exit(1)


def process_single_image(source: Optional[str], max_dim: int, jpg_q: int) -> Optional[ProcessedImage]:
    """Downscale an image (local path or URL) and encode it as an in-memory JPEG."""
    import pyvips

    try:
        if not source:
            raise ValueError("empty image path")

        # thumbnail() decodes and shrinks in one pass (shrink-on-load), saving RAM and CPU.
        # size="down" means images smaller than max_dim are never upscaled.
        if is_url(source):
            response = requests.get(source, timeout=30)
            response.raise_for_status()
            thumb = pyvips.Image.thumbnail_buffer(response.content, max_dim, height=max_dim, size="down")
        else:
            thumb = pyvips.Image.thumbnail(source, max_dim, height=max_dim, size="down")

        # Ensure image is compatible with standard 3-channel or 1-channel 8-bit JPEG
        if thumb.hasalpha():
            thumb = thumb.flatten(background=[255, 255, 255])
        if thumb.bands > 3:
            thumb = thumb.colourspace("srgb")

        jpeg_bytes = thumb.write_to_buffer(f".jpg[Q={jpg_q}]")
        return ProcessedImage(jpeg_bytes, thumb.width, thumb.height)

    except Exception as exc:
        typer.echo(f"[WARN] Skipping {source}: {exc}", err=True)
        return None


def run(
    input_path: Path = typer.Argument(
        ..., help="A directory of images (.jp2, .j2k, .tif, .tiff, .jpg, .jpeg, .png), or a .csv / .parquet file."
    ),
    output_parquet: Path = typer.Option(..., "--output", "-o", help="Destination .parquet file path."),
    image_column: str = typer.Option(
        "image_url", help="Column holding URLs or paths (table input only)."
    ),
    max_dimension: int = typer.Option(512, min=1, help="Max width or height after resizing (never upscales)."),
    recursive: bool = typer.Option(True, "--recursive/--no-recursive", help="Walk subdirectories (directory input only)."),
    thumbnail_dir: Optional[Path] = typer.Option(
        None, help="If set, also save each resized image as <id>_<stem>.jpg in this directory."
    ),
    jpg_q: int = typer.Option(80, min=1, max=100, help="JPEG quality factor 1-100."),
    chunk_size: int = typer.Option(250, min=1, help="Number of records per Parquet row group flush."),
    num_workers: int = typer.Option(4, min=1, help="Worker threads for concurrent image processing."),
) -> None:
    """Convert images into a Parquet file with a resized JPEG image column."""
    load_pyvips()  # fail fast before creating output files

    items, original = collect_sources(input_path, image_column, recursive)
    total_found = len(items)
    if total_found == 0:
        typer.echo(f"No supported images found in {input_path}", err=True)
        raise typer.Exit(1)

    schema_fields = list(BASE_SCHEMA_FIELDS)
    if original is not None:
        schema_fields += list(zip(original.schema.names, original.schema.types))
    schema = pa.schema(schema_fields)

    typer.echo(f"Found {total_found} images. Processing with {num_workers} workers...")
    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    if thumbnail_dir is not None:
        thumbnail_dir.mkdir(parents=True, exist_ok=True)

    written_count = 0
    skipped_count = 0

    def worker_fn(item: SourceItem) -> Optional[ProcessedImage]:
        return process_single_image(item.source, max_dimension, jpg_q)

    # Stream batches through the thread pool and flush each chunk to Parquet
    with pq.ParquetWriter(output_parquet, schema, compression="snappy") as writer:
        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            for chunk in batched(items, chunk_size):
                results = pool.map(worker_fn, chunk)

                kept_rows: list[int] = []
                ids: list[int] = []
                images: list[dict] = []
                filepaths: list[str] = []
                widths: list[int] = []
                heights: list[int] = []

                for item, res in zip(chunk, results):
                    if res is None:
                        skipped_count += 1
                        continue

                    # ids are assigned after failures are dropped, so they stay 0..N-1
                    new_id = written_count + len(ids)
                    name = display_name(item.source)
                    if thumbnail_dir is not None:
                        (thumbnail_dir / f"{new_id}_{Path(name).stem}.jpg").write_bytes(res.jpeg_bytes)

                    kept_rows.append(item.row_index)
                    ids.append(new_id)
                    images.append({"bytes": res.jpeg_bytes, "path": name})
                    filepaths.append(item.filepath)
                    widths.append(res.width)
                    heights.append(res.height)

                if ids:
                    columns = [
                        pa.array(ids, type=pa.int64()),
                        pa.array(images, type=IMAGE_TYPE),
                        pa.array(filepaths, type=pa.string()),
                        pa.array(widths, type=pa.int32()),
                        pa.array(heights, type=pa.int32()),
                    ]
                    if original is not None:
                        columns += original.take(kept_rows).columns
                    writer.write_table(pa.Table.from_arrays(columns, schema=schema))
                    written_count += len(ids)

                typer.echo(
                    f"Progress: {written_count + skipped_count}/{total_found} "
                    f"(written: {written_count}, skipped: {skipped_count})"
                )

    typer.echo(
        f"Done. rows in: {total_found}, rows out: {written_count}, "
        f"skipped: {skipped_count}, output: {output_parquet}"
    )
