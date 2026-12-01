"""Shared helpers: table I/O and Hugging Face-style image (de)serialization."""
from io import BytesIO
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import typer
from PIL import Image


def read_table(path) -> pd.DataFrame:
    """Read a .parquet or .csv file, chosen by extension."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pq.read_table(path).to_pandas()
    if suffix == ".csv":
        return pd.read_csv(path)
    raise typer.BadParameter(f"Unsupported table type '{suffix}' (expected .parquet or .csv): {path}")


def write_parquet(df: pd.DataFrame, path) -> None:
    """Write a DataFrame to Parquet with pyarrow, creating parent directories."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), path)


def image_to_hf(pil_img: Image.Image, path_str: str, quality: int = 90) -> dict:
    """Encode as JPEG and return the Hugging Face Image layout {"bytes", "path"}."""
    buf = BytesIO()
    pil_img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return {"bytes": buf.getvalue(), "path": path_str}


def hf_to_image(value) -> Image.Image:
    """Inverse of image_to_hf. Also accepts raw bytes, so exports from embedding-atlas decode."""
    if isinstance(value, dict):
        value = value.get("bytes")
    if value is None:
        raise ValueError("missing image bytes")
    return Image.open(BytesIO(bytes(value))).convert("RGB")


def require_columns(df: pd.DataFrame, names) -> None:
    """Exit with a clear message if any column is missing."""
    missing = [n for n in names if n not in df.columns]
    if missing:
        typer.echo(f"Error: missing column(s) {missing}. Available: {list(df.columns)}", err=True)
        raise typer.Exit(1)
