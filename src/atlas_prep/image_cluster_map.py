"""Render a static PNG/JPG where each map point is drawn as its image thumbnail."""
from pathlib import Path

import numpy as np
import pandas as pd
import typer
from PIL import Image, ImageOps
from tqdm import tqdm

from atlas_prep.io import hf_to_image, read_table, require_columns

BORDER_WIDTH = 3
NOISE_COLOR = "#CCCCCC"

# Qualitative palette (Tableau 20, excluding light gray reserved for noise)
CLUSTER_PALETTE = [
    "#1F77B4", "#FF7F0E", "#2CA02C", "#D62728", "#9467BD",
    "#8C564B", "#E377C2", "#BCBD22", "#17BECF", "#AEC7E8",
    "#FFBB78", "#98DF8A", "#FF9896", "#C5B0D5", "#C49C94",
    "#F7B6D2", "#DBDB8D", "#9EDAE5", "#393B79", "#637939",
]


def is_noise(value) -> bool:
    """Return True for HDBSCAN noise (-1 / '-1') or missing cluster labels."""
    if pd.isna(value):
        return True
    if isinstance(value, str):
        return value.strip() == "-1"
    return value == -1


def build_cluster_colors(values) -> dict:
    """Map each distinct non-noise cluster label deterministically to a palette color."""
    distinct = {v for v in values if not is_noise(v)}
    try:
        ordered = sorted(distinct)
    except TypeError:
        ordered = sorted(distinct, key=lambda v: str(v))
    return {
        label: CLUSTER_PALETTE[i % len(CLUSTER_PALETTE)]
        for i, label in enumerate(ordered)
    }


def scale_coordinates(
    xs: np.ndarray, ys: np.ndarray, canvas_size: int, margin: int
) -> tuple[np.ndarray, np.ndarray]:
    """Scale x/y isotropically into [margin, canvas_size - margin] and flip y for screen coords."""
    usable = canvas_size - 2 * margin
    x_min, x_max = float(xs.min()), float(xs.max())
    y_min, y_max = float(ys.min()), float(ys.max())
    x_span = x_max - x_min
    y_span = y_max - y_min
    span = max(x_span, y_span)

    if span == 0.0:
        center = np.full(len(xs), canvas_size / 2.0, dtype=np.float64)
        return center, center.copy()

    scale = usable / span
    x_offset = margin + (usable - x_span * scale) / 2.0
    y_offset = margin + (usable - y_span * scale) / 2.0

    px = x_offset + (xs - x_min) * scale
    py = canvas_size - (y_offset + (ys - y_min) * scale)
    return px, py


def compute_draw_order(df: pd.DataFrame, cluster_column: str | None) -> list[int]:
    """Return positional row indices in draw order (back to front).

    When clusters are present: noise first, then remaining points sorted by
    cluster_probability ascending (most confident drawn on top). Otherwise row order.
    """
    n = len(df)
    if cluster_column is None:
        return list(range(n))

    clusters = df[cluster_column].tolist()
    has_prob = "cluster_probability" in df.columns
    probs = df["cluster_probability"].tolist() if has_prob else None

    def sort_key(idx: int) -> tuple[int, float]:
        noise_rank = 0 if is_noise(clusters[idx]) else 1
        if probs is None:
            return (noise_rank, 0.0)
        p = probs[idx]
        prob_val = -1.0 if pd.isna(p) else float(p)
        return (noise_rank, prob_val)

    return sorted(range(n), key=sort_key)


def run(
    input_path: Path = typer.Argument(..., help="Parquet with an image column and x/y columns."),
    output_path: Path = typer.Option(..., "--output", "-o", help="Output image path (.png or .jpg)."),
    canvas_size: int = typer.Option(4000, min=1, help="Width and height of the square output image in pixels."),
    thumb_size: int = typer.Option(64, min=1, help="Longest side of each thumbnail in pixels."),
    image_column: str = typer.Option("image", help="Column holding images."),
    x_column: str = typer.Option("projection_x", "--x", help="X coordinate column."),
    y_column: str = typer.Option("projection_y", "--y", help="Y coordinate column."),
    cluster_column: str = typer.Option(
        "cluster", help="Column to color borders by (optional; skipped with a note if missing)."
    ),
    border: bool = typer.Option(
        True, "--border/--no-border", help="Draw a thin colored border around each thumbnail by cluster."
    ),
    background: str = typer.Option("white", help="Canvas background color."),
) -> None:
    """Render a static PNG/JPG where each map point is drawn as its image thumbnail."""
    if canvas_size <= 2 * thumb_size:
        raise typer.BadParameter(
            f"--canvas-size ({canvas_size}) must be greater than 2 * --thumb-size ({2 * thumb_size})."
        )

    df = read_table(input_path)
    require_columns(df, [image_column, x_column, y_column])
    rows_in = len(df)

    if rows_in == 0:
        typer.echo(f"Error: input table has 0 rows: {input_path}", err=True)
        raise typer.Exit(1)

    has_clusters = cluster_column in df.columns
    if not has_clusters:
        if border:
            typer.echo(
                f"Note: cluster column '{cluster_column}' not found; drawing thumbnails without borders.",
                err=True,
            )
        active_cluster_col = None
    else:
        active_cluster_col = cluster_column

    # Drop rows with missing or non-finite coordinates before scaling
    xs_raw = pd.to_numeric(df[x_column], errors="coerce").to_numpy(dtype=np.float64)
    ys_raw = pd.to_numeric(df[y_column], errors="coerce").to_numpy(dtype=np.float64)
    valid_coords = np.isfinite(xs_raw) & np.isfinite(ys_raw)
    bad_coord_count = int((~valid_coords).sum())
    if bad_coord_count:
        typer.echo(f"[WARN] Skipping {bad_coord_count} row(s) with missing or non-finite coordinates.", err=True)

    df_valid = df.loc[valid_coords].reset_index(drop=True)
    if len(df_valid) == 0:
        typer.echo("Error: no rows with valid coordinates to render.", err=True)
        raise typer.Exit(1)

    px, py = scale_coordinates(
        xs_raw[valid_coords], ys_raw[valid_coords], canvas_size=canvas_size, margin=thumb_size
    )

    order = compute_draw_order(df_valid, active_cluster_col)
    color_map = build_cluster_colors(df_valid[active_cluster_col]) if (active_cluster_col and border) else {}
    draw_borders = bool(active_cluster_col and border)

    canvas = Image.new("RGB", (canvas_size, canvas_size), color=background)
    images_col = df_valid[image_column].tolist()
    clusters_col = df_valid[active_cluster_col].tolist() if active_cluster_col else None

    drawn = 0
    bad_image_count = 0

    for idx in tqdm(order, desc="Rendering thumbnails", unit="img"):
        try:
            thumb = hf_to_image(images_col[idx])
        except Exception as exc:
            typer.echo(f"[WARN] Skipping row {idx}: could not decode image ({exc})", err=True)
            bad_image_count += 1
            continue

        thumb.thumbnail((thumb_size, thumb_size), Image.Resampling.LANCZOS)

        if draw_borders:
            label = clusters_col[idx]
            color = NOISE_COLOR if is_noise(label) else color_map[label]
            thumb = ImageOps.expand(thumb, border=BORDER_WIDTH, fill=color)

        x0 = round(float(px[idx])) - thumb.width // 2
        y0 = round(float(py[idx])) - thumb.height // 2
        canvas.paste(thumb, (x0, y0))
        drawn += 1

    if drawn == 0:
        typer.echo("Error: no images could be decoded.", err=True)
        raise typer.Exit(1)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)

    skipped = bad_coord_count + bad_image_count
    typer.echo(
        f"Done. rows in: {rows_in}, rows out: {drawn}, skipped: {skipped}, output: {output_path}"
    )
