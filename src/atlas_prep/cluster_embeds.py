"""Add a 2D UMAP projection, nearest neighbors, and HDBSCAN cluster labels."""
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import typer

EMBEDDING_COLUMN = "image_embedding"
ID_COLUMN = "id"
OUTPUT_COLUMNS = (
    "projection_x",
    "projection_y",
    "neighbors",
    "cluster",
    "cluster_probability",
)


def project(X: np.ndarray, seed: int) -> np.ndarray:
    """Compute a 2D UMAP projection using the UMAP 0.6 pipeline (recursive init + Adam, parallel-reproducible)."""
    import umap

    reducer = umap.UMAP(random_state=seed, compatibility_layout=False)
    coords = reducer.fit_transform(X)
    return np.asarray(coords, dtype=np.float64)


def cluster(Z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Run sklearn HDBSCAN with library defaults; return (labels, probabilities)."""
    from sklearn.cluster import HDBSCAN

    model = HDBSCAN(copy=True)
    model.fit(Z)
    labels = np.asarray(model.labels_, dtype=np.int64)
    probs = np.asarray(model.probabilities_, dtype=np.float64)
    return labels, probs


def find_neighbors(
    X: np.ndarray, ids: np.ndarray, n_neighbors: int
) -> tuple[np.ndarray, np.ndarray]:
    """Find the k nearest cosine neighbors per row, excluding each row's self-match."""
    from sklearn.neighbors import NearestNeighbors

    n = X.shape[0]
    k = min(n_neighbors, n - 1)
    nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine")
    nn.fit(X)
    raw_dists, raw_indices = nn.kneighbors(X)

    nbr_ids = np.empty((n, k), dtype=np.int64)
    nbr_dists = np.empty((n, k), dtype=np.float64)

    for i in range(n):
        row_idx = raw_indices[i]
        row_dist = raw_dists[i]
        mask = row_idx != i
        kept_idx = row_idx[mask][:k]
        kept_dist = row_dist[mask][:k]
        nbr_ids[i] = ids[kept_idx]
        # Clamp tiny negative cosine distances from float32 rounding to 0.0
        nbr_dists[i] = np.maximum(0.0, kept_dist.astype(np.float64, copy=False))

    return nbr_ids, nbr_dists


def neighbors_to_arrow(nbr_ids: np.ndarray, nbr_dists: np.ndarray) -> pa.StructArray:
    """Pack (N, k) neighbor ids/distances into struct{ids: list<int64>, distances: list<float64>}."""
    n, k = nbr_ids.shape
    offsets = np.arange(0, (n + 1) * k, k, dtype=np.int32)
    ids_values = pa.array(np.ascontiguousarray(nbr_ids, dtype=np.int64).reshape(-1), type=pa.int64())
    dists_values = pa.array(
        np.ascontiguousarray(nbr_dists, dtype=np.float64).reshape(-1), type=pa.float64()
    )
    ids_list = pa.ListArray.from_arrays(offsets, ids_values)
    dists_list = pa.ListArray.from_arrays(offsets, dists_values)
    return pa.StructArray.from_arrays([ids_list, dists_list], names=["ids", "distances"])


def extract_embeddings(table: pa.Table, column: str = EMBEDDING_COLUMN) -> np.ndarray:
    """Stack a Parquet list<float> embedding column into a contiguous (N, D) float32 array."""
    rows = table.column(column).to_pylist()
    if any(r is None for r in rows):
        typer.echo(f"Error: '{column}' contains null entries.", err=True)
        raise typer.Exit(1)

    dims = {len(r) for r in rows}
    if len(dims) != 1 or 0 in dims:
        typer.echo(
            f"Error: '{column}' must contain non-empty fixed-length vectors (found lengths: {sorted(dims)}).",
            err=True,
        )
        raise typer.Exit(1)

    X = np.asarray(rows, dtype=np.float32)
    if not np.all(np.isfinite(X)):
        typer.echo(f"Error: '{column}' contains NaN or infinite values.", err=True)
        raise typer.Exit(1)
    return np.ascontiguousarray(X, dtype=np.float32)


def run(
    input_path: Path = typer.Argument(..., help="Parquet file with an image_embedding column."),
    output_parquet: Path = typer.Option(..., "--output", "-o", help="Destination .parquet file path."),
    random_seed: int = typer.Option(42, "--random-seed", help="Random seed passed to UMAP."),
    n_neighbors_out: int = typer.Option(
        15, "--n-neighbors-out", min=1, help="Number of nearest neighbors to store per row."
    ),
) -> None:
    """Add 2D UMAP projection, nearest neighbors, and HDBSCAN cluster labels."""
    if input_path.suffix.lower() != ".parquet":
        raise typer.BadParameter(f"Expected a .parquet file: {input_path}")

    table = pq.read_table(input_path)
    if EMBEDDING_COLUMN not in table.schema.names:
        typer.echo(
            f"Error: missing column(s) ['{EMBEDDING_COLUMN}']. Available: {table.schema.names}",
            err=True,
        )
        raise typer.Exit(1)

    rows_in = table.num_rows
    if rows_in < 2:
        typer.echo(
            f"Error: need at least 2 rows to project and find neighbors (got {rows_in}): {input_path}",
            err=True,
        )
        raise typer.Exit(1)

    X = extract_embeddings(table, EMBEDDING_COLUMN)

    if ID_COLUMN in table.schema.names:
        ids = np.asarray(table.column(ID_COLUMN).to_pylist(), dtype=np.int64)
    else:
        typer.echo(
            f"Note: '{ID_COLUMN}' column not found; using 0-based row positions for neighbor ids.",
            err=True,
        )
        ids = np.arange(rows_in, dtype=np.int64)

    effective_k = min(n_neighbors_out, rows_in - 1)
    if effective_k < n_neighbors_out:
        typer.echo(
            f"Note: clamping --n-neighbors-out from {n_neighbors_out} to {effective_k} for {rows_in} rows.",
            err=True,
        )

    typer.echo(f"Running UMAP (seed={random_seed}) on {rows_in} x {X.shape[1]} embeddings...")
    coords = project(X, seed=random_seed)

    typer.echo(f"Computing {effective_k} cosine nearest neighbors...")
    nbr_ids, nbr_dists = find_neighbors(X, ids, n_neighbors=effective_k)

    # Option A (v0.1 default): cluster on the 2D UMAP coordinates so clusters match
    # the visual layout. Switch this single line to `X` (Option B) or a higher-dim
    # UMAP projection to cluster in another space.
    cluster_input = coords
    typer.echo("Running HDBSCAN clustering...")
    labels, probs = cluster(cluster_input)

    out_table = table
    existing = [c for c in OUTPUT_COLUMNS if c in out_table.schema.names]
    if existing:
        typer.echo(f"Note: replacing existing column(s) {existing}.", err=True)
        out_table = out_table.drop_columns(existing)

    out_table = out_table.append_column(
        "projection_x", pa.array(coords[:, 0], type=pa.float64())
    )
    out_table = out_table.append_column(
        "projection_y", pa.array(coords[:, 1], type=pa.float64())
    )
    out_table = out_table.append_column("neighbors", neighbors_to_arrow(nbr_ids, nbr_dists))
    out_table = out_table.append_column("cluster", pa.array(labels, type=pa.int64()))
    out_table = out_table.append_column(
        "cluster_probability", pa.array(probs, type=pa.float64())
    )

    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(out_table, output_parquet)

    n_clusters = int(len(set(labels.tolist()) - {-1}))
    n_noise = int((labels == -1).sum())
    typer.echo(f"Clusters: {n_clusters}, noise points: {n_noise} / {rows_in}")
    typer.echo(
        f"Done. rows in: {rows_in}, rows out: {out_table.num_rows}, "
        f"skipped: 0, output: {output_parquet}"
    )
