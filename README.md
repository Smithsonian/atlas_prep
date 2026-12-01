# atlas_prep

A small Python CLI that turns a pile of images (a local directory or a CSV/Parquet table of paths and URLs) into DINOv3 image embeddings, 2D UMAP projections, HDBSCAN clusters, and static thumbnail maps.

Every intermediate step outputs a self-contained Parquet file that Apple's [`embedding-atlas`](https://apple.github.io/embedding-atlas/tool.html) CLI can open directly—so you can jump into the interactive web viewer at any point in the pipeline, or export a brushed selection back out to render a zoomed-in static map. See [spec.md](spec.md) for the full v0.1 design.

---

## Pipeline overview

![atlas_prep pipeline diagram](docs/atlas_prep_excalidraw.png)

The pipeline is composed of four independent subcommands (names use **underscores**, not hyphens):

1. **`image_parquet`** — Collects images from a directory or table, downscales and JPEG-encodes them into a Parquet file (`images.parquet`).
2. **`image_embed_onnx`** — Runs a local DINOv3 ONNX model on CPU to compute L2-normalized image embeddings (`embedded.parquet`).
3. **`cluster_embeds`** — Computes a reproducible 2D UMAP projection, cosine nearest neighbors, and HDBSCAN cluster labels (`clustered.parquet`). *(The "Options" branch in the diagram represents future parameter sweeps; v0.1 runs a single reproducible pass.)*
4. **`image_cluster_map`** — Renders a static PNG or JPG with each image thumbnail drawn at its 2D coordinates, optionally bordered by cluster color. Accepts either `clustered.parquet` or a Parquet selection exported from the Embedding Atlas viewer.

Each Parquet output is a superset of the previous one: incoming columns (including any metadata columns from an input CSV/Parquet) pass through untouched, and each step appends only its new columns.

---

## Sample visualizations

Running the full pipeline on the bundled 100-page NARA Revolutionary War pension files sample set ([`sample_data/example_pension_files/`](sample_data/README.md) — 50 first pages and 50 interior pages in mixed JPG, PNG, TIFF, and JP2 formats) produces **4 HDBSCAN clusters and 1 noise point**:

- **Cluster 0 (blue, 56 pages, right):** vertical interior document pages (all 50 non-first pages plus 6 portrait first pages).
- **Clusters 1–3 (orange, green, red, 43 pages, left) & noise (gray, 1 page):** landscape pension jacket/cover cards (100% first pages), further separated by visual traits such as paperclips, card tone, and layout.

```bash
atlas_prep image_cluster_map out/clustered.parquet -o docs/sample_cluster_map.png \
  --canvas-size 1800 --thumb-size 84 --background "#f8f9fa"
```

![Sample full cluster map of 100 NARA pension pages](docs/sample_cluster_map.png)

### Zoomed-in selections (`image_cluster_map`)

When given a subset Parquet (for example, a region brushed and exported as Parquet from the Embedding Atlas viewer), `image_cluster_map` automatically rescales those points to fill the canvas:

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/sample_cluster_map_zoomed.png" alt="Zoomed view of jacket card clusters" />
      <p><strong>Jacket/cover cards subset (44 pages, with cluster borders)</strong><br />
      DINOv3 + HDBSCAN separates clean lined cards (orange), darker-tinted cards (green), cards with metal paperclips at the top (blue), and 1 heavily shaded outlier (gray).</p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/sample_cluster_map_pages.png" alt="Zoomed view of document pages without borders" />
      <p><strong>Document pages subset (56 pages, <code>--no-border</code>)</strong><br />
      Even within a single cluster, UMAP arranges pages smoothly from sparse cover slips (top left) through printed forms (middle left) to dense handwritten correspondence and sealed affidavits (bottom right).</p>
    </td>
  </tr>
</table>

---

## Quick start

After [installing `atlas_prep`](#install) and [downloading the DINOv3 ONNX weights](#dinov3-onnx-model-image_embed_onnx), run the full pipeline on the committed sample dataset:

```bash
# 1. Pack mixed-format images into a Parquet file (max 512 px on longest side)
atlas_prep image_parquet sample_data/example_pension_files -o out/images.parquet

# 2. Compute 768-dim DINOv3 embeddings on CPU
atlas_prep image_embed_onnx out/images.parquet -o out/embedded.parquet

# 3. Project to 2D with UMAP, compute nearest neighbors, and cluster with HDBSCAN
atlas_prep cluster_embeds out/embedded.parquet -o out/clustered.parquet --random-seed 42

# 4. Render a static thumbnail cluster map
atlas_prep image_cluster_map out/clustered.parquet -o out/map.png
```

To inspect the same file interactively in Embedding Atlas (installed separately):

```bash
embedding-atlas out/clustered.parquet \
  --image image \
  --x projection_x \
  --y projection_y \
  --neighbors neighbors
```

---

## Install

Requires Python ≥ 3.10. `image_parquet` uses [pyvips](https://github.com/libvips/pyvips), which needs the **libvips** shared library (`atlas_prep --help` works without it).

### Option 1: conda / mamba (recommended)

```bash
mamba create -n atlas_prep -c conda-forge python=3.12 libvips pyvips
mamba activate atlas_prep
pip install -e .
```

### Option 2: pip / uv

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e ".[binary]"
```

> [!NOTE]
> The `[binary]` extra pulls in `pyvips[binary]`, which bundles libvips in the wheel, but that build **cannot read JPEG 2000 (`.jp2` / `.j2k`) files**—those will be skipped with a warning. Use the conda/mamba route (or a system libvips built with OpenJPEG, such as `brew install vips` or `apt install libvips-dev`, followed by `pip install -e .`) if your dataset includes JP2 scans.

### Optional extras & Embedding Atlas

- **Large datasets (≥ 4,096 images):** install the `[rinnd]` extra (`pip install -e ".[rinnd]"` or `uv pip install -e ".[binary,rinnd]"`) to automatically enable UMAP 0.6's faster RINND nearest-neighbor backend.
- **Interactive viewer:** `embedding-atlas` is intentionally decoupled and not a package dependency. Install it separately (`pip install embedding-atlas` or `uvx embedding-atlas`).

---

## DINOv3 ONNX model (`image_embed_onnx`)

`image_embed_onnx` defaults to the 4-bit weight-quantized (**Q4**) **DINOv3 ViT-B/16** export (768-dim) from [`onnx-community/dinov3-vitb16-pretrain-lvd1689m-ONNX`](https://huggingface.co/onnx-community/dinov3-vitb16-pretrain-lvd1689m-ONNX) (~56 MB, subject to Meta's [`dinov3-license`](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m/blob/main/LICENSE.md)). Unlike the repo's INT8 `model_quantized.onnx` (which applies per-tensor dynamic activation quantization across the batch and introduces batch-dependent embedding drift on DINOv3's activation outliers), `model_q4.onnx` keeps activations in FP32 and produces batch-invariant embeddings.

Because the export stores weights in a companion `.onnx_data` file referenced by filename, download **both** files into `models/dinov3_vitb16/` (gitignored):

```bash
mkdir -p models/dinov3_vitb16
curl -fL https://huggingface.co/onnx-community/dinov3-vitb16-pretrain-lvd1689m-ONNX/resolve/main/onnx/model_q4.onnx \
  -o models/dinov3_vitb16/model_q4.onnx
curl -fL https://huggingface.co/onnx-community/dinov3-vitb16-pretrain-lvd1689m-ONNX/resolve/main/onnx/model_q4.onnx_data \
  -o models/dinov3_vitb16/model_q4.onnx_data
```

Other DINOv3 ONNX variants (such as FP32 `model.onnx` or ViT-S/16) can be passed via `--model`.

---

## Commands

Run `atlas_prep --help` or `atlas_prep <subcommand> --help` for built-in CLI help. Every subcommand prints a one-line summary at completion (`rows in`, `rows out`, `skipped`, `output`).

### 1. `image_parquet`

Converts a directory of images or a `.csv` / `.parquet` table of local paths or HTTP(S) URLs into a single Parquet file with resized JPEG images stored in the Hugging Face `Image` struct format (`{"bytes": ..., "path": ...}`).

- Uses `pyvips` shrink-on-load (`thumbnail` / `thumbnail_buffer`) so large archival TIFF and JP2 scans decode with low memory.
- Supports `.jpg`, `.jpeg`, `.png`, `.tif`, `.tiff` (first page), `.jp2`, and `.j2k`. Alpha channels are flattened onto white; images smaller than `--max-dimension` are never upscaled.
- Streams images through a thread pool and flushes chunks to Parquet row groups to keep memory bounded. Unreadable or unreachable images are skipped with a warning rather than aborting.
- Preserves all columns from an input CSV/Parquet (clashing names are prefixed with `orig_`), making them filterable fields in Embedding Atlas.

```bash
# From a directory of images
atlas_prep image_parquet ./photos -o out/images.parquet

# From a CSV or Parquet table containing URLs or local paths
atlas_prep image_parquet sample_data/catalog.csv --image-column pageImageURL -o out/catalog.parquet

# Also write resized JPEGs to a folder for quick browsing
atlas_prep image_parquet ./photos -o out/images.parquet --thumbnail-dir out/thumbs
```

| Option | Default | Description |
|---|---|---|
| `INPUT` *(argument)* | *required* | Directory of images, or a `.csv` / `.parquet` file. |
| `-o, --output` | *required* | Destination `.parquet` file path. |
| `--image-column` | `image_url` | Column holding URLs or file paths (table input only; relative paths resolve against the table's directory). |
| `--max-dimension` | `512` | Maximum width or height in pixels after resizing (aspect ratio preserved, never upscales). |
| `--recursive / --no-recursive` | `--recursive` | Recurse into subdirectories (directory input only). |
| `--thumbnail-dir` | *none* | If set, also writes each resized JPEG to `<thumbnail-dir>/<id>_<stem>.jpg`. |
| `--jpg-q` | `80` | JPEG quality factor (1–100). |
| `--chunk-size` | `250` | Rows per Parquet row-group flush and progress line. |
| `--num-workers` | `4` | Worker threads for concurrent image decoding/resizing. |

**Columns added:** `id` (`int64`, `0..N-1` after dropping failures), `image` (`struct{bytes, path}`), `filepath`, `width`, `height`.

---

### 2. `image_embed_onnx`

Computes an L2-normalized DINOv3 embedding vector for every image using ONNX Runtime (`CPUExecutionProvider`) and appends it as `image_embedding`.

- Preprocessing matches `DINOv3ViTImageProcessorFast`: direct bilinear resize to 224×224 (no center crop, preserving full page edges and margins), rescale to `[0, 1]`, ImageNet mean/std normalization, and CHW float32 batching.
- Extracts `pooler_output` (or falls back to the CLS token `last_hidden_state[:, 0, :]`) and L2-normalizes each vector to unit length so cosine and Euclidean neighbor rankings align downstream.
- Replaces an existing `image_embedding` column if re-run on an already-embedded Parquet.

```bash
# Using the default Q4 DINOv3 ViT-B/16 model
atlas_prep image_embed_onnx out/images.parquet -o out/embedded.parquet

# Using a different DINOv3 ONNX export and batch size
atlas_prep image_embed_onnx out/images.parquet -o out/embedded.parquet \
  --model models/dinov3_vits16/model.onnx --batch-size 64
```

| Option | Default | Description |
|---|---|---|
| `INPUT` *(argument)* | *required* | Parquet file containing an image column. |
| `-o, --output` | *required* | Destination `.parquet` file path. |
| `--model` | `models/dinov3_vitb16/model_q4.onnx` | Path to the DINOv3 `.onnx` model file. |
| `--image-column` | `image` | Column to read images from (accepts HF struct or raw bytes). |
| `--batch-size` | `32` | Number of images per ONNX inference call. |

**Columns added:** `image_embedding` (`list<float32>`, unit-norm; 768-dim for ViT-B/16).

---

### 3. `cluster_embeds`

Computes a 2D UMAP projection, exact cosine nearest neighbors, and HDBSCAN cluster labels from `image_embedding`.

- **2D projection:** runs `umap.UMAP(random_state=seed, compatibility_layout=False)` (UMAP 0.6's recursive initialization + Adam optimizer), which stays multi-threaded and bit-for-bit reproducible for a given `--random-seed`, and automatically uses the optional `[rinnd]` backend on ≥ 4,096 rows.
- **Nearest neighbors:** runs `sklearn.neighbors.NearestNeighbors(metric="cosine")` on the high-dimensional embeddings, excludes each row's self-match (handling exact duplicates safely), and packs `{"ids": [...], "distances": [...]}` in Embedding Atlas's expected format.
- **Clustering:** runs `sklearn.cluster.HDBSCAN` with library defaults on the 2D UMAP coordinates so cluster assignments align with the visual layout. Noise points receive `cluster = -1`.

```bash
atlas_prep cluster_embeds out/embedded.parquet -o out/clustered.parquet --random-seed 42
```

| Option | Default | Description |
|---|---|---|
| `INPUT` *(argument)* | *required* | Parquet file containing an `image_embedding` column. |
| `-o, --output` | *required* | Destination `.parquet` file path. |
| `--random-seed` | `42` | Random seed passed to UMAP for reproducibility. |
| `--n-neighbors-out` | `15` | Number of cosine nearest neighbors stored per row in `neighbors`. |

**Columns added:** `projection_x` (`float64`), `projection_y` (`float64`), `neighbors` (`struct{ids: list<int64>, distances: list<float64>}`), `cluster` (`int64`), `cluster_probability` (`float64`, 0–1).

---

### 4. `image_cluster_map`

Renders a static square `.png` or `.jpg` visualization where every point is pasted as its image thumbnail at `(projection_x, projection_y)`.

- Scales coordinates isotropically (preserving aspect ratio, centering the shorter axis) with a `thumb_size` margin on all sides and flips the y-axis so the orientation matches Embedding Atlas.
- When `--cluster-column` is present and `--border` is enabled, draws a 3 px colored border around each thumbnail using a 20-color qualitative palette (light gray `#CCCCCC` for `-1` noise or missing labels). If the cluster column is missing, thumbnails are drawn without borders and a note is printed.
- Draws back-to-front when clusters are present: noise points first, then clustered points sorted by `cluster_probability` ascending so the highest-confidence members sit on top when thumbnails overlap.
- Works seamlessly on both `cluster_embeds` outputs and Parquet selections exported from Embedding Atlas (accepts both HF image structs and raw image bytes, as well as string or integer cluster labels).

```bash
# Default 4000x4000 map from cluster_embeds output
atlas_prep image_cluster_map out/clustered.parquet -o out/map.png

# Compact map with larger thumbnails and subtle light-gray canvas
atlas_prep image_cluster_map out/clustered.parquet -o out/map_small.png \
  --canvas-size 1800 --thumb-size 84 --background "#f8f9fa"

# Render a brushed selection exported from Embedding Atlas (no borders)
atlas_prep image_cluster_map out/atlas_export.parquet -o out/selection.png --no-border
```

| Option | Default | Description |
|---|---|---|
| `INPUT` *(argument)* | *required* | Parquet file with an image column and x/y coordinate columns. |
| `-o, --output` | *required* | Output image path (`.png` or `.jpg`). |
| `--canvas-size` | `4000` | Width and height of the square output canvas in pixels. |
| `--thumb-size` | `64` | Longest side of each thumbnail in pixels. |
| `--image-column` | `image` | Column holding images. |
| `--x`, `--y` | `projection_x`, `projection_y` | Coordinate columns (match Embedding Atlas defaults). |
| `--cluster-column` | `cluster` | Column used to color borders (optional). |
| `--border / --no-border` | `--border` | Toggle 3 px cluster-colored borders around thumbnails. |
| `--background` | `white` | Canvas background color (any Pillow-recognized color name or hex string). |

---

## Working with Embedding Atlas

You can hand off any intermediate Parquet file to [`embedding-atlas`](https://apple.github.io/embedding-atlas/tool.html):

| Stage / File | Command | What Embedding Atlas does |
|---|---|---|
| After `image_parquet` | `embedding-atlas out/images.parquet --image image` | Computes its own image embeddings and 2D projection. |
| After `image_embed_onnx` | `embedding-atlas out/embedded.parquet --image image --vector image_embedding` | Uses your DINOv3 vectors and computes its own UMAP layout. |
| After `cluster_embeds` | `embedding-atlas out/clustered.parquet --image image --x projection_x --y projection_y --neighbors neighbors` | Displays your precomputed layout and cosine neighbors directly (color by `cluster` in the UI). |

**Round-tripping a selection back to a static map:** in the Embedding Atlas viewer, brush/select a region (or select all) and export the selection as **Parquet** (not CSV or JSON, so image bytes stay intact), then pass that file directly to `atlas_prep image_cluster_map`.

---

## Shared Parquet schema

| Column | Type | Added by | Notes |
|---|---|---|---|
| `id` | `int64` | `image_parquet` | `0..N-1` row identifier; `neighbors.ids` references this. |
| `image` | `struct{bytes: binary, path: string}` | `image_parquet` | Resized JPEG in Hugging Face `Image` format. |
| `filepath` | `string` | `image_parquet` | Path relative to input directory, or original path/URL from input table. |
| `width`, `height` | `int32` | `image_parquet` | Dimensions of the resized image. |
| `image_embedding` | `list<float32>` | `image_embed_onnx` | L2-normalized DINOv3 embedding vector. |
| `projection_x`, `projection_y` | `float64` | `cluster_embeds` | 2D UMAP coordinates (Embedding Atlas default column names). |
| `neighbors` | `struct{ids: list<int64>, distances: list<float64>}` | `cluster_embeds` | Cosine nearest neighbors in Embedding Atlas format. |
| `cluster` | `int64` | `cluster_embeds` | HDBSCAN cluster label (`-1` = noise). |
| `cluster_probability` | `float64` | `cluster_embeds` | HDBSCAN membership probability (`0.0`–`1.0`). |

---

## Sample data

A 100-image test set from the NARA Revolutionary War pension files (50 first pages + 50 interior pages in mixed JPG, PNG, TIFF, and JP2 formats) is committed under [`sample_data/`](sample_data/README.md) alongside `catalog.csv` and `example_manifest.csv`.

To rebuild it (or pull a larger sample, e.g. the default 500 + 500 pages):

```bash
pip install polars huggingface_hub requests pillow
python scripts/make_sample_data.py --samples 50 --example
```

See [sample_data/README.md](sample_data/README.md) for data source details and rebuild options.

---

## Known limitations (v0.1)

- Image decoding and color conversion are performed by libvips; 16-bit TIFF and CMYK inputs have not been verified for color accuracy.
- `image_embed_onnx` currently runs on CPU (`CPUExecutionProvider`); GPU/CoreML execution providers and additional model families are planned for a later version.
- `cluster_embeds` runs a single UMAP + HDBSCAN configuration (no parameter sweep mode yet).
