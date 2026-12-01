# atlas_prep — v0.1 Spec

A small Python CLI that turns a pile of images into an image-embedding cluster visualization. Every intermediate output is a Parquet file that can be opened directly by Apple's [`embedding-atlas`](https://apple.github.io/embedding-atlas/tool.html) CLI, so any step can be done by hand or handed off.

**Guiding principles for v0.1**

- Proof of concept. Readability over durability.
- A handful of users; don't chase every edge case. Skip a bad image with a warning rather than building elaborate recovery.
- No extensive test suite. Each milestone has a short "done when" checklist to verify by hand.
- Each subcommand is one file, readable top to bottom.

**How to work through this spec:** build Milestone 0 first, then one milestone (one subcommand) per session. Every milestone is checked against the shared test set described in Sample data. The build order is `image_parquet`, `image_cluster_map`, `image_embed_onnx`, `cluster_embeds`: building the map second, with Embedding Atlas doing the embedding and projection in the meantime, gives a complete images-to-static-map round trip early. Don't start the next milestone until the current one's "done when" checklist passes on real data.

---

## Pipeline overview

```
Image directory ─┐
                 ├─> image_parquet ──> [A] images.parquet ─────────────────┐
CSV/Parquet  ────┘                          │                              │
 (URL/path col)                             v                              │
                                    image_embed_onnx                       │
                                            │                              v
                                            v                       embedding-atlas CLI
                                    [B] embedded.parquet ──────────────>  (web viewer)
                                            │                              │  ^
                                            v                              │  │
                                     cluster_embeds                        │  │
                                            │                              │  │
                                            v                              │  │
                                    [C] clustered.parquet ─────────────────┼──┘
                                            │                              │
                                            │     [D] exported selection <─┘
                                            │         (Parquet, from viewer)
                                            v                │
                                    image_cluster_map <──────┘
                                            │
                                            v
                                     static map (PNG)
```

Parquet files A, B and C are each a superset of the previous one: every step copies all incoming columns through untouched and only appends new ones. File D is whatever the viewer exports; `image_cluster_map` accepts it directly, which closes the round trip.

---

## Shared data contract

These column names are fixed across the whole tool. All subcommands read and write them by these names (overridable by flag where noted).

| Column | Type | Added by | Notes |
|---|---|---|---|
| `id` | int64 | image_parquet | 0..N-1, equal to row position. Neighbor ids refer to this. |
| `image` | struct{`bytes`: binary, `path`: string} | image_parquet | Hugging Face `Image` feature layout. Resized, re-encoded JPEG. |
| `filepath` | string | image_parquet | Original source path or URL, exactly as given. |
| `width`, `height` | int32 | image_parquet | Dimensions of the *resized* image. |
| `image_embedding` | list<float32> | image_embed_onnx | L2-normalized DINOv3 embedding. |
| `projection_x`, `projection_y` | float64 | cluster_embeds | 2D UMAP coords. These are the names embedding-atlas looks for by default. |
| `neighbors` | struct{`ids`: list<int64>, `distances`: list<float64>} | cluster_embeds | embedding-atlas neighbors format. |
| `cluster` | int64 | cluster_embeds | HDBSCAN label; `-1` means noise. |
| `cluster_probability` | float64 | cluster_embeds | HDBSCAN membership strength, 0–1. |

Any extra columns from an input CSV/Parquet (e.g. metadata) are carried through every step and will show up as filterable fields in embedding-atlas.

---

## Sample data

A shared test set lives in `sample_data/` so every milestone's "done when" checks run against the same files. The images in `sample_data/example_pension_files/` are **committed**, so everyone tests against the same files; `scripts/make_sample_data.py` can rebuild the set with one command.

**Source:** page images from the NARA Revolutionary War pension files, read from the Hugging Face dataset [`RevolutionCrossroads/nara_revolutionary_war_pension_files`](https://huggingface.co/datasets/RevolutionCrossroads/nara_revolutionary_war_pension_files). Only four columns are read (`NAID`, `pageObjectId`, `pageNumber`, `pageImageURL`), so the large text columns are never downloaded. The images themselves are fetched from the NARA URLs in `pageImageURL`.

**Usage**

```bash
python scripts/make_sample_data.py                        # 500 + 500 pages, 512 px JPGs
python scripts/make_sample_data.py --samples 50           # 50 + 50 pages: quicker to build and run
python scripts/make_sample_data.py --samples 50 --example # mixed sizes and formats
```

| Flag | Default | Meaning |
|---|---|---|
| `--samples` | `500` | Pages to sample from **each** set: first pages (`pageNumber == 1`) and all other pages. If a set has fewer rows, all of them are used and a warning is printed. |
| `--example` | off | Resize each image so its longest side is a random value from 500 to 1000 px, and save it as a randomly chosen `.jpg`, `.png`, `.tif`, or `.jp2`. Also writes `example_manifest.csv`. |
| `--workers` | `8` | Parallel download threads. |

Paths are resolved relative to the repo root (the script's parent's parent), so the script can be run from any directory. Sampling uses a fixed seed (`42`), and in `--example` mode each image's size and format are seeded from its `pageObjectId`, so rebuilding with the same flags gives the same files. The script does not clear old outputs: if you rebuild with a smaller `--samples` or switch modes, delete `sample_data/example_pension_files/` first so stale images don't linger.

The script's dependencies (`polars`, `huggingface_hub`, `requests`, `pillow`) are only needed to build the sample data; `polars` and `huggingface_hub` are not dependencies of the `atlas_prep` package.

Committed: the script, `sample_data/README.md`, `sample_data/catalog.csv`, `sample_data/example_manifest.csv`, and `sample_data/example_pension_files/`.

**Layout after running the script**

```
sample_data/
├── README.md               # committed: data source, license notes, how to rebuild
├── example_pension_files/  # committed example set: one file per sampled page, named <pageObjectId>.<ext>
├── catalog.csv             # committed: the sampled rows, table input for image_parquet
└── example_manifest.csv    # committed; written by --example
```

**`catalog.csv` contents** (one row per sampled page; first pages come first, then the other pages)

| Column | Contents |
|---|---|
| `NAID` | NARA identifier of the pension file the page belongs to. Several pages can share one `NAID`. |
| `pageObjectId` | Unique id of the page. Also the file name stem in `sample_data/example_pension_files/`. |
| `pageImageURL` | Public URL of the full-size page image. All rows are URLs; there are no local paths. |
| `first_page` | `yes` if the page is the first page of its file, otherwise `no`. Use it to confirm that metadata carries through to the viewer and to compare against `cluster`. |

**`example_manifest.csv` contents** (only with `--example`)

| Column | Contents |
|---|---|
| `pageObjectId` | Page id, matching `catalog.csv`. |
| `filename` | File written to `sample_data/example_pension_files/`. |
| `format` | `jpg`, `png`, `tif`, or `jp2`. |
| `targetSize` | The randomly chosen longest side, 500–1000 px. |
| `width`, `height` | Actual saved dimensions. These can be smaller than `targetSize` if the source image was smaller, since images are never upscaled. |

**What the two modes exercise**

- **Default mode** gives 512 px JPGs, which already match `image_parquet`'s default `--max-dimension`. This is the fastest path for checking the pipeline end to end.
- **`--example` mode** gives a directory of mixed formats (JPEG, PNG, LZW-compressed TIFF, lossy JPEG 2000) at sizes above 512 px, so `image_parquet` actually has to decode each format and downscale.
- **Clustering check:** the two sampled sets (first pages vs. other pages) are the only built-in grouping. First pages of pension files often share a layout (for example, a jacket or cover sheet), so they may gather in their own region, but this is a weaker signal than visually distinct categories. Treat `first_page` vs. `cluster` as a rough sanity check, not a pass/fail test. With the default 500 per set, there are more than enough points for UMAP's 15 neighbors and HDBSCAN's minimum cluster size.

**Edge cases not generated by the script.** The script does not create broken files, 16-bit or multi-page TIFFs, grayscale/RGBA images, very small images, local paths, or dead URLs. All saved images are 8-bit RGB. To check those behaviors in `image_parquet`, make the files by hand in a scratch folder under `out/`, for example `head -c 20000 sample_data/example_pension_files/<some>.jpg > out/edge/truncated.jpg` and a text file renamed to `out/edge/not_an_image.jpg`.

**Git hygiene:** add these to `.gitignore`: `out/`, `*.parquet`, `*.png` outputs at the repo root, and `thumbs/`. Put real or large datasets anywhere outside the repo.

**Standard test runs** (used by the milestone checks):

```bash
atlas_prep image_parquet sample_data/example_pension_files -o out/images.parquet --thumbnail-dir out/thumbs
atlas_prep image_parquet sample_data/catalog.csv --image-column pageImageURL -o out/catalog.parquet
atlas_prep image_cluster_map out/atlas_export.parquet -o out/map.png
atlas_prep image_embed_onnx out/images.parquet -o out/embedded.parquet
atlas_prep cluster_embeds out/embedded.parquet -o out/clustered.parquet
atlas_prep image_cluster_map out/clustered.parquet -o out/map.png
```

Writing everything to `out/` (gitignored) keeps test runs in one place. The catalog run downloads every image again from NARA, so it is slower than the directory run.

---

## Milestone 0 — Project scaffolding

**Goal:** an installable package with a working `atlas_prep` command, empty subcommands, and the sample data set.

**Layout**

```
atlas_prep/
├── pyproject.toml
├── README.md
├── spec.md
├── .gitignore
├── scripts/
│   └── make_sample_data.py # samples NARA pages into sample_data/ (see Sample data)
├── sample_data/
│   └── README.md           # the rest of this folder is generated
└── src/atlas_prep/
    ├── __init__.py
    ├── cli.py              # Typer app; registers subcommands
    ├── io.py               # read_parquet / write_parquet / image (de)serialization helpers
    ├── image_parquet.py
    ├── image_embed_onnx.py
    ├── cluster_embeds.py
    └── image_cluster_map.py
```

**Decisions**

- CLI framework: **Typer** (readable type-hinted signatures, free `--help`).
- Install with `mamba`/`conda` (recommended: `mamba create -n atlas_prep -c conda-forge python=3.12 libvips pyvips`, then `pip install -e .`), or with `uv` / `pip install -e ".[binary]"`; expose the `atlas_prep` entry point via `[project.scripts]`.
- Python ≥ 3.10.
- Dependencies: `typer`, `pandas`, `pyarrow`, `pillow`, `requests`, `numpy`, `onnxruntime`, `umap-learn>=0.6.0`, `scikit-learn>=1.3` (for `sklearn.cluster.HDBSCAN`), `tqdm`, `pyvips` (plus optional `binary` extra for `pyvips[binary]` and `rinnd` extra for `umap-learn[rinnd]`).
- `pyvips` needs the **libvips** shared library. The optional `[binary]` extra (`pyvips[binary]`) bundles it for pip/uv installs (no JPEG 2000 support); conda users get it from conda-forge (`libvips`), which reads JP2 too. If neither works, install it with `brew install vips` or `apt install libvips-dev`. Import pyvips lazily so `--help` works without libvips. The README must carry these install instructions.
- `scripts/make_sample_data.py` uses `polars` and `huggingface_hub`, which are **not** package dependencies; install them separately (`pip install polars huggingface_hub requests pillow`) when building the sample data.
- `embedding-atlas` is **not** a dependency. It is installed separately by the user (`pip install embedding-atlas` or `uvx embedding-atlas`). Keeping them decoupled is the point.
- Subcommand names use underscores to match the pipeline diagram: `atlas_prep image_parquet ...`. (Typer converts underscores to hyphens by default; set the command name explicitly so both work, or just pick one and document it.)
- Each subcommand prints a one-line summary at the end: rows in, rows out, rows skipped, output path.

**Shared helpers in `io.py`**

- `read_table(path) -> pd.DataFrame` — reads `.parquet` or `.csv` by extension.
- `write_parquet(df, path)` — writes with pyarrow; makes parent dirs.
- `image_to_hf(pil_img, path_str, quality=90) -> dict` — returns `{"bytes": ..., "path": ...}`.
- `hf_to_image(value) -> PIL.Image` — inverse.
- `require_columns(df, names)` — exits with a clear message if a column is missing.

**Done when**

- [x] `atlas_prep --help` lists the four subcommands.
- [x] `atlas_prep image_parquet --help` (and the others) run without error, even though they do nothing yet.
- [x] `python scripts/make_sample_data.py --samples 50` builds `sample_data/example_pension_files/` and `sample_data/catalog.csv` as described in the Sample data section, and `git status` stays clean afterward.
- [x] `python scripts/make_sample_data.py --samples 50 --example` also writes `sample_data/example_manifest.csv`, and `sample_data/example_pension_files/` contains a mix of `.jpg`, `.png`, `.tif`, and `.jp2` files.

---

## Milestone 1 — `image_parquet`

**Goal:** turn images on disk or at URLs into a single Parquet file with a resized image column.

**Usage**

```bash
# From a directory
atlas_prep image_parquet ./photos -o images.parquet

# From a spreadsheet with a column of paths/URLs
atlas_prep image_parquet catalog.csv --image-column image_url -o images.parquet

# Also write thumbnail files
atlas_prep image_parquet ./photos -o images.parquet --thumbnail-dir ./thumbs
```

**Arguments and options**

| Flag | Default | Meaning |
|---|---|---|
| `INPUT` (positional) | required | A directory, or a `.csv` / `.parquet` file. |
| `-o, --output` | required | Output Parquet path. |
| `--image-column` | `image_url` | Column holding URLs or paths (table input only). |
| `--max-dimension` | `512` | Longest side in pixels after resizing; aspect ratio preserved. Images smaller than this are not upscaled. |
| `--recursive / --no-recursive` | `--recursive` | Walk subdirectories (directory input only). |
| `--thumbnail-dir` | none | If set, also save each resized image as a `.jpg` here. |
| `--jpg-q` | `80` | JPEG quality (1-100) for the stored and thumbnail images. |
| `--chunk-size` | `250` | Images per Parquet row group / progress line. |
| `--num-workers` | `4` | Worker threads for image processing. |

**Behavior**

1. **Collect sources.**
   - Directory: glob for `.jpg`, `.jpeg`, `.png`, `.jp2`, `.j2k`, `.tif`, `.tiff` (case-insensitive), sorted for stable ordering. (`.png` is needed for the `--example` sample data.)
   - Table: read with `read_table`, take values from `--image-column`. Values starting with `http://` or `https://` are URLs; anything else is a local path, resolved relative to the table file's directory if not absolute.
2. **Load and resize** with **pyvips** (libvips): `pyvips.Image.thumbnail(path, max_dimension, height=max_dimension, size="down")`, which decodes and shrinks in one pass (shrink-on-load), so large TIFF and JPEG 2000 scans use little RAM. libvips handles JPG, PNG, TIFF (first page) and JP2 natively, **but the pip-bundled libvips (`pyvips[binary]`) has no JPEG 2000 support**; the conda-forge libvips does. Use the conda install if the input has `.jp2` files. Images smaller than the limit are not upscaled. Alpha is flattened onto white, and images with more than 3 bands are converted to sRGB. For URL input: `requests.get(url, timeout=30)`, then `pyvips.Image.thumbnail_buffer`.
3. **Re-encode** as JPEG into the image column. The column is the Hugging Face struct `{"bytes": <jpeg bytes>, "path": <original filename>}`.
4. **Thumbnails** (optional): save the same resized JPEG to `thumbnail_dir/<id>_<stem>.jpg` (the id prefix avoids name collisions).
5. **Failures:** if an image can't be fetched or decoded, print a warning with the source to stderr and skip it. Do not abort.
6. **Output columns:** `id`, `image`, `filepath`, `width`, `height`, plus all original columns when the input was a table. Assign `id` *after* dropping failures so it stays 0..N-1. `filepath` is the path relative to the input directory (directory input) or the value from `--image-column` (table input). Input columns that clash with these names are renamed with an `orig_` prefix.

**Implementation:** images are processed in chunks of `--chunk-size` through a `ThreadPoolExecutor` (`--num-workers`), and each chunk is flushed to Parquet with `pq.ParquetWriter` as a row group, so memory stays bounded. Progress is printed once per chunk. `pyvips` is imported lazily so `--help` works without libvips (see Milestone 0 for install instructions).

**Done when**

- [x] `sample_data/example_pension_files/` built with `--example` (a mix of JPG, PNG, JP2, and TIFF) produces a Parquet with one row per image, all resized to at most 512 px.
- [x] `sample_data/catalog.csv` with `--image-column pageImageURL` works, and `NAID`, `pageObjectId`, and `first_page` appear in the output.
- [x] A deliberately broken file (made by hand; see Sample data) is skipped with a warning.
- [x] `--thumbnail-dir` writes viewable JPEGs.
- [x] **Handoff check:** `embedding-atlas images.parquet --image image` opens and shows images (embedding-atlas will compute its own embeddings and projection here, which is fine).

---

## Milestone 2 — `image_cluster_map`

**Goal:** render a static PNG where each point on the 2D map is drawn as its image thumbnail.

This comes early because it doesn't depend on the embedding or clustering steps: it only needs images plus x/y coordinates. That means it can be built and tested right away against two sources of input:

- **An Embedding Atlas export (the round trip).** Open `images.parquet` in embedding-atlas, let it compute a projection, select points in the viewer (or select all), and export the selection as **Parquet**. That file goes straight into this command.
- **Existing notebook outputs.** The logic is being ported from existing Jupyter notebooks. When starting this milestone in Claude Code, point it at the notebook(s) and ask it to port the working rendering code into this structure rather than writing it from scratch. Where the notebook's behavior differs from this spec (draw order, scaling, colors), the notebook wins; update the spec to match.

Later, the output of `cluster_embeds` (Milestone 4) works here too, with no flags needed.

**Usage**

```bash
# From atlas_prep's own clustered output (defaults match)
atlas_prep image_cluster_map clustered.parquet -o map.png

# From an Embedding Atlas viewer export
atlas_prep image_cluster_map atlas_selection.parquet -o map.png --cluster-column cluster

# Custom sizes
atlas_prep image_cluster_map clustered.parquet -o map.png --canvas-size 6000 --thumb-size 48
```

**Arguments and options**

| Flag | Default | Meaning |
|---|---|---|
| `INPUT` | required | Parquet with an image column and x/y columns. |
| `-o, --output` | required | Output image path (`.png` or `.jpg`). |
| `--canvas-size` | `4000` | Width and height of the square output image in pixels. |
| `--thumb-size` | `64` | Longest side of each thumbnail in pixels. |
| `--image-column` | `image` | Column holding images. |
| `--x`, `--y` | `projection_x`, `projection_y` | Coordinate columns. These are also the names embedding-atlas uses when it computes the projection itself, so viewer exports usually work without changing them. |
| `--cluster-column` | `cluster` | Column to color borders by. **Optional:** if the column is missing, thumbnails are drawn with no border and a note is printed. |
| `--border / --no-border` | `--border` | Draw a thin colored border around each thumbnail by cluster. |
| `--background` | `white` | Canvas background color. |

**Behavior**

1. Read the Parquet. Check that the image, x, and y columns exist; the cluster column is optional.
2. Accept images either as the HF struct (`{"bytes", "path"}`) or as raw bytes, so files that went through embedding-atlas still decode. Put this tolerance in `io.hf_to_image` so every subcommand benefits.
3. Scale x/y isotropically into the canvas (preserving aspect ratio and centering the shorter axis), with a margin of `thumb_size` on every side so edge thumbnails aren't clipped. Flip y so the map's orientation matches embedding-atlas (screen y points down).
4. **Draw order** (when clusters are present): noise points (`cluster == -1`) first, then the rest sorted by `cluster_probability` ascending if that column exists, so the most confident members end up on top where images overlap. Without clusters, draw in row order.
5. For each row: decode the image, `thumbnail((thumb_size, thumb_size))`, optionally draw a 2–3 px border in the cluster's color (noise in light gray), and paste it centered on its point.
6. Cluster colors: cycle through a fixed qualitative palette (a hard-coded list of hex colors avoids a matplotlib dependency). Clusters from embedding-atlas may be strings rather than ints; map each distinct value to a palette color either way.
7. Save the canvas.

**Notes on the round trip**

- Export from the viewer as **Parquet**, not CSV or JSON, so the image bytes survive intact.
- An exported selection is a subset, so the map is drawn from just those rows, scaled to fill the canvas. That's a feature: brush a region in the viewer, export it, get a zoomed-in static map.
- Confirm the exported column names once by opening an export with `pandas` and listing its columns; adjust defaults here if they differ.

**Done when**

- [x] A Parquet exported from the Embedding Atlas viewer renders to a PNG whose layout visibly matches what was on screen.
- [x] Output matches the existing notebook's output closely enough on the same input.
- [x] Missing cluster column works (no borders, no crash).
- [x] A few thousand images render in a reasonable time on a laptop (sequential is fine).

---

## Milestone 3 — `image_embed_onnx`

**Goal:** add a DINOv3 embedding for each image using ONNX Runtime.

**Usage**

```bash
atlas_prep image_embed_onnx images.parquet -o embedded.parquet
atlas_prep image_embed_onnx images.parquet -o embedded.parquet --model models/dinov3_vitb16/model_q4.onnx
```

**Arguments and options**

| Flag | Default | Meaning |
|---|---|---|
| `INPUT` | required | Parquet with an `image` column. |
| `-o, --output` | required | Output Parquet path. |
| `--model` | `models/dinov3_vitb16/model_q4.onnx` | Path to the DINOv3 `.onnx` file. The model family is hard-coded; only the file location is configurable. |
| `--image-column` | `image` | Column to read images from. |
| `--batch-size` | `32` | Images per inference call. |

**Model notes**

- Default model: 4-bit weight-quantized (Q4) DINOv3 ViT-B/16 (`onnx/model_q4.onnx` + external weights `onnx/model_q4.onnx_data`, ~56 MB, 768-dim) from [`onnx-community/dinov3-vitb16-pretrain-lvd1689m-ONNX`](https://huggingface.co/onnx-community/dinov3-vitb16-pretrain-lvd1689m-ONNX), subject to Meta's `dinov3-license`. Chosen over the repo's INT8 `model_quantized.onnx` because Q4 keeps activations in FP32 (avoiding batch-dependent drift from per-tensor dynamic activation quantization on DINOv3 outliers). Documented in `README.md`; `models/` is gitignored.
- Model signature: input `pixel_values` `[batch, 3, H, W]` (`float32`), outputs `last_hidden_state` `[batch, (H//16)*(W//16)+5, 768]` and `pooler_output` `[batch, 768]`.

**Behavior**

1. Load the model with `onnxruntime.InferenceSession(model, providers=["CPUExecutionProvider"])`. (GPU/CoreML providers are a future flag.)
2. **Preprocess** each image to match `DINOv3ViTImageProcessorFast`:
   - Direct bilinear resize to 224×224 (no center crop, preserving full page edges/margins).
   - Scale to [0, 1], normalize with ImageNet mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`.
   - Transpose to CHW, stack into a float32 batch.
3. **Run** batches through the session.
4. **Pick the embedding:** use `pooler_output` if the export has it; otherwise take the CLS token, `last_hidden_state[:, 0, :]`.
5. **L2-normalize** each vector, so cosine distance and Euclidean distance rank neighbors the same way downstream.
6. Store as `image_embedding` (list of float32). All other columns pass through unchanged.

**Done when**

- [x] Output has the same row count as input, plus an `image_embedding` column of fixed length (e.g. 384 for ViT-S/16, 768 for ViT-B/16).
- [x] Vectors have unit norm.
- [x] Sanity check: near-duplicate images have cosine similarity close to 1, unrelated images noticeably lower.
- [x] **Handoff check:** `embedding-atlas embedded.parquet --image image --vector image_embedding` opens and uses *your* embeddings (it runs its own UMAP on them).

---

## Milestone 4 — `cluster_embeds`

**Goal:** add a 2D projection, nearest neighbors, and cluster labels.

**Usage**

```bash
atlas_prep cluster_embeds embedded.parquet -o clustered.parquet --random-seed 42
```

**Arguments and options**

| Flag | Default | Meaning |
|---|---|---|
| `INPUT` | required | Parquet with an `image_embedding` column. |
| `-o, --output` | required | Output Parquet path. |
| `--random-seed` | `42` | Passed to UMAP for reproducibility. |
| `--n-neighbors-out` | `15` | How many neighbors to store in the `neighbors` column. |

That is the full parameter surface for v0.1. UMAP uses the 0.6 pipeline (`compatibility_layout=False`); HDBSCAN uses library defaults (`copy=True`).

**Behavior**

1. Stack `image_embedding` into an `(N, D)` float32 array.
2. **Projection:** `umap.UMAP(random_state=seed, compatibility_layout=False).fit_transform(X)` → `projection_x`, `projection_y`. Opting into `compatibility_layout=False` enables UMAP 0.6's recursive initialization and Adam optimizer, keeps seeded runs multi-threaded and bit-for-bit reproducible, avoids 0.6's transition `FutureWarning`, and automatically uses the optional RINND neighbor backend (`pip install -e ".[rinnd]"`) for dense `float32` datasets with ≥ 4,096 rows.
3. **Neighbors:** `sklearn.neighbors.NearestNeighbors(n_neighbors=k+1, metric="cosine")` on the embeddings. Drop each point's self-match (explicitly excluding the row's own index so exact duplicates still work), then store `{"ids": [...], "distances": [...]}` per row, where ids are values from the `id` column.
4. **Clustering:** `sklearn.cluster.HDBSCAN(copy=True)` with defaults → `cluster` (from `labels_`) and `cluster_probability` (from `probabilities_`).
5. Print a short summary: number of clusters, number of noise points.

**Decision to make (flagged for v0.1):** run HDBSCAN on what?

- **Option A, the 2D UMAP coordinates.** Clusters line up with what you see on screen; fast. This is the recommended v0.1 default.
- **Option B, the raw high-dimensional embeddings.** Closer to the literal wording of the pipeline idea, but default HDBSCAN on 384–1024 dimensions often labels most points as noise.
- Implement A, keep the input to HDBSCAN in one clearly named variable so switching to B (or to a separate 10–50D UMAP run, a common middle ground) is a one-line change. This is also the natural seam for the future parameter sweeps.

**Structure for future sweeps:** write `project(X, seed) -> np.ndarray` and `cluster(Z) -> (labels, probs)` as plain functions, called from the command. A later sweep command can loop over parameter grids, call the same functions, and write suffixed columns (e.g. `cluster_mcs10`).

**Done when**

- [x] Output has `projection_x`, `projection_y`, `neighbors`, `cluster`, `cluster_probability`, plus all input columns.
- [x] Running twice with the same seed gives identical `projection_x` / `projection_y`.
- [x] Neighbor ids never include the row's own id.
- [x] **Handoff check:** `embedding-atlas clustered.parquet --image image --x projection_x --y projection_y --neighbors neighbors` opens, uses your layout, shows neighbors on selection, and lets you color by `cluster`.
- [x] `atlas_prep image_cluster_map clustered.parquet -o map.png` works with no extra flags.

---

## Embedding Atlas handoff cheat sheet

Install separately: `pip install embedding-atlas` (or `uvx embedding-atlas ...`).

| File | Command | What embedding-atlas does |
|---|---|---|
| `images.parquet` | `embedding-atlas images.parquet --image image` | Computes its own image embeddings and projection. |
| `embedded.parquet` | `embedding-atlas embedded.parquet --image image --vector image_embedding` | Uses your DINOv3 vectors; computes its own UMAP. |
| `clustered.parquet` | `embedding-atlas clustered.parquet --image image --x projection_x --y projection_y --neighbors neighbors` | Uses everything precomputed; just displays. Color by `cluster` in the UI. |

**Round trip back out:** in the viewer, select points (or all of them) and export the selection as Parquet, then run `atlas_prep image_cluster_map <export>.parquet -o map.png`.

Before relying on these, confirm the flags against `embedding-atlas --help` for your installed version; the CLI is under active development.

---

## Out of scope for v0.1 (future ideas)

- Parameter sweeps for UMAP / HDBSCAN in `cluster_embeds`.
- Swappable embedding models (CLIP, SigLIP, other DINO sizes) and GPU/CoreML execution providers.
- Parallel image downloads and decoding.
- Proper 16-bit TIFF tone mapping.
- A one-shot `atlas_prep run` command that chains all steps.
- Cluster labels/captions drawn on the static map.
- A real test suite.

---

## Open questions to settle as you go

1. ~~HDBSCAN input: 2D UMAP (recommended default) vs. raw embeddings vs. a higher-dim UMAP. See Milestone 3.~~ — **Settled:** 2D UMAP coordinates (`cluster_input = coords`), isolated in a single-line seam in `cluster_embeds.py` for future sweeps.
2. ~~Embedding preprocessing: center crop vs. direct resize for non-square images.~~ — **Settled:** direct bilinear resize to 224×224 (no center crop), preserving full page margins and matching `DINOv3ViTImageProcessorFast`.
3. ~~Which exact DINOv3 ONNX file (size, source, license) becomes the documented default.~~ — **Settled:** `onnx-community/dinov3-vitb16-pretrain-lvd1689m-ONNX` Q4 (`onnx/model_q4.onnx` + `onnx/model_q4.onnx_data`, ~56 MB, 768-dim, `dinov3-license`), stored under `models/dinov3_vitb16/`.
4. ~~Exact column names and image encoding in Embedding Atlas viewer exports~~ — **Settled:** `embedding-atlas` defaults to `projection_x` / `projection_y` and preserves the `image` column (`STRUCT(bytes, path)` or raw bytes) in Parquet exports.
5. ~~Whether `image_parquet` should store JPEG (smaller files) or PNG (lossless) bytes.~~ — **Settled:** JPEG (`--jpg-q`, default 80).
