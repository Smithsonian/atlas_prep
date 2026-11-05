# atlas_prep

A small Python CLI that turns a pile of images into an image-embedding cluster visualization. Every intermediate output is a Parquet file that [`embedding-atlas`](https://apple.github.io/embedding-atlas/tool.html) can open directly. See [spec.md](spec.md) for the full design.

## Install

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e .
```

`embedding-atlas` is not a dependency; install it separately (`pip install embedding-atlas`).

## Usage

```bash
atlas_prep --help
```

Subcommands (underscores, not hyphens): `image_parquet`, `image_embed_onnx`, `cluster_embeds`, `image_cluster_map`.

## Sample data

```bash
pip install polars huggingface_hub requests pillow
python scripts/make_sample_data.py --samples 50
```

See [sample_data/README.md](sample_data/README.md).

## Known limitations (v0.1)

- 16-bit TIFFs are converted with a plain `convert("RGB")` and may look washed out.
