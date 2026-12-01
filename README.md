# atlas_prep

A small Python CLI that turns a pile of images into an image-embedding cluster visualization. Every intermediate output is a Parquet file that [`embedding-atlas`](https://apple.github.io/embedding-atlas/tool.html) can open directly. See [spec.md](spec.md) for the full design.

## Install

`image_parquet` uses [pyvips](https://github.com/libvips/pyvips), which needs the **libvips** shared library. (`atlas_prep --help` works without it.)

**Option 1: conda / mamba (recommended)**

```bash
mamba create -n atlas_prep -c conda-forge python=3.12 libvips pyvips
mamba activate atlas_prep
pip install -e .
```

**Option 2: pip / uv**

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e ".[binary]"
```

The `[binary]` extra pulls in `pyvips[binary]`, which bundles libvips in the wheel, but that build **cannot read JPEG 2000 (`.jp2`) files**; those are skipped with a warning. Use the conda route (or a system libvips built with OpenJPEG, then `uv pip install -e .`) if you have JP2 inputs. If the bundled wheel doesn't work on your platform, install libvips yourself (`brew install vips`, `apt install libvips-dev`) and `pip install -e .`.

For large datasets (≥ 4,096 images), you can also install the optional `[rinnd]` extra (`pip install -e ".[rinnd]"` or `uv pip install -e ".[binary,rinnd]"`) to enable UMAP 0.6's faster RINND nearest-neighbor backend automatically.

`embedding-atlas` is not a dependency; install it separately (`pip install embedding-atlas`).

## Usage

```bash
atlas_prep --help
```

Subcommands (underscores, not hyphens): `image_parquet`, `image_embed_onnx`, `cluster_embeds`, `image_cluster_map`.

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

Preprocessing matches `DINOv3ViTImageProcessorFast`: direct bilinear resize to 224×224 (no center crop, preserving full page edges/margins), rescale to `[0, 1]`, ImageNet mean/std normalization, `pooler_output` (or `last_hidden_state[:, 0, :]`), and L2 normalization. Other DINOv3 ONNX variants (such as FP32 `model.onnx` or ViT-S/16) can be passed via `--model`.

## Sample data

```bash
pip install polars huggingface_hub requests pillow
python scripts/make_sample_data.py --samples 50
```

See [sample_data/README.md](sample_data/README.md).

## Known limitations (v0.1)

- Image decoding and colour conversion are done by libvips. 16-bit TIFF and CMYK inputs have not been checked for colour accuracy.
