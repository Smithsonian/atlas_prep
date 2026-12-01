# atlas_prep: notes for Claude

See [spec.md](spec.md) for the design and [README.md](README.md) for install instructions.

## Environments (mamba, in `~/miniforge3/envs/`)

- `embedding_atlas`: has `embedding-atlas` installed (CPU-only torch, deliberately **no heavy GPU libraries**). Use it as is; **never install your own copy** of embedding-atlas or torch.
- Running `atlas_prep` itself needs libvips. No existing env has pyvips; for testing, create a throwaway env **outside the repo**, e.g. `mamba create -y -p <scratchpad>/cenv -c conda-forge python=3.12 libvips pyvips typer pandas pyarrow pillow requests`, then run with `PYTHONPATH=src`. Use the conda libvips, not the pip `pyvips[binary]` wheel: the wheel cannot read JPEG 2000, so `.jp2` files get skipped.

## Handoff check: does embedding-atlas open the Parquet?

Run this when asked to check that an `image_parquet` output opens in embedding-atlas.

1. Build the Parquet from the sample images (use a scratch/ignored output path; `*.parquet`, `out/` and `thumbs/` are git-ignored):
   `python -m atlas_prep.cli image_parquet sample_data/example_pension_files -o out/images.parquet`
   Expect 100 rows written, 0 skipped. Skips of `.jp2` files mean the wrong libvips.
2. Quick check, no model download (about 15 s): start in the background and probe it.
   ```bash
   ~/miniforge3/envs/embedding_atlas/bin/embedding-atlas out/images.parquet --image image \
     --disable-projection --host 127.0.0.1 --port 5055
   curl -s http://127.0.0.1:5055/data/metadata.json     # should show "image":"image"
   curl -s -X POST http://127.0.0.1:5055/data/query -H 'Content-Type: application/json' \
     -d '{"type":"json","sql":"SELECT COUNT(*) AS n, typeof(image) AS t FROM dataset GROUP BY t"}'
   ```
   Expect `n` = 100 and type `STRUCT(bytes BLOB, path VARCHAR)`. This verifies loading but not that thumbnails render.
3. Visual check (the user wants to see it): same command without `--disable-projection`, plus a tiny model, run in the background:
   `--model facebook/deit-tiny-patch16-224 --batch-size 8`
   Embedding 100 images takes about 7 s on CPU; the first UMAP run takes about a minute (numba compile), so poll `curl http://127.0.0.1:5055/` until it returns 200. Then tell the user to open http://127.0.0.1:5055.
4. Kill the server afterwards if the user asks (`pkill -f embedding-atlas`). Port 5055 is just a convention; change it if busy.

Confirm flags with `embedding-atlas --help` first; the CLI changes between versions. You cannot see the rendered page, so say that the visual check is up to the user.
