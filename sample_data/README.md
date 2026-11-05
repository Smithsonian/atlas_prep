# sample_data

Shared test set for every milestone. Everything here is committed; `scripts/make_sample_data.py` can rebuild it.

**Source:** page images from the NARA Revolutionary War pension files, via the Hugging Face dataset
[`RevolutionCrossroads/nara_revolutionary_war_pension_files`](https://huggingface.co/datasets/RevolutionCrossroads/nara_revolutionary_war_pension_files).
The images are fetched from the public NARA URLs in `pageImageURL`. Check NARA and the dataset card for license/usage terms before redistributing.

**Rebuild:**

```bash
pip install polars huggingface_hub requests pillow
python scripts/make_sample_data.py --samples 50            # 512 px JPGs
python scripts/make_sample_data.py --samples 50 --example  # mixed sizes and formats
```

The script does not clear old outputs; delete `sample_data/example_pension_files/` before rebuilding in a different mode.

**Contents:** `example_pension_files/` (the images), `catalog.csv` (columns `NAID`, `pageObjectId`, `pageImageURL`, `first_page`), and `example_manifest.csv` (written with `--example`).
