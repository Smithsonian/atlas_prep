"""Add a DINOv3 image embedding column using ONNX Runtime."""
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import typer
from PIL import Image
from tqdm import tqdm

from atlas_prep.io import hf_to_image

DEFAULT_MODEL = Path("models/dinov3_vitb16/model_q4.onnx")
EMBEDDING_COLUMN = "image_embedding"

# Matches onnx-community/dinov3-vitb16-pretrain-lvd1689m-ONNX (DINOv3ViTImageProcessorFast)
INPUT_NAME = "pixel_values"
IMAGE_SIZE = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_session(model_path: Path):
    """Load the DINOv3 ONNX model on CPU and pick its input/output tensor names."""
    if not model_path.is_file():
        typer.echo(
            f"Error: model file not found: {model_path}\n"
            "See README.md for instructions on downloading the DINOv3 ONNX weights.",
            err=True,
        )
        raise typer.Exit(1)

    import onnxruntime as ort

    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])

    input_names = [i.name for i in session.get_inputs()]
    if INPUT_NAME not in input_names:
        typer.echo(
            f"Error: expected model input '{INPUT_NAME}', found {input_names}", err=True
        )
        raise typer.Exit(1)

    output_names = [o.name for o in session.get_outputs()]
    if "pooler_output" in output_names:
        output_name = "pooler_output"
    elif "last_hidden_state" in output_names:
        output_name = "last_hidden_state"
    else:
        typer.echo(
            f"Error: expected 'pooler_output' or 'last_hidden_state' output, found {output_names}",
            err=True,
        )
        raise typer.Exit(1)

    return session, INPUT_NAME, output_name


def preprocess_image(pil_img: Image.Image) -> np.ndarray:
    """Resize directly to 224x224 (bilinear), normalize with ImageNet stats, return CHW float32."""
    resized = pil_img.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / np.float32(255.0)
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(arr, (2, 0, 1))


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize each row vector to unit length."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms > 0, norms, 1.0)
    return (vectors / norms).astype(np.float32, copy=False)


def run_batch(session, input_name: str, output_name: str, batch_arrays: list[np.ndarray]) -> np.ndarray:
    """Run one preprocessed batch through ONNX Runtime and return L2-normalized (B, D) float32 vectors."""
    batch = np.ascontiguousarray(np.stack(batch_arrays, axis=0), dtype=np.float32)
    (raw_out,) = session.run([output_name], {input_name: batch})
    embeddings = raw_out[:, 0, :] if output_name == "last_hidden_state" else raw_out
    return l2_normalize(np.asarray(embeddings, dtype=np.float32))


def embeddings_to_arrow(matrix: np.ndarray) -> pa.ListArray:
    """Pack an (N, D) float32 matrix into a PyArrow list<float32> array without Python loops."""
    n, d = matrix.shape
    offsets = np.arange(0, (n + 1) * d, d, dtype=np.int32)
    values = pa.array(np.ascontiguousarray(matrix, dtype=np.float32).reshape(-1), type=pa.float32())
    return pa.ListArray.from_arrays(offsets, values)


def run(
    input_path: Path = typer.Argument(..., help="Parquet file with an image column."),
    output_parquet: Path = typer.Option(..., "--output", "-o", help="Destination .parquet file path."),
    model_path: Path = typer.Option(
        DEFAULT_MODEL, "--model", help="Path to the DINOv3 .onnx model file."
    ),
    image_column: str = typer.Option("image", help="Column to read images from."),
    batch_size: int = typer.Option(32, min=1, help="Images per inference call."),
) -> None:
    """Add an L2-normalized DINOv3 image_embedding column using ONNX Runtime."""
    if input_path.suffix.lower() != ".parquet":
        raise typer.BadParameter(f"Expected a .parquet file: {input_path}")

    table = pq.read_table(input_path)
    if image_column not in table.schema.names:
        typer.echo(
            f"Error: missing column(s) ['{image_column}']. Available: {table.schema.names}",
            err=True,
        )
        raise typer.Exit(1)

    rows_in = table.num_rows
    if rows_in == 0:
        typer.echo(f"Error: input Parquet has 0 rows: {input_path}", err=True)
        raise typer.Exit(1)

    session, input_name, output_name = load_session(model_path)

    images_col = table.column(image_column).to_pylist()
    kept_indices: list[int] = []
    batch_arrays: list[np.ndarray] = []
    embedding_chunks: list[np.ndarray] = []
    skipped = 0

    for idx, value in enumerate(tqdm(images_col, desc="Embedding images", unit="img")):
        try:
            img = hf_to_image(value)
            arr = preprocess_image(img)
        except Exception as exc:
            typer.echo(f"[WARN] Skipping row {idx}: could not decode image ({exc})", err=True)
            skipped += 1
            continue

        kept_indices.append(idx)
        batch_arrays.append(arr)

        if len(batch_arrays) == batch_size:
            embedding_chunks.append(run_batch(session, input_name, output_name, batch_arrays))
            batch_arrays.clear()

    if batch_arrays:
        embedding_chunks.append(run_batch(session, input_name, output_name, batch_arrays))
        batch_arrays.clear()

    if not embedding_chunks:
        typer.echo("Error: no images could be embedded.", err=True)
        raise typer.Exit(1)

    all_embeddings = np.concatenate(embedding_chunks, axis=0)
    out_table = table.take(kept_indices) if skipped else table
    if EMBEDDING_COLUMN in out_table.schema.names:
        typer.echo(f"Note: replacing existing '{EMBEDDING_COLUMN}' column.", err=True)
        out_table = out_table.drop_columns([EMBEDDING_COLUMN])
    out_table = out_table.append_column(EMBEDDING_COLUMN, embeddings_to_arrow(all_embeddings))

    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(out_table, output_parquet)

    typer.echo(
        f"Done. rows in: {rows_in}, rows out: {out_table.num_rows}, "
        f"skipped: {skipped}, output: {output_parquet}"
    )
