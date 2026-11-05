"""Typer app; registers the four subcommands (names use underscores, as in the spec)."""
import typer

from atlas_prep import cluster_embeds, image_cluster_map, image_embed_onnx, image_parquet

app = typer.Typer(
    help="Turn a pile of images into an image-embedding cluster visualization.",
    no_args_is_help=True,
    add_completion=False,
)

app.command("image_parquet")(image_parquet.run)
app.command("image_embed_onnx")(image_embed_onnx.run)
app.command("cluster_embeds")(cluster_embeds.run)
app.command("image_cluster_map")(image_cluster_map.run)

if __name__ == "__main__":
    app()
