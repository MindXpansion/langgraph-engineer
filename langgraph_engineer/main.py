import logging
import sys
from pathlib import Path
from typing import List, Optional

import typer
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.utils import image as image_utils
from langgraph.graph import END
from langgraph_engineer import ingest, system
from typing_extensions import Annotated


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = typer.Typer(no_args_is_help=True, add_completion=True)


@app.command(name="create")
def create(
    description: str = typer.Argument(
        ..., help="Description of the application to be created."
    ),
    diagram: Annotated[
        Optional[Path],
        typer.Option(
            help="Path to the image file to be used as the base for the graph"
        ),
    ] = None,
    output: Annotated[
        Optional[Path],
        typer.Option(
            help="Path to the file where the graph should be saved. Default is stdout.",
        ),
    ] = None,
):
    """
    Create a graph from an image file.
    """
    # Validate diagram file if provided
    if diagram:
        if not diagram.exists():
            logger.error(f"Diagram file not found: {diagram}")
            typer.echo(f"Error: Diagram file not found: {diagram}", err=True)
            raise typer.Exit(code=1)

        # Validate it's an image file
        valid_extensions = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp'}
        if diagram.suffix.lower() not in valid_extensions:
            logger.error(f"Invalid image format: {diagram.suffix}")
            typer.echo(f"Error: Invalid image format. Supported formats: {', '.join(valid_extensions)}", err=True)
            raise typer.Exit(code=1)

    # Validate output directory exists if output path is provided
    if output:
        output_dir = output.parent
        if not output_dir.exists():
            logger.error(f"Output directory does not exist: {output_dir}")
            typer.echo(f"Error: Output directory does not exist: {output_dir}", err=True)
            raise typer.Exit(code=1)

    try:
        graph_ = system.build_graph()
        content = []

        if diagram:
            try:
                image = image_utils.image_to_data_url(str(diagram))
                content.append({"type": "image_url", "image_url": image})
            except Exception as e:
                logger.error(f"Failed to process image: {e}")
                typer.echo(f"Error: Failed to process image: {e}", err=True)
                raise typer.Exit(code=1)

        content.append({"type": "text", "text": description})

        last_chunk = None
        try:
            for chunk in graph_.stream(HumanMessage(content=content)):
                typer.echo(f"Running step {next(iter(chunk))}...")
                last_chunk = chunk
        except Exception as e:
            logger.error(f"Graph execution failed: {e}")
            typer.echo(f"Error: Graph execution failed. This may be due to API issues or network problems: {e}", err=True)
            raise typer.Exit(code=1)

        code_content = ""
        if last_chunk and END in last_chunk:
            messages: List[BaseMessage] = last_chunk[END]
            if messages:
                code_content = messages[-1].content
            else:
                logger.warning("No messages returned from graph execution")
                typer.echo("Warning: No code was generated", err=True)
        else:
            logger.error("Graph execution did not complete successfully")
            typer.echo("Error: Graph execution did not complete successfully", err=True)
            raise typer.Exit(code=1)

        if output:
            try:
                with output.open("w") as f:
                    f.write(code_content)
                typer.echo(f"Code successfully written to {output}")
            except Exception as e:
                logger.error(f"Failed to write output file: {e}")
                typer.echo(f"Error: Failed to write output file: {e}", err=True)
                raise typer.Exit(code=1)
        else:
            typer.echo(code_content)

    except typer.Exit:
        raise
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        typer.echo(f"Error: An unexpected error occurred: {e}", err=True)
        raise typer.Exit(code=1)


@app.command(name="ingest")
def ingest_docs(
    dry_run: bool = typer.Option(
        False, help="Print the ingested documents instead of writing them to file."
    )
):
    """
    Ingest a file into the graph.
    """
    ingest.ingest(dry_run=dry_run)


if __name__ == "__main__":
    app()
