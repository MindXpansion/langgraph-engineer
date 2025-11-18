import functools
import logging

from bs4 import BeautifulSoup
from langchain_community.document_loaders.recursive_url_loader import \
    RecursiveUrlLoader
from langchain_core.load import dumps, loads
from langgraph_engineer.constants import DOCS_PATH
import warnings

logger = logging.getLogger(__name__)


def html_to_markdown(tag):
    if tag.name in ["h1", "h2", "h3", "h4", "h5", "h6"]:
        level = int(tag.name[1])
        return f"{'#' * level} {tag.get_text()}\n\n"
    elif tag.name == "pre":
        code_content = tag.find("code")
        if code_content:
            return f"```\n{code_content.get_text()}\n```\n\n"
        else:
            return f"```\n{tag.get_text()}\n```\n\n"
    elif tag.name == "p":
        return f"{tag.get_text()}\n\n"
    return ""


def clean_document(html_content):
    soup = BeautifulSoup(html_content, "html.parser")
    markdown_content = ""
    for child in soup.recursiveChildGenerator():
        if child.name:
            markdown_content += html_to_markdown(child)
    return markdown_content


def ingest(dry_run: bool = False):
    logger.info("Ingesting documents...")

    # LangGraph docs
    url = "https://python.langchain.com/docs/langgraph/"

    try:
        loader = RecursiveUrlLoader(
            url=url, max_depth=20, extractor=lambda x: clean_document(x)
        )
        logger.info("Loading documents from %s (this may take a while)...", url)
        docs = loader.load()

        if not docs:
            logger.warning("No documents were loaded from %s", url)
            return

        logger.info("Loaded %d documents", len(docs))

    except Exception as e:
        logger.error("Failed to load documents from %s: %s", url, e)
        raise RuntimeError(f"Document ingestion failed: {e}") from e

    try:
        # Sort the list based on the URLs in 'metadata' -> 'source'
        d_sorted = sorted(docs, key=lambda x: x.metadata.get("source", ""))
        d_reversed = list(reversed(d_sorted))
    except Exception as e:
        logger.error("Failed to sort documents: %s", e)
        raise RuntimeError(f"Document processing failed: {e}") from e

    if dry_run:
        print(_format_docs(d_reversed))
        return

    try:
        # Ensure parent directory exists
        DOCS_PATH.parent.mkdir(parents=True, exist_ok=True)

        # Dump the documents to 'DOCS_PATH'
        docs_str = dumps(d_reversed)
        with DOCS_PATH.open("w") as f:
            f.write(docs_str)
        logger.info("Documents ingested successfully to %s", DOCS_PATH)

    except Exception as e:
        logger.error("Failed to write documents to %s: %s", DOCS_PATH, e)
        raise RuntimeError(f"Failed to save documents: {e}") from e


def _format_docs(docs):
    return "\n\n\n --- \n\n\n".join([doc.page_content for doc in docs])


@functools.lru_cache
def load_docs() -> str:
    """Load and return formatted documentation.

    Returns:
        str: Formatted documentation string.

    Raises:
        RuntimeError: If documents cannot be loaded or parsed.
    """
    # Load the documents from 'DOCS_PATH'
    if not DOCS_PATH.exists():
        logger.warning("No documents found at %s. Ingesting documents...", DOCS_PATH)
        try:
            ingest()
        except Exception as e:
            logger.error("Failed to ingest documents: %s", e)
            raise RuntimeError(f"Could not load or ingest documents: {e}") from e

    try:
        with DOCS_PATH.open("r") as f:
            # Suppress warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                content = f.read()

                if not content:
                    logger.error("Document file is empty: %s", DOCS_PATH)
                    raise RuntimeError(f"Document file is empty: {DOCS_PATH}")

                d_reversed = loads(content)

    except FileNotFoundError as e:
        logger.error("Document file not found: %s", DOCS_PATH)
        raise RuntimeError(f"Document file not found: {DOCS_PATH}") from e
    except Exception as e:
        logger.error("Failed to load documents from %s: %s", DOCS_PATH, e)
        raise RuntimeError(f"Failed to load documents: {e}") from e

    # Concatenate the 'page_content'
    try:
        return _format_docs(d_reversed)
    except Exception as e:
        logger.error("Failed to format documents: %s", e)
        raise RuntimeError(f"Failed to format documents: {e}") from e
