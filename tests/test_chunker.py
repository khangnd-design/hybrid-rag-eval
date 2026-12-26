from pathlib import Path

import pytest

from rag.chunker import MarkdownChunker, load_markdown_documents
from rag.schemas import Document


def test_chunker_preserves_markdown_sections() -> None:
    doc = Document(
        source="sample.md",
        content="# Intro\n\n## Pooling\nSet pool_size to 10.\n\n## Timeouts\nSet lock_timeout to 5s.",
    )
    chunker = MarkdownChunker(chunk_size_words=50, chunk_overlap_words=10)
    chunks = chunker.chunk_document(doc)

    assert len(chunks) == 2
    assert chunks[0].section == "Pooling"
    assert chunks[0].chunk_id == "sample.md::0"
    assert "[Pooling]" in chunks[0].text
    assert chunks[1].section == "Timeouts"
    assert chunks[1].chunk_id == "sample.md::1"


def test_chunker_applies_word_overlap() -> None:
    words = [f"w{i}" for i in range(25)]
    doc = Document(source="long.md", content=f"## Long Section\n{' '.join(words)}")
    chunker = MarkdownChunker(chunk_size_words=10, chunk_overlap_words=3)
    chunks = chunker.chunk_document(doc)

    assert len(chunks) == 4
    # First chunk ends with w7 w8 w9; second chunk must start with w7 w8 w9
    first_body = chunks[0].text.splitlines()[1].split()
    second_body = chunks[1].text.splitlines()[1].split()
    assert first_body[-3:] == second_body[:3]


def test_chunker_rejects_invalid_params() -> None:
    with pytest.raises(ValueError):
        MarkdownChunker(chunk_size_words=10, chunk_overlap_words=10)
    with pytest.raises(ValueError):
        MarkdownChunker(chunk_size_words=0, chunk_overlap_words=0)


def test_load_sample_docs() -> None:
    docs_dir = Path(__file__).resolve().parents[1] / "data" / "docs"
    docs = load_markdown_documents(docs_dir)
    assert len(docs) == 4

    chunker = MarkdownChunker(chunk_size_words=120, chunk_overlap_words=25)
    chunks = chunker.chunk_documents(docs)
    assert len(chunks) >= 10
    assert all(c.chunk_id for c in chunks)
