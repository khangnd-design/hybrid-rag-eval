import re
from pathlib import Path

from rag.schemas import Chunk, Document

HEADING_PATTERN = re.compile(r"^(#{1,3})\s+(.+)$", re.MULTILINE)


def load_markdown_documents(docs_dir: Path) -> list[Document]:
    """Load all .md files from a directory in deterministic sorted order."""
    if not docs_dir.exists():
        raise FileNotFoundError(f"Documents directory not found: {docs_dir}")

    documents: list[Document] = []
    for path in sorted(docs_dir.glob("*.md")):
        content = path.read_text(encoding="utf-8").strip()
        if content:
            documents.append(Document(source=path.name, content=content))
    return documents


def _split_by_headings(text: str) -> list[tuple[str, str]]:
    """Split markdown text into (section_title, section_body) pairs."""
    matches = list(HEADING_PATTERN.finditer(text))
    if not matches:
        return [("General", text.strip())]

    sections: list[tuple[str, str]] = []
    # Capture any intro text before the first heading
    if matches[0].start() > 0:
        preamble = text[: matches[0].start()].strip()
        if preamble:
            sections.append(("General", preamble))

    for i, match in enumerate(matches):
        heading = match.group(2).strip()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if body:
            sections.append((heading, body))

    return sections


def _window_words(words: list[str], chunk_size: int, overlap: int) -> list[str]:
    """Slice a list of words into overlapping windows."""
    if len(words) <= chunk_size:
        return [" ".join(words)]

    step = chunk_size - overlap
    windows: list[str] = []
    for start in range(0, len(words), step):
        window = words[start : start + chunk_size]
        if not window:
            break
        windows.append(" ".join(window))
        if start + chunk_size >= len(words):
            break
    return windows


class MarkdownChunker:
    """Structure-aware chunker: splits by Markdown headings first, then applies word overlap."""

    def __init__(self, chunk_size_words: int = 120, chunk_overlap_words: int = 25) -> None:
        if chunk_size_words <= 0:
            raise ValueError("chunk_size_words must be positive.")
        if chunk_overlap_words < 0 or chunk_overlap_words >= chunk_size_words:
            raise ValueError("chunk_overlap_words must be >= 0 and < chunk_size_words.")
        self.chunk_size_words = chunk_size_words
        self.chunk_overlap_words = chunk_overlap_words

    def chunk_document(self, doc: Document) -> list[Chunk]:
        chunks: list[Chunk] = []
        sections = _split_by_headings(doc.content)
        idx = 0

        for section_title, body in sections:
            words = body.split()
            if not words:
                continue
            for window_text in _window_words(words, self.chunk_size_words, self.chunk_overlap_words):
                # Prepend section heading so each chunk stays self-contained for embeddings & BM25
                enriched_text = f"[{section_title}]\n{window_text}"
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc.source}::{idx}",
                        source=doc.source,
                        section=section_title,
                        text=enriched_text,
                        word_count=len(window_text.split()),
                    )
                )
                idx += 1

        return chunks

    def chunk_documents(self, docs: list[Document]) -> list[Chunk]:
        all_chunks: list[Chunk] = []
        for doc in docs:
            all_chunks.extend(self.chunk_document(doc))
        return all_chunks
