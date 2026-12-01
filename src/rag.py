"""Lightweight, pure-NumPy Retrieval-Augmented Generation (RAG) engine for EcoBite.

Loads domain knowledge documents from `data/docs/` (plus optional uploaded in-session
documents), chunks them with overlap while preserving Markdown section headings, and
retrieves the top-k most relevant passages via TF-IDF cosine similarity.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DOCS_DIR = Path(__file__).resolve().parent.parent / "data" / "docs"

STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
        "for", "from", "has", "have", "how", "i", "if", "in", "is", "it",
        "its", "me", "my", "of", "on", "or", "our", "should", "so", "that",
        "the", "their", "them", "there", "these", "this", "to", "us", "was",
        "we", "what", "when", "where", "which", "who", "will", "with", "you", "your",
    }
)


@dataclass(frozen=True)
class DocumentChunk:
    """A single indexed text chunk from a knowledge base document."""

    chunk_id: str
    source: str
    section: str
    content: str


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved knowledge base chunk with cosine similarity score."""

    chunk_id: str
    source: str
    section: str
    content: str
    score: float


def tokenize(text: str) -> list[str]:
    """Extract normalized unigrams and informative bigrams for TF-IDF indexing."""
    words = re.findall(r"[a-z0-9°]+(?:[-/][a-z0-9°]+)?", (text or "").lower())
    filtered = [w for w in words if len(w) > 1 and w not in STOPWORDS]
    if not filtered:
        return words
    bigrams = [f"{filtered[i]}_{filtered[i + 1]}" for i in range(len(filtered) - 1)]
    return filtered + bigrams


def chunk_document(
    text: str,
    source: str,
    *,
    chunk_size: int = 520,
    chunk_overlap: int = 100,
) -> list[DocumentChunk]:
    """Split a Markdown/text document into overlapping chunks preserving section titles."""
    cleaned = (text or "").replace("\r\n", "\n").strip()
    if not cleaned:
        return []

    sections: list[tuple[str, str]] = []
    current_heading = Path(source).stem.replace("_", " ").title()
    buffer: list[str] = []

    for line in cleaned.splitlines():
        heading_match = re.match(r"^#{1,3}\s+(.+)$", line.strip())
        if heading_match:
            if buffer:
                sections.append((current_heading, "\n".join(buffer).strip()))
                buffer = []
            current_heading = heading_match.group(1).strip()
        else:
            buffer.append(line)
    if buffer:
        sections.append((current_heading, "\n".join(buffer).strip()))

    chunks: list[DocumentChunk] = []
    idx = 0
    step = max(120, chunk_size - chunk_overlap)

    for section_title, body in sections:
        if not body:
            continue
        if len(body) <= chunk_size:
            idx += 1
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{source}::chunk_{idx}",
                    source=source,
                    section=section_title,
                    content=body,
                )
            )
            continue

        start = 0
        while start < len(body):
            end = min(len(body), start + chunk_size)
            if end < len(body):
                split_at = body.rfind("\n", start + step // 2, end)
                if split_at == -1:
                    split_at = body.rfind(". ", start + step // 2, end)
                    if split_at != -1:
                        split_at += 1
                if split_at != -1 and split_at > start:
                    end = split_at
            piece = body[start:end].strip()
            if piece:
                idx += 1
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{source}::chunk_{idx}",
                        source=source,
                        section=section_title,
                        content=piece,
                    )
                )
            if end >= len(body):
                break
            start = max(start + 1, end - chunk_overlap)

    return chunks


class EcoBiteKnowledgeBase:
    """Pure-NumPy TF-IDF cosine-similarity retriever over EcoBite docs."""

    def __init__(self, chunks: list[DocumentChunk]) -> None:
        self.chunks = list(chunks)
        self._vocab: dict[str, int] = {}
        self._idf: np.ndarray = np.array([], dtype=np.float32)
        self._matrix: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self._build_index()

    @classmethod
    def from_directory(
        cls,
        docs_dir: Path = DOCS_DIR,
        *,
        extra_docs: dict[str, str] | None = None,
        chunk_size: int = 520,
        chunk_overlap: int = 100,
    ) -> "EcoBiteKnowledgeBase":
        all_chunks: list[DocumentChunk] = []
        if docs_dir.is_dir():
            for path in sorted(docs_dir.iterdir()):
                if path.is_file() and path.suffix.lower() in {".md", ".txt"}:
                    text = path.read_text(encoding="utf-8-sig", errors="replace")
                    all_chunks.extend(
                        chunk_document(
                            text,
                            source=path.name,
                            chunk_size=chunk_size,
                            chunk_overlap=chunk_overlap,
                        )
                    )
        if extra_docs:
            for filename, content in extra_docs.items():
                all_chunks.extend(
                    chunk_document(
                        content,
                        source=f"uploaded:{filename}",
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                    )
                )
        return cls(all_chunks)

    def _build_index(self) -> None:
        if not self.chunks:
            return

        tokenized_docs = [tokenize(f"{c.section} {c.content}") for c in self.chunks]
        df: Counter[str] = Counter()
        for tokens in tokenized_docs:
            df.update(set(tokens))

        vocab_terms = sorted(df.keys())
        self._vocab = {term: i for i, term in enumerate(vocab_terms)}
        n_docs = len(self.chunks)
        n_terms = len(vocab_terms)

        idf = np.zeros(n_terms, dtype=np.float32)
        for term, col in self._vocab.items():
            idf[col] = math.log((1.0 + n_docs) / (1.0 + df[term])) + 1.0
        self._idf = idf

        matrix = np.zeros((n_docs, n_terms), dtype=np.float32)
        for row_idx, tokens in enumerate(tokenized_docs):
            counts = Counter(tokens)
            for term, freq in counts.items():
                col = self._vocab.get(term)
                if col is not None:
                    matrix[row_idx, col] = (1.0 + math.log(freq)) * idf[col]
            norm = float(np.linalg.norm(matrix[row_idx]))
            if norm > 0.0:
                matrix[row_idx] /= norm
        self._matrix = matrix

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 3,
        min_score: float = 0.05,
    ) -> list[RetrievedChunk]:
        """Return up to top_k chunks ranked by cosine similarity."""
        if not self.chunks or not self._vocab or not (query or "").strip():
            return []

        tokens = tokenize(query)
        if not tokens:
            return []

        q_vec = np.zeros(len(self._vocab), dtype=np.float32)
        counts = Counter(tokens)
        for term, freq in counts.items():
            col = self._vocab.get(term)
            if col is not None:
                q_vec[col] = (1.0 + math.log(freq)) * self._idf[col]

        norm = float(np.linalg.norm(q_vec))
        if norm == 0.0:
            return []
        q_vec /= norm

        scores = self._matrix @ q_vec
        ranked_indices = np.argsort(scores)[::-1][: max(1, top_k)]

        results: list[RetrievedChunk] = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if score < min_score:
                continue
            chunk = self.chunks[int(idx)]
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    source=chunk.source,
                    section=chunk.section,
                    content=chunk.content,
                    score=round(score, 4),
                )
            )
        return results


def format_retrieved_context(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks into a concise citation-ready context block."""
    if not chunks:
        return ""
    blocks: list[str] = []
    for chunk in chunks:
        blocks.append(
            f"[Source: {chunk.source} | Section: {chunk.section} | Relevance: {chunk.score:.2f}]\n"
            f"{chunk.content}"
        )
    return "\n\n---\n\n".join(blocks)
