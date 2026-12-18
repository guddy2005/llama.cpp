"""Semantic chunking of KnowledgeRecord pages into retrievable units,
plus per-record chunking that preserves provenance."""
import re

CHARS_PER_TOKEN = 4


def chunk_text(text: str, size_tokens: int = 400,
               overlap_tokens: int = 60) -> list[str]:
    size = size_tokens * CHARS_PER_TOKEN
    overlap = overlap_tokens * CHARS_PER_TOKEN
    blocks = [b.strip() for b in re.split(r"\n\s*\n|\n(?=#)", text)
              if b.strip()]
    chunks, cur = [], ""
    for b in blocks:
        if len(cur) + len(b) + 1 <= size:
            cur = (cur + "\n" + b).strip()
        else:
            if cur:
                chunks.append(cur)
            if len(b) > size:
                for i in range(0, len(b), size - overlap):
                    chunks.append(b[i:i + size])
                cur = ""
            else:
                cur = b
    if cur:
        chunks.append(cur)
    if overlap > 0 and len(chunks) > 1:
        out = [chunks[0]]
        for c in chunks[1:]:
            tail = out[-1][-overlap:]
            boundary = tail.rfind(" ")
            prefix = tail[boundary + 1:] if boundary > 0 else tail
            out.append((prefix + " " + c).strip())
        return out
    return chunks


def chunk_record(rec, size_tokens: int = 400,
                 overlap_tokens: int = 60) -> list[dict]:
    """Split one KnowledgeRecord into provenance-carrying chunks."""
    chunks = []
    for i, text in enumerate(chunk_text(rec.content, size_tokens,
                                        overlap_tokens)):
        chunks.append({
            "id": f"{rec.id}-c{i}",
            "source_url": rec.source_url,
            "page_title": rec.page_title,
            "project": rec.project,
            "category": rec.category,
            "content": text,
            "language": rec.language,
            "fetched_at": rec.fetched_at,
            "verified_at": rec.verified_at,
            "data_version": rec.data_version,
        })
    return chunks
