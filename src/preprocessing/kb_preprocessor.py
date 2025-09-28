#!/usr/bin/env python3
"""
KB Preprocessor
- Reads all .txt and .csv files in data/kb_docs/
- Produces retriever-ready chunks with metadata
- Saves cache JSON to cache/kb_chunks_<timestamp>.json
Usage:
    python src/preprocessing/kb_preprocessor.py
"""

import os
import re
import json
from pathlib import Path
from datetime import datetime
from typing import List, Dict
import pandas as pd

# ---------- CONFIG ----------
KB_DIR = Path("data/kb_docs")
CACHE_DIR = Path("cache")
CACHE_DIR.mkdir(exist_ok=True)
CHUNK_SIZE_WORDS = 300      # words per chunk (adjustable)
CHUNK_OVERLAP_WORDS = 50    # overlap between chunks
MIN_WORDS_TO_CHUNK = 40     # paragraphs smaller than this will be grouped
# ----------------------------

def normalize_text(s: str) -> str:
    """Normalize newlines and spaces and strip BOM if present."""
    if not s:
        return ""
    # Remove BOM
    s = s.lstrip("\ufeff")
    # Normalize line endings
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    # Replace multiple spaces/newlines with single, but keep paragraph breaks
    # First, compress multiple blank lines to two newlines (paragraph separator)
    s = re.sub(r"\n\s*\n+", "\n\n", s)
    # Then replace horizontal whitespace sequences with single space
    s = re.sub(r"[ \t]+", " ", s)
    return s.strip()

def split_paragraphs(text: str) -> List[str]:
    """Split text into paragraphs by blank lines."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    return paragraphs

def word_chunks_from_long_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    """Split long text by words with overlap."""
    words = text.split()
    if not words:
        return []
    chunks = []
    i = 0
    while i < len(words):
        chunk_words = words[i:i + chunk_size]
        chunks.append(" ".join(chunk_words))
        if i + chunk_size >= len(words):
            break
        i += chunk_size - overlap
    return chunks

def chunk_paragraphs(paragraphs: List[str], chunk_size: int, overlap: int) -> List[str]:
    """
    Combine paragraphs into chunks:
    - group short consecutive paragraphs until we reach chunk_size
    - if a paragraph exceeds chunk_size, split it by words
    """
    chunks = []
    buffer = []
    buffer_words = 0

    for para in paragraphs:
        para_words = len(para.split())
        # If paragraph itself is huge, flush buffer and split the paragraph
        if para_words >= chunk_size:
            if buffer:
                chunks.append(" ".join(buffer).strip())
                buffer = []
                buffer_words = 0
            # split the long paragraph into word-based chunks
            chunks.extend(word_chunks_from_long_text(para, chunk_size, overlap))
            continue

        # If adding paragraph would exceed chunk_size, flush buffer
        if buffer_words + para_words > chunk_size:
            if buffer:
                chunks.append(" ".join(buffer).strip())
            buffer = [para]
            buffer_words = para_words
        else:
            buffer.append(para)
            buffer_words += para_words

    # flush leftover buffer
    if buffer:
        chunks.append(" ".join(buffer).strip())

    return chunks

def process_txt_file(filepath: Path, chunk_size: int, overlap: int) -> List[Dict]:
    text = ""
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            text = f.read()
    except Exception as e:
        # fallback: try latin-1
        try:
            with open(filepath, "r", encoding="latin-1") as f:
                text = f.read()
        except Exception as e2:
            print(f"  ❌ Failed to read {filepath.name}: {e} / {e2}")
            return []

    text = normalize_text(text)
    if not text:
        print(f"  ⚠️ {filepath.name} is empty after normalization.")
        return []

    paragraphs = split_paragraphs(text)
    if not paragraphs:
        # fallback: split by sentences/lines if paragraph split didn't find anything
        paragraphs = [line.strip() for line in text.splitlines() if line.strip()]

    chunks_text = chunk_paragraphs(paragraphs, chunk_size, overlap)
    result = []
    for idx, chunk in enumerate(chunks_text):
        word_count = len(chunk.split())
        result.append({
            "chunk_id": f"{filepath.stem}__{idx}",
            "file": filepath.name,
            "chunk_index": idx,
            "text": chunk,
            "word_count": word_count
        })
    return result

def process_csv_file(filepath: Path) -> List[Dict]:
    # Each row becomes a chunk: "col1: val1 | col2: val2"
    try:
        df = pd.read_csv(filepath, delimiter=",")
    except Exception as e:
        print(f"  ❌ Pandas could not parse {filepath.name}: {e}. Trying fallback read.")
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                raw = f.read()
            # fallback: return raw text as single chunk
            return [{
                "chunk_id": f"{filepath.stem}__0",
                "file": filepath.name,
                "chunk_index": 0,
                "text": normalize_text(raw),
                "word_count": len(raw.split())
            }]
        except Exception as e2:
            print(f"  ❌ Fallback also failed for {filepath.name}: {e2}")
            return []

    chunks = []
    for i, row in df.iterrows():
        parts = []
        for col in df.columns:
            val = row[col]
            parts.append(f"{col}: {val}")
        text = " | ".join(parts)
        chunks.append({
            "chunk_id": f"{filepath.stem}__{i}",
            "file": filepath.name,
            "chunk_index": int(i),
            "text": normalize_text(text),
            "word_count": len(str(text).split())
        })
    return chunks

def build_chunks(kb_dir: Path, chunk_size: int, overlap: int):
    kb_files = sorted([p for p in kb_dir.iterdir() if p.is_file() and not p.name.startswith(".")])
    all_chunks = []
    stats = {}

    print(f"Found {len(kb_files)} files in {kb_dir.resolve()}")

    for file in kb_files:
        name = file.name
        ext = file.suffix.lower()
        print(f"Processing: {name}")
        file_chunks = []
        if ext in [".txt", ".md"]:
            file_chunks = process_txt_file(file, chunk_size, overlap)
        elif ext == ".csv":
            file_chunks = process_csv_file(file)
        else:
            print(f"  ⚠️ Skipping unsupported file type: {name}")
            continue

        all_chunks.extend(file_chunks)
        stats[name] = len(file_chunks)
        print(f"  -> created {len(file_chunks)} chunk(s) from {name}")

    # Summary
    total = len(all_chunks)
    print(f"\nCreated {total} total chunk(s). Per-file breakdown:")
    for k, v in stats.items():
        print(f"  {k}: {v}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    # Always overwrite fixed filename for downstream simplicity
    out_file = CACHE_DIR / "kb_chunks.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    print(f"\nSaved {total} chunks to: {out_file}")
    # Also write a timestamped preview for inspection
    preview = CACHE_DIR / f"kb_chunks_preview_{timestamp}.txt"
    with open(preview, "w", encoding="utf-8") as pf:
        for c in all_chunks[:10]:
            pf.write(f"--- {c['chunk_id']} ({c['file']}) words={c['word_count']}\n")
            pf.write(c['text'][:1000].replace("\n", " ") + "\n\n")
    print(f"Preview (first 10 chunks) saved to: {preview}")

    return out_file

if __name__ == "__main__":
    if not KB_DIR.exists():
        print(f"ERROR: KB_DIR {KB_DIR} does not exist. Create the folder and add .txt/.csv files.")
        raise SystemExit(1)
    out = build_chunks(KB_DIR, CHUNK_SIZE_WORDS, CHUNK_OVERLAP_WORDS)
