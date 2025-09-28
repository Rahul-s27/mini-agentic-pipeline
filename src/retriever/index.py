#!/usr/bin/env python3
"""
Step 4 - ChromaDB Vectorstore Index Builder and Retriever

Simple implementation:
- Load chunks from preprocessing cache
- Embed with OpenAI text-embedding-3-small (or Groq)
- Store in ChromaDB (persists to data/vectorstore/)
- Query with top_k=4 default
"""

import os
import json
import hashlib
from pathlib import Path
from typing import List, Dict, Any

import chromadb
from chromadb.config import Settings
from chromadb.errors import NotFoundError
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()


class VectorStore:
    """ChromaDB vectorstore for embeddings and retrieval."""
    
    def __init__(self, vectorstore_dir: str = "data/vectorstore", collection_name: str = "kb_chunks"):
        self.vectorstore_dir = Path(vectorstore_dir)
        self.vectorstore_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        
        # Initialize ChromaDB
        self.client = chromadb.PersistentClient(
            path=str(self.vectorstore_dir),
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Get or create collection (handle first-run gracefully)
        try:
            self.collection = self.client.get_collection(name=collection_name)
        except NotFoundError:
            self.collection = self.client.create_collection(name=collection_name)
        
        # Initialize local sentence-transformers embedder (no API keys needed)
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
    
    def _generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings using a local sentence-transformers model."""
        # Normalize embeddings to improve cosine similarity
        vectors = self.embedder.encode(texts, normalize_embeddings=True)
        return vectors.tolist()
    
    def build_index(self, cache_file: str = "cache/kb_chunks.json") -> int:
        """Build index from cached chunks."""
        cache_path = Path(cache_file)
        if not cache_path.exists():
            raise FileNotFoundError(f"Cache file not found: {cache_path}")
        
        with open(cache_path, 'r', encoding='utf-8') as f:
            chunks = json.load(f)
        
        if not chunks:
            return 0
        
        print(f"Building index from {len(chunks)} chunks...")
        
        # Process in batches
        batch_size = 100
        total_added = 0
        
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            
            # Normalize schema differences from preprocessor
            normalized = []
            for ch in batch:
                text = ch.get('text', '')
                if not text:
                    continue
                source = ch.get('source_filename') or ch.get('file') or ''
                cid = ch.get('chunk_id')
                # chunk_id may be int or string; fallback to chunk_index
                if cid is None:
                    cid = ch.get('chunk_index')
                # Ensure string chunk id
                cid_str = str(cid) if cid is not None else ''
                # Prefer existing content_hash if present
                content_hash = ch.get('content_hash')
                if not content_hash:
                    content_hash = hashlib.md5(f"{source}|{cid_str}|{text}".encode('utf-8')).hexdigest()
                # Build metadata excluding large text
                meta = {
                    'source_filename': source,
                    'chunk_id': cid_str,
                }
                # Include any other fields except text to aid debugging
                for k, v in ch.items():
                    if k != 'text' and k not in meta:
                        meta[k] = v
                normalized.append({'text': text, 'meta': meta, 'id': content_hash})

            if not normalized:
                continue

            texts = [n['text'] for n in normalized]
            metadatas = [n['meta'] for n in normalized]
            ids = [n['id'] for n in normalized]
            embeddings = self._generate_embeddings(texts)
            
            # Add to ChromaDB
            self.collection.add(
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas,
                ids=ids
            )
            
            total_added += len(texts)
            print(f"Added batch {i//batch_size + 1}: {len(texts)} chunks")
        
        print(f"Successfully indexed {total_added} chunks")
        return total_added
    
    def query(self, query_text: str, top_k: int = 4) -> Dict[str, Any]:
        """Query the vectorstore."""
        # Generate query embedding
        query_embedding = self._generate_embeddings([query_text])[0]
        
        # Query ChromaDB
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=['documents', 'metadatas', 'distances']
        )
        
        # Format results
        formatted_results = []
        for i in range(len(results['documents'][0])):
            similarity_score = 1 - results['distances'][0][i]  # Convert distance to similarity
            formatted_results.append({
                'rank': i + 1,
                'similarity_score': similarity_score,
                'metadata': results['metadatas'][0][i],
                'document': results['documents'][0][i]
            })
        
        return {
            'query': query_text,
            'results': formatted_results
        }
    
    def info(self) -> Dict[str, Any]:
        """Get vectorstore info."""
        count = self.collection.count()
        return {
            'collection_name': self.collection_name,
            'total_chunks': count,
            'vectorstore_path': str(self.vectorstore_dir)
        }


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="ChromaDB Index Builder and Retriever")
    parser.add_argument("--build", action="store_true", help="Build index from cache")
    parser.add_argument("--query", type=str, help="Query the vectorstore")
    parser.add_argument("--info", action="store_true", help="Show vectorstore info")
    parser.add_argument("--cache-file", default="cache/kb_chunks_latest.json", help="Cache file")
    parser.add_argument("--top-k", type=int, default=4, help="Number of results")
    
    args = parser.parse_args()
    
    store = VectorStore()
    
    if args.build:
        count = store.build_index(args.cache_file)
        print(f"Built index with {count} chunks")
    
    elif args.query:
        results = store.query(args.query, args.top_k)
        print(f"Query: {results['query']}")
        print(f"Found {len(results['results'])} results:")
        for r in results['results']:
            print(f"\nRank {r['rank']}")
            print(f"  Similarity: {r['similarity_score']:.3f}")
            print(f"  Source: {r['metadata'].get('source_filename', '')}")
            print(f"  Text: {r['document'][:150]}...")
    
    elif args.info:
        info = store.info()
        print("Vectorstore Info:")
        for k, v in info.items():
            print(f"  {k}: {v}")
    
    else:
        print("Use --build, --query, or --info")


if __name__ == "__main__":
    main()
