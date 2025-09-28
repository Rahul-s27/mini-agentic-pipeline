#!/usr/bin/env python3
"""
Agent CLI (Thin Wrapper)

A lightweight interface that delegates to the orchestrator.
For advanced usage, use orchestrator.py directly.

Run:
  python src/agent/agent.py --query "What is the return policy?"
"""

import sys
import json
import argparse
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# Import orchestrator after path setup
from controller.orchestrator import run as run_orchestrator


def main():
    ap = argparse.ArgumentParser(description="Agent CLI - Query the knowledge base")
    ap.add_argument("--query", required=True, help="User query string")
    ap.add_argument("--top-k", type=int, default=4, help="Number of KB chunks to retrieve")
    args = ap.parse_args()
    
    # Delegate to orchestrator
    result = run_orchestrator(args.query, args.top_k)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
