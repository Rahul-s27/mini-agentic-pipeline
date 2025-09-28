#!/usr/bin/env python3
"""
Run test queries against the orchestrator and produce evaluation CSV.

Columns:
query, expected_action, actual_action, total_time_ms, tool_latency_ms, retrieval_time_ms,
final_answer, quality_score, notes

Usage:
  python src/tests/run_tests.py
"""

import json
import csv
import sys
from pathlib import Path
from typing import Dict, Any, List
import time

# Ensure orchestrator is importable
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from controller.orchestrator import run as run_orchestrator  # type: ignore

REPORTS_CSV = PROJECT_ROOT / "reports" / "evaluation.csv"
TESTS_FILE = PROJECT_ROOT / "src" / "tests" / "test_queries.json"
TRACE_DIR = PROJECT_ROOT / "logs" / "orchestrator"


def _list_traces() -> List[Path]:
    if not TRACE_DIR.exists():
        return []
    return sorted([p for p in TRACE_DIR.glob("query_*.json") if p.is_file()], key=lambda p: p.stat().st_mtime)


def main():
    tests = json.loads(TESTS_FILE.read_text(encoding="utf-8"))

    # Append header if file does not exist or is empty
    write_header = (not REPORTS_CSV.exists()) or (REPORTS_CSV.stat().st_size == 0)

    with open(REPORTS_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow([
                "query", "expected_action", "actual_action", "total_time_ms", "tool_latency_ms",
                "retrieval_time_ms", "final_answer", "quality_score", "notes"
            ])

        # Simple manual scoring placeholders; user can edit later
        for t in tests:
            query = t["query"]
            expected = t.get("expected_action", "")

            # Snapshot trace list before run
            before = set(_list_traces())

            result: Dict[str, Any] = run_orchestrator(query, top_k=4)

            # Wait a moment for file write to complete
            time.sleep(0.1)
            after = _list_traces()
            new_files = [p for p in after if p not in before]

            # Defaults
            actual_action = "ANSWER_FROM_KB"
            tool_latency = 0
            retrieval_time = 0
            total_time = 0
            final_answer = result.get("final_answer") or result.get("answer") or ""

            # If a new trace file exists, parse it for details
            trace_path = new_files[-1] if new_files else (after[-1] if after else None)
            if trace_path and trace_path.exists():
                try:
                    trace = json.loads(trace_path.read_text(encoding="utf-8"))
                    # Steps and metrics
                    for step in trace.get("steps", []):
                        if step.get("step") == "tool_call":
                            actual_action = "CALL_TOOL"
                            tool_latency = step.get("duration_ms", tool_latency)
                        elif step.get("step") == "retrieve":
                            retrieval_time = step.get("duration_ms", retrieval_time)
                    metrics = trace.get("metrics", {})
                    total_time = metrics.get("total_time_ms", total_time)
                    # Final answer may be embedded
                    final_answer = trace.get("final", {}).get("final_answer", final_answer)
                except Exception:
                    pass

            # Manual quality scoring placeholders
            quality_score = 0
            notes = ""

            writer.writerow([
                query, expected, actual_action, total_time, tool_latency,
                retrieval_time, final_answer, quality_score, notes
            ])

    # Summary stats: average tool latency and decision distribution
    # We read the CSV again for a quick summary print
    calls = 0
    tool_calls = 0
    tool_latency_sum = 0
    with open(REPORTS_CSV, "r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            # skip header-like lines if repeated
            if not row.get("query"):
                continue
            calls += 1
            if row.get("actual_action") == "CALL_TOOL":
                tool_calls += 1
                try:
                    tool_latency_sum += int(row.get("tool_latency_ms") or 0)
                except Exception:
                    pass

    avg_tool_latency = (tool_latency_sum / tool_calls) if tool_calls else 0
    print(f"Total tests: {calls} | CALL_TOOL: {tool_calls} | ANSWER_FROM_KB: {calls - tool_calls} | Avg tool latency: {avg_tool_latency:.2f} ms")


if __name__ == "__main__":
    main()
