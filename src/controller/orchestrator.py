#!/usr/bin/env python3
"""
Controller / Orchestrator (Step 7)

Deterministic per-query flow:
1) Init trace & timings
2) Retrieve: top-k chunks from retriever (fallback to cache)
3) Decision: call Groq (decision_v1) -> strict JSON; retry once if parsing fails
4) If ANSWER_FROM_KB: call Groq (final_v1) to produce final JSON
5) If CALL_TOOL: validate tool_input, call FastAPI actor, record latency
6) Post-tool finalization: call Groq (final_v1) with tool response
7) Save full trace to logs/query_<uuid>.json and print final JSON

Run:
  python src/controller/orchestrator.py --query "What is the return policy?" --top-k 4
"""

import os
import sys
import json
import time
import uuid
import logging
import argparse
import csv
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

# Make sibling packages importable when run as a script
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR / "agent") not in sys.path:
    sys.path.insert(0, str(SRC_DIR / "agent"))
if str(SRC_DIR / "retriever") not in sys.path:
    sys.path.insert(0, str(SRC_DIR / "retriever"))

from groq_client import GroqClient  # type: ignore

# Setup logging directories
LOGS_DIR = PROJECT_ROOT / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)
ORCH_LOGS_DIR = LOGS_DIR / "orchestrator"
ORCH_LOGS_DIR.mkdir(exist_ok=True)
REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_DIR.mkdir(exist_ok=True)

# Configure logger
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOGS_DIR / "orchestrator.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("orchestrator")

# Metrics CSV header
METRICS_CSV = REPORTS_DIR / "evaluation.csv"
if not METRICS_CSV.exists():
    with open(METRICS_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "timestamp", "query_id", "query", "retrieval_time_ms", "llm_decision_time_ms",
            "tool_latency_ms", "llm_final_time_ms", "total_time_ms", "success", "error_type"
        ])

CACHE_FILE = PROJECT_ROOT / "cache" / "kb_chunks.json"
ACTOR_BASE = os.getenv("ACTOR_BASE", "http://127.0.0.1:8001")

# -------------------- Helpers --------------------

def _now_ms() -> int:
    return int(time.time() * 1000)


def _load_cache_topk(k: int) -> List[Dict[str, Any]]:
    if not CACHE_FILE.exists():
        return []
    try:
        chunks = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        return chunks[:k]
    except Exception:
        return []


def _format_snippets(snippets: List[Dict[str, Any]]) -> str:
    lines = []
    for i, ch in enumerate(snippets):
        source = f"{ch.get('file', ch.get('source_filename','unknown'))}#chunk{ch.get('chunk_index', ch.get('chunk_id', i))}"
        text = ch.get("text", "")
        lines.append(f"[{source}]\n{text}\n")
    return "\n".join(lines)


def _retrieve(query: str, top_k: int) -> Dict[str, Any]:
    t0 = _now_ms()
    # Try to use retriever index if available, else fallback to cache
    try:
        from index import VectorStore  # type: ignore
        store = VectorStore()
        res = store.query(query, top_k=top_k)
        dur = _now_ms() - t0
        return {"duration_ms": dur, "chunks": res.get("results", []) or res.get("chunks", [])}
    except Exception:
        snippets = _load_cache_topk(top_k)
        dur = _now_ms() - t0
        return {"duration_ms": dur, "chunks": snippets}


def _decide(client: GroqClient, user_query: str, snippets: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Call LLM decision with 1 retry on malformed JSON. If confidence is low, nudge the LLM to prefer CALL_TOOL."""
    kb_snippets = _format_snippets(snippets)

    # Simple confidence: average of available similarity scores
    confidence = 0.0
    scores = [s.get("score", 0.0) for s in snippets if s.get("score") is not None]
    if scores:
        confidence = sum(scores) / len(scores)

    # If low confidence, append a gentle hint to prefer tool usage
    HINT = "\n\nWhen KB confidence is low, prefer CALL_TOOL."
    attempt_payload = kb_snippets + (HINT if confidence < 0.5 else "")

    try:
        decision = client.decide(user_query=user_query, kb_snippets=attempt_payload)
        decision["_confidence"] = confidence
        return decision
    except Exception:
        # Retry once with explicit JSON instruction
        retry_payload = attempt_payload + "\n\nReturn ONLY valid JSON."
        decision = client.decide(user_query=user_query, kb_snippets=retry_payload)
        decision["_confidence"] = confidence
        return decision


def _call_actor(tool: str, tool_input: Dict[str, Any], timeout: float = 3.0) -> Dict[str, Any]:
    """Call actor endpoint with 1 retry and a timeout. Return structured error on failure."""
    params = {}
    for key in ("sku", "item_id", "item_name"):
        if key in tool_input and tool_input[key] is not None:
            params[key] = str(tool_input[key])

    if tool == "price_api":
        endpoint = f"{ACTOR_BASE}/price"
    elif tool == "availability_api":
        endpoint = f"{ACTOR_BASE}/availability"
    else:
        return {"error": f"Unknown tool '{tool}'", "_http_status": 400}

    last_err = None
    for attempt in range(2):  # initial + 1 retry
        t0 = _now_ms()
        try:
            r = requests.get(endpoint, params=params, timeout=timeout)
            dur = _now_ms() - t0
            if 200 <= r.status_code < 300:
                out = r.json()
                out["_http_status"] = r.status_code
                out["_latency_ms"] = dur
                out["_attempts"] = attempt + 1
                return out
            last_err = f"http_{r.status_code}"
        except requests.Timeout:
            last_err = "timeout"
        except Exception as e:
            last_err = str(e)

    return {"error": f"actor_failed:{last_err}", "_http_status": 500}


def _finalize(client: GroqClient, user_query: str, snippets: List[Dict[str, Any]], tool_resp: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    kb_context = _format_snippets(snippets)
    tool_resp_str = json.dumps(tool_resp, ensure_ascii=False) if tool_resp else ""
    return client.finalize(user_query=user_query, kb_context=kb_context, tool_response=tool_resp_str)


def save_trace(trace: Dict[str, Any]) -> Path:
    """Save trace to logs/orchestrator/query_<uuid>.json (simple write)."""
    qid = trace.get("id") or str(uuid.uuid4())
    out_path = ORCH_LOGS_DIR / f"query_{qid}.json"
    ORCH_LOGS_DIR.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path

# -------------------- Orchestrate --------------------

def _record_metrics(query_id: str, query: str, metrics: Dict[str, Any], success: bool = True, error_type: str = ""):
    """Record metrics to CSV for analysis."""
    row = {
        "timestamp": datetime.utcnow().isoformat(),
        "query_id": query_id,
        "query": query[:200],  # Truncate long queries
        "retrieval_time_ms": metrics.get("retrieval_time_ms", 0),
        "llm_decision_time_ms": metrics.get("llm_decision_time_ms", 0),
        "tool_latency_ms": metrics.get("tool_latency_ms", 0),
        "llm_final_time_ms": metrics.get("llm_final_time_ms", 0),
        "total_time_ms": metrics.get("total_time_ms", 0),
        "success": success,
        "error_type": error_type
    }
    
    # Append to CSV
    with open(METRICS_CSV, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        writer.writerow(row)


def run(query: str, top_k: int = 4) -> Dict[str, Any]:
    """Main entry point for the orchestrator."""
    start_time = _now_ms()
    metrics = {
        "retrieval_time_ms": 0,
        "llm_decision_time_ms": 0,
        "tool_latency_ms": 0,
        "llm_final_time_ms": 0,
        "total_time_ms": 0
    }
    
    client = GroqClient()
    qid = str(uuid.uuid4())
    trace: Dict[str, Any] = {
        "id": qid,
        "ts": start_time,
        "query": query,
        "steps": [],
        "metrics": metrics
    }

    # Retrieve
    try:
        t0 = _now_ms()
        r1 = _retrieve(query, top_k)
        metrics["retrieval_time_ms"] = _now_ms() - t0
        
        trace["steps"].append({
            "step": "retrieve",
            "duration_ms": metrics["retrieval_time_ms"],
            "chunks_count": len(r1["chunks"]),
            "chunks": [{"source": c.get("source", ""), "score": c.get("score", 0)} for c in r1["chunks"][:5]]
        })
    except Exception as e:
        error_msg = f"Retrieval failed: {str(e)}"
        logger.error(error_msg, exc_info=True)
        trace["error"] = error_msg
        metrics["total_time_ms"] = _now_ms() - start_time
        _record_metrics(qid, query, metrics, success=False, error_type="retrieval_error")
        return {"error": "Failed to retrieve information", "trace": trace}

    # Decision
    try:
        t0 = _now_ms()
        decision = _decide(client, query, r1["chunks"])
        metrics["llm_decision_time_ms"] = _now_ms() - t0
        
        trace["steps"].append({
            "step": "llm_decision",
            "duration_ms": metrics["llm_decision_time_ms"],
            "decision": decision,
        })
    except Exception as e:
        error_msg = f"Decision step failed: {str(e)}"
        logger.error(error_msg, exc_info=True)
        trace["error"] = error_msg
        metrics["total_time_ms"] = _now_ms() - start_time
        _record_metrics(qid, query, metrics, success=False, error_type="decision_error")
        return {"error": "Failed to process your request", "trace": trace}

    action = decision.get("action")

    if action == "ANSWER_FROM_KB":
        try:
            t0 = _now_ms()
            final = _finalize(client, query, r1["chunks"], tool_resp=None)
            metrics["llm_final_time_ms"] = _now_ms() - t0
            
            trace["steps"].append({
                "step": "llm_final",
                "duration_ms": metrics["llm_final_time_ms"],
            })
            trace["final"] = final
            
            # Update total time and record metrics
            metrics["total_time_ms"] = _now_ms() - start_time
            _record_metrics(qid, query, metrics, success=True)
            
            # Save full trace
            save_path = save_trace(trace)
            logger.info(f"Saved trace to {save_path}")
            return final
            
        except Exception as e:
            error_msg = f"Finalization failed: {str(e)}"
            logger.error(error_msg, exc_info=True)
            trace["error"] = error_msg
            metrics["total_time_ms"] = _now_ms() - start_time
            _record_metrics(qid, query, metrics, success=False, error_type="finalization_error")
            return {"error": "Failed to generate response", "trace": trace}

    elif action == "CALL_TOOL":
        tool = decision.get("tool")
        tool_input = decision.get("tool_input") or {}
        
        # Validate tool
        if tool not in ("price_api", "availability_api"):
            t0 = _now_ms()
            final = _finalize(client, query, r1["chunks"], tool_resp={"error": f"Unknown tool: {tool}"})
            metrics["llm_final_time_ms"] = _now_ms() - t0
            trace["steps"].extend([
                {"step": "tool_call", "details": f"Unknown tool: {tool}"},
                {"step": "llm_final", "duration_ms": metrics["llm_final_time_ms"]}
            ])
            trace["final"] = final
            metrics["total_time_ms"] = _now_ms() - start_time
            _record_metrics(qid, query, metrics, success=True, error_type="unknown_tool")
            save_path = save_trace(trace)
            logger.info(f"Saved trace to {save_path}")
            return final

        # Call tool with error handling
        try:
            t0 = _now_ms()
            tool_resp = _call_actor(tool, tool_input, timeout=3.0)
            metrics["tool_latency_ms"] = _now_ms() - t0
            
            trace["steps"].append({
                "step": "tool_call",
                "duration_ms": metrics["tool_latency_ms"],
                "tool": tool,
                "tool_input": tool_input,
                "tool_response": tool_resp,
            })
            
            # If tool call failed, add error to context but continue
            tool_error = tool_resp.get("error") if isinstance(tool_resp, dict) else None
            
            # Finalize with tool response
            t0 = _now_ms()
            final = _finalize(
                client, 
                query, 
                r1["chunks"], 
                tool_resp={"response": tool_resp, "error": tool_error} if tool_error else tool_resp
            )
            metrics["llm_final_time_ms"] = _now_ms() - t0
            
            trace["steps"].append({
                "step": "llm_final",
                "duration_ms": metrics["llm_final_time_ms"],
            })
            trace["final"] = final
            
            # Update metrics and save
            metrics["total_time_ms"] = _now_ms() - start_time
            _record_metrics(qid, query, metrics, success=not bool(tool_error), error_type=("tool_error" if tool_error else ""))
            
            save_path = save_trace(trace)
            logger.info(f"Saved trace to {save_path}")
            return final
            
        except Exception as e:
            error_msg = f"Tool call failed: {str(e)}"
            logger.error(error_msg, exc_info=True)
            trace["error"] = error_msg
            metrics["total_time_ms"] = _now_ms() - start_time
            _record_metrics(qid, query, metrics, success=False, error_type="tool_execution_error")
            
            # Try to recover with just KB context
            try:
                final = _finalize(
                    client,
                    query,
                    r1["chunks"],
                    tool_resp={"error": f"Service unavailable: {str(e)[:200]}"}
                )
                trace["final"] = final
                save_path = save_trace(trace)
                logger.info(f"Saved error trace to {save_path}")
                return final
            except Exception as final_error:
                logger.error(f"Final recovery failed: {final_error}")
                return {"error": "Service unavailable", "trace": trace}

    else:
        # Unknown action -> fallback to KB-only finalize
        t_final = _now_ms()
        final = _finalize(client, query, r1["chunks"], tool_resp={"error": "Unknown action"})
        trace["steps"].append({
            "step": "llm_final",
            "duration_ms": _now_ms() - t_final,
        })
        trace["final"] = final
        save_path = save_trace(trace)
        logger.info(f"Saved trace to {save_path}")
        return final


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", required=True)
    ap.add_argument("--top-k", type=int, default=4)
    args = ap.parse_args()
    out = run(args.query, args.top_k)
    print(json.dumps(out, ensure_ascii=False, indent=2))
