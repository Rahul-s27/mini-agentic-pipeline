#!/usr/bin/env python3
"""
FastAPI Actor - Product Catalog Service (Step 5)

- Loads catalog from data/products.csv at startup
- Endpoints:
  - GET /price?item_name=<name>
  - GET /availability?item_name=<name>
  - GET /product_info?item_name=<name>
  - GET /search?query=<query>
- Behavior:
  - Exact match on name or sku first (case-insensitive)
  - Else case-insensitive substring/fuzzy match
  - If not found -> {found:false, message:"Item not in catalog"}
- Logging:
  - Logs endpoint, params, response time, and response body to logs/actor.log
  - Returns latency_ms in each response
"""

import os
import time
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from difflib import SequenceMatcher

import pandas as pd
from fastapi import FastAPI, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# Paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "products.csv"
LOGS_DIR = PROJECT_ROOT / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOGS_DIR / "actor.log"

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler()
    ],
)
logger = logging.getLogger("actor")

app = FastAPI(title="Product Catalog Actor", version="1.0.0")

# In-memory catalog
catalog: List[Dict] = []

# ---------- Utilities ----------

def _normalize(s: Optional[str]) -> str:
    return (s or "").strip().lower()


def _score(a: str, b: str) -> float:
    """Fuzzy similarity score in [0,1]."""
    return SequenceMatcher(None, a, b).ratio()


def _find_best_match(item_name: str) -> Optional[Dict]:
    """Find best matching product by exact name/sku/id, then substring, then fuzzy."""
    if not catalog:
        return None

    q = _normalize(item_name)

    # 1) Exact match by name, sku, or id/product_id
    for row in catalog:
        name_eq = _normalize(str(row.get("name", ""))) == q
        sku_eq = _normalize(str(row.get("sku", ""))) == q
        # Allow lookup by id (string compare)
        id_val = row.get("id") if row.get("id") is not None else row.get("product_id")
        id_eq = _normalize(str(id_val)) == q if id_val is not None else False
        if name_eq or sku_eq or id_eq:
            return row

    # 2) Case-insensitive substring on name (and also category as a bonus)
    substring_hits = [
        row for row in catalog if q and (
            q in _normalize(str(row.get("name", ""))) or
            q in _normalize(str(row.get("category", "")))
        )
    ]
    if substring_hits:
        return substring_hits[0]

    # 3) Fuzzy match on name
    best_row = None
    best_score = 0.0
    for row in catalog:
        s = _score(q, _normalize(str(row.get("name", ""))))
        if s > best_score:
            best_score = s
            best_row = row
    if best_row and best_score >= 0.65:  # reasonable threshold
        return best_row

    return None


def _safe_float(v) -> Optional[float]:
    try:
        return float(v)
    except Exception:
        return None


# ---------- Models ----------
class PriceResponse(BaseModel):
    item: str
    sku: Optional[str]
    price: Optional[float]
    currency: Optional[str] = "USD"
    stock: Optional[int]
    found: bool
    latency_ms: int


class AvailabilityResponse(BaseModel):
    item: str
    stock: Optional[int]
    available: bool
    found: bool
    latency_ms: int


class ProductInfoResponse(BaseModel):
    item: str
    sku: Optional[str]
    price: Optional[float]
    currency: Optional[str] = "USD"
    stock: Optional[int]
    description: Optional[str]
    warranty_months: Optional[int]
    found: bool
    latency_ms: int


class SearchResponse(BaseModel):
    query: str
    results: List[Dict]
    count: int
    latency_ms: int


# ---------- Startup ----------
@app.on_event("startup")
def load_catalog() -> None:
    global catalog
    start = time.perf_counter()
    if not DATA_PATH.exists():
        logger.warning(f"products.csv not found at {DATA_PATH}. Actor will start with empty catalog.")
        catalog = []
        return

    try:
        df = pd.read_csv(DATA_PATH)
    except Exception as e:
        logger.error(f"Failed to load products.csv: {e}")
        catalog = []
        return

    # Normalize expected columns; tolerate alternative header names
    rename_map = {
        "product_id": "id",
        "product_name": "name",
    }
    df = df.rename(columns=rename_map)

    # Ensure present columns with defaults
    for col, default in [
        ("id", None),
        ("sku", None),
        ("name", None),
        ("category", None),
        ("price", None),
        ("currency", "USD"),
        ("stock", 0),
        ("description", None),
        ("warranty_months", None),
    ]:
        if col not in df.columns:
            df[col] = default

    records = df.to_dict(orient="records")
    catalog = records
    dur_ms = int((time.perf_counter() - start) * 1000)
    logger.info(f"Loaded {len(catalog)} products from {DATA_PATH} in {dur_ms} ms")


# ---------- Endpoint Helpers ----------

def log_and_respond(endpoint: str, params: Dict, start_time: float, payload: Dict, status: int = 200) -> JSONResponse:
    latency_ms = int((time.perf_counter() - start_time) * 1000)
    body = {**payload, "latency_ms": latency_ms}
    # Truncate log body to avoid huge entries
    log_body = body if len(json.dumps(body)) < 4000 else {k: v for k, v in body.items() if k != "results"}
    logger.info(json.dumps({
        "endpoint": endpoint,
        "params": params,
        "latency_ms": latency_ms,
        "response": log_body,
    }, ensure_ascii=False))
    return JSONResponse(content=body, status_code=status)


def _validate_qparam(val: Optional[str]) -> Optional[str]:
    if not val or not val.strip():
        return None
    if len(val) > 200:
        return None
    return val.strip()


# ---------- Endpoints ----------
@app.get("/price", response_model=PriceResponse)
def get_price(
    item_name: Optional[str] = Query(None, description="Product name"),
    sku: Optional[str] = Query(None, description="Product SKU"),
    item_id: Optional[str] = Query(None, description="Product ID")
):
    t0 = time.perf_counter()
    # Prefer SKU, then ID, then name
    q = _validate_qparam(sku) or _validate_qparam(item_id) or _validate_qparam(item_name)
    if not q:
        return log_and_respond("/price", {"item_name": item_name, "sku": sku, "item_id": item_id}, t0, {"found": False, "message": "Provide item_name or sku or item_id"}, status=400)

    row = _find_best_match(q)
    if not row:
        return log_and_respond("/price", {"item_name": item_name, "sku": sku, "item_id": item_id}, t0, {"found": False, "message": "Item not in catalog"}, status=404)

    payload = {
        "item": row.get("name"),
        "sku": row.get("sku"),
        "price": _safe_float(row.get("price")),
        "currency": row.get("currency") or "USD",
        "stock": int(row.get("stock")) if pd.notna(row.get("stock")) else None,
        "found": True,
    }
    return log_and_respond("/price", {"item_name": item_name, "sku": sku, "item_id": item_id}, t0, payload)


@app.get("/availability", response_model=AvailabilityResponse)
def get_availability(
    item_name: Optional[str] = Query(None, description="Product name"),
    sku: Optional[str] = Query(None, description="Product SKU"),
    item_id: Optional[str] = Query(None, description="Product ID")
):
    t0 = time.perf_counter()
    q = _validate_qparam(sku) or _validate_qparam(item_id) or _validate_qparam(item_name)
    if not q:
        return log_and_respond("/availability", {"item_name": item_name, "sku": sku, "item_id": item_id}, t0, {"found": False, "message": "Provide item_name or sku or item_id"}, status=400)

    row = _find_best_match(q)
    if not row:
        return log_and_respond("/availability", {"item_name": item_name, "sku": sku, "item_id": item_id}, t0, {"found": False, "message": "Item not in catalog"}, status=404)

    stock_val = int(row.get("stock")) if pd.notna(row.get("stock")) else 0
    payload = {
        "item": row.get("name"),
        "stock": stock_val,
        "available": stock_val > 0,
        "found": True,
    }
    return log_and_respond("/availability", {"item_name": item_name, "sku": sku, "item_id": item_id}, t0, payload)


@app.get("/product_info", response_model=ProductInfoResponse)
def get_product_info(
    item_name: Optional[str] = Query(None, description="Product name"),
    sku: Optional[str] = Query(None, description="Product SKU"),
    item_id: Optional[str] = Query(None, description="Product ID")
):
    t0 = time.perf_counter()
    q = _validate_qparam(sku) or _validate_qparam(item_id) or _validate_qparam(item_name)
    if not q:
        return log_and_respond("/product_info", {"item_name": item_name, "sku": sku, "item_id": item_id}, t0, {"found": False, "message": "Provide item_name or sku or item_id"}, status=400)

    row = _find_best_match(q)
    if not row:
        return log_and_respond("/product_info", {"item_name": item_name, "sku": sku, "item_id": item_id}, t0, {"found": False, "message": "Item not in catalog"}, status=404)

    payload = {
        "item": row.get("name"),
        "sku": row.get("sku"),
        "price": _safe_float(row.get("price")),
        "currency": row.get("currency") or "USD",
        "stock": int(row.get("stock")) if pd.notna(row.get("stock")) else None,
        "description": row.get("description"),
        "warranty_months": int(row.get("warranty_months")) if pd.notna(row.get("warranty_months")) else None,
        "found": True,
    }
    return log_and_respond("/product_info", {"item_name": item_name, "sku": sku, "item_id": item_id}, t0, payload)


@app.get("/search", response_model=SearchResponse)
def search(query: Optional[str] = Query(None, description="Search string (name/category substring or fuzzy)")):
    t0 = time.perf_counter()
    q = validate_name_param(query)
    if not q:
        return log_and_respond("/search", {"query": query}, t0, {"results": [], "count": 0}, status=400)

    # Prioritize substring matches; then add top fuzzy matches
    qn = _normalize(q)
    subs = [row for row in catalog if qn in _normalize(str(row.get("name", "")))]

    # Collect additional fuzzy results up to a limit
    scored = []
    for row in catalog:
        s = _score(qn, _normalize(str(row.get("name", ""))))
        if s >= 0.65:
            scored.append((s, row))
    scored.sort(key=lambda x: x[0], reverse=True)

    # Merge unique results preserving order
    seen = set()
    merged: List[Dict] = []
    for row in subs + [r for _, r in scored]:
        key = (row.get("sku"), row.get("name"))
        if key in seen:
            continue
        seen.add(key)
        merged.append({
            "name": row.get("name"),
            "sku": row.get("sku"),
            "price": _safe_float(row.get("price")),
            "currency": row.get("currency") or "USD",
            "stock": int(row.get("stock")) if pd.notna(row.get("stock")) else None,
            "category": row.get("category"),
        })

    payload = {"query": q, "results": merged[:25], "count": len(merged[:25])}
    return log_and_respond("/search", {"query": query}, t0, payload)


# Convenience endpoints
@app.get("/")
def root():
    return {
        "service": "Product Catalog Actor",
        "version": "1.0.0",
        "endpoints": {
            "/price": "?item_name=<name>|&sku=<sku>|&item_id=<id>",
            "/availability": "?item_name=<name>|&sku=<sku>|&item_id=<id>",
            "/product_info": "?item_name=<name>|&sku=<sku>|&item_id=<id>",
            "/search": "?query=<search string>"
        }
    }


# Run with: uvicorn src.actor.app:app --reload --port 8001
