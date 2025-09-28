#!/usr/bin/env python3
"""
Groq LLM client wrapper with prompt versioning
- Loads prompts from prompts/
- Calls Groq API with GROQ_API_KEY from .env
- Enforces strict JSON-only outputs for decision and final steps
"""

import os
import json
from pathlib import Path
from typing import Dict, Optional

from dotenv import load_dotenv
import requests

PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"
SYSTEM_PROMPT_V = "v1"
DECISION_PROMPT_V = "v1"
FINAL_PROMPT_V = "v1"

# Groq API configuration
GROQ_API_BASE = os.getenv("GROQ_API_BASE", "https://api.groq.com/openai/v1")
GROQ_MODEL_DECISION = os.getenv("GROQ_MODEL_DECISION", "llama-3.1-8b-instant")
GROQ_MODEL_FINAL = os.getenv("GROQ_MODEL_FINAL", "llama-3.1-8b-instant")

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

class GroqClient:
    def __init__(self):
        if not GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY not set in environment/.env")
        self.session = requests.Session()
        self.headers = {
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json",
        }

    def _load_prompt(self, name: str, version: str) -> str:
        p = PROMPTS_DIR / f"{name}_{version}.txt"
        if not p.exists():
            raise FileNotFoundError(f"Prompt not found: {p}")
        return p.read_text(encoding="utf-8")

    def _chat(self, model: str, system_prompt: str, user_prompt: str, max_tokens: int = 512) -> str:
        body = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.2,
            "max_tokens": max_tokens,
        }
        url = f"{GROQ_API_BASE}/chat/completions"
        r = self.session.post(url, headers=self.headers, data=json.dumps(body), timeout=30)
        if r.status_code >= 400:
            # Provide informative error including server message
            try:
                err_json = r.json()
                msg = err_json.get("error") or err_json
            except Exception:
                msg = r.text
            raise RuntimeError(f"Groq API error {r.status_code} at {url}: {msg}")
        data = r.json()
        return data["choices"][0]["message"]["content"].strip()

    def decide(self, user_query: str, kb_snippets: str) -> Dict:
        system_prompt = self._load_prompt("system", SYSTEM_PROMPT_V)
        decision_tmpl = self._load_prompt("decision", DECISION_PROMPT_V)
        user_prompt = decision_tmpl.replace("{{user_query}}", user_query).replace("{{kb_snippets}}", kb_snippets)
        raw = self._chat(GROQ_MODEL_DECISION, system_prompt, user_prompt, max_tokens=256)
        # Enforce pure JSON
        parsed = json.loads(raw)
        parsed["_raw"] = raw
        parsed["_prompt_versions"] = {
            "system": SYSTEM_PROMPT_V,
            "decision": DECISION_PROMPT_V,
        }
        return parsed

    def finalize(self, user_query: str, kb_context: str, tool_response: Optional[str]) -> Dict:
        system_prompt = self._load_prompt("system", SYSTEM_PROMPT_V)
        final_tmpl = self._load_prompt("final", FINAL_PROMPT_V)
        up = final_tmpl.replace("{{user_query}}", user_query).replace("{{kb_context}}", kb_context).replace("{{tool_response}}", tool_response or "")
        raw = self._chat(GROQ_MODEL_FINAL, system_prompt, up, max_tokens=512)
        parsed = json.loads(raw)
        parsed["_raw"] = raw
        parsed["_prompt_versions"] = {
            "system": SYSTEM_PROMPT_V,
            "final": FINAL_PROMPT_V,
        }
        return parsed
