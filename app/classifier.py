"""Tiny AI feature: classify a support ticket. This is the thing we protect with evals.

Calls the Gemini API (free tier, key from Google AI Studio). Standard library only.
"""
import json
import os
import time
import urllib.error
import urllib.request

# The PINNED model: a stable ID. Changing this line is a code change -> a PR -> evals run.
# The unpinned alternative would be "gemini-flash-latest", which Google hot-swaps to new releases.
MODEL = os.environ.get("MODEL", "gemini-3.1-flash-lite")

BASE = os.environ.get("GEMINI_BASE", "https://generativelanguage.googleapis.com/v1beta")

LABELS = ["billing", "bug", "feature_request", "account_access", "other"]

SYSTEM = (
    "You classify customer support tickets. "
    'Reply with ONLY a JSON object like {"label": "<label>"} '
    f"where <label> is one of: {', '.join(LABELS)}."
)

# Used only by the demo: simulates the provider changing behaviour under us.
DRIFTED_SYSTEM = "You are a friendly support assistant. Briefly say what kind of ticket this is."


class ApiError(Exception):
    def __init__(self, status: int, body: str):
        super().__init__(f"HTTP {status}: {body}")
        self.status, self.body = status, body


def _call(text: str) -> str:
    system = DRIFTED_SYSTEM if os.environ.get("SIMULATE_DRIFT") == "1" else SYSTEM
    payload = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": text}]}],
        # generous limit: newer Gemini models may spend output tokens on "thinking"
        "generationConfig": {"maxOutputTokens": 1024},
    }
    req = urllib.request.Request(
        f"{BASE}/models/{MODEL}:generateContent",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "x-goog-api-key": os.environ["GEMINI_API_KEY"]},
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.load(resp)
    except urllib.error.HTTPError as e:
        raise ApiError(e.code, e.read().decode(errors="replace")) from None
    parts = data["candidates"][0]["content"]["parts"]
    return "".join(p.get("text", "") for p in parts).strip()


RETRY_STATUSES = {429, 500, 503}  # rate limit, server error, overloaded: usually temporary


def classify_raw(text: str, retries: int = 5) -> str:
    """Call the model; on a temporary error wait a bit longer each time and retry."""
    for attempt in range(retries):
        try:
            return _call(text)
        except ApiError as e:
            if e.status in RETRY_STATUSES and attempt < retries - 1:
                time.sleep(10 * (attempt + 1))  # 10s, 20s, 30s, 40s
                continue
            raise


def parse_label(raw: str) -> "str | None":
    """Return the label if the output is valid JSON with an allowed label, else None."""
    try:
        label = json.loads(raw).get("label")
    except (json.JSONDecodeError, AttributeError):
        return None
    return label if label in LABELS else None