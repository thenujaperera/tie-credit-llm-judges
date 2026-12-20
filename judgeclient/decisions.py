"""Cached client for the Gemini Decisions API (model gemini-decision-1), used by the 2026 SummEval run.

  POST https://generativelanguage.googleapis.com/v1beta/decisions   header x-goog-api-key
  {"model": "gemini-decision-1", "input": "<text>", "questions": {"<key>": {"type": "choice"|"noul"|"score",
                                                                         "instructions": "...", "criteria": ...}}}
  -> {"answers": {"<key>": {"probabilities": {...}} | {"noul": p_yes}, ...}, "usage": {...}}

Cache key = sha256([model, body]), unchanged, so the shipped cache replays with 0 new requests.
The API key is read from GEMINI_API_KEY at call time and never written anywhere.
"""
import hashlib, json, os, threading, time, urllib.error, urllib.request

URL = "https://generativelanguage.googleapis.com/v1beta/decisions"


class OutOfCalls(Exception):
    """Per-run cap or provider daily quota reached. Rerun later: cached calls are reused."""


def http_transport(model, body):
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise OutOfCalls("GEMINI_API_KEY is not set")
    req = urllib.request.Request(URL, data=json.dumps({"model": model, **body}).encode(),
                                 headers={"Content-Type": "application/json", "x-goog-api-key": key})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


class DecisionClient:
    """Cached, throttled client. Cache key = sha256([model, body])."""

    def __init__(self, model, cache_path, rpm=150, max_calls=5000, transport=http_transport):
        self.model, self.cache_path, self.rpm, self.max_calls = model, cache_path, rpm, max_calls
        self.transport, self.cache, self.new_calls = transport, {}, 0
        self._lock, self._rate, self._last = threading.Lock(), threading.Lock(), 0.0
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        if os.path.exists(cache_path):
            for line in open(cache_path, encoding="utf-8"):
                d = json.loads(line)
                self.cache[d["key"]] = d

    def ask(self, body):
        k = hashlib.sha256(json.dumps([self.model, body], sort_keys=True).encode()).hexdigest()
        if k in self.cache:
            return self.cache[k]["resp"]
        with self._lock:
            if self.new_calls >= self.max_calls:
                raise OutOfCalls(f"per-run cap of {self.max_calls} new requests reached")
            self.new_calls += 1
        for attempt in range(8):
            if self.rpm > 0:
                with self._rate:
                    wait = self._last + 60.0 / self.rpm - time.time()
                    if wait > 0:
                        time.sleep(wait)
                    self._last = time.time()
            try:
                resp = self.transport(self.model, body)
                break
            except urllib.error.HTTPError as e:
                msg = e.read().decode(errors="ignore")
                if e.code == 429 and ("PerDay" in msg or "per day" in msg.lower()):
                    raise OutOfCalls("provider daily quota reached")
                if e.code in (429, 500, 502, 503, 504):
                    time.sleep(min(60, 5 * (attempt + 1)))
                    continue
                if e.code == 400 and ("safety" in msg or "prohibited" in msg):
                    resp = {"answers": {}, "error": msg[:300]}          # blocked: record and move on
                    break
                raise RuntimeError(f"HTTP {e.code}: {msg[:400]}")
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                time.sleep(min(60, 2 ** attempt))
        else:
            raise RuntimeError("request failed after retries")
        with self._lock:
            self.cache[k] = {"key": k, "model": self.model, "body": body, "resp": resp, "ts": time.time()}
            with open(self.cache_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(self.cache[k]) + "\n")
        return resp


def fake_transport(model, body):
    """Offline stand-in with the documented response shape (numbers are meaningless)."""
    h = lambda s: (int(hashlib.md5(s.encode()).hexdigest(), 16) % 1000) / 1000
    A = {}
    for k, q in body["questions"].items():
        x = h(body["input"] + k)
        if q["type"] == "choice":
            A[k] = {"type": "choice", "probabilities": {"A": x, "B": 1 - x}}
        elif q["type"] == "score":
            raw = [h(body["input"] + k + str(i)) + 0.01 for i in range(len(q["criteria"]))]
            z = sum(raw)
            A[k] = {"type": "score", "probabilities": {str(i): r / z for i, r in enumerate(raw)}}
        else:
            A[k] = {"type": "noul", "noul": min(0.99, max(0.01, x))}
    return {"answers": A, "usage": {}}
