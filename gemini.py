"""
Gemini for her replies, with your local model as the fallback.

Put your API key in gemini_key.txt next to this file (or in the GEMINI_API_KEY environment variable).
Without a key she simply runs on the local model. Uses only the Python standard library.
"""

import base64
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

# Tried from top to bottom: (model, thinking level). Lower thinking = faster replies.
# Current names: https://ai.google.dev/gemini-api/docs/models
MODELS = (
    ("gemini-3.8-flash", "low"),
    ("gemini-3.5-flash-lite", "minimal"),
)
KEY_FILES = [Path(__file__).resolve().parent / n for n in ("gemini_key.txt", "gemeni_key.txt")]
API = "https://generativelanguage.googleapis.com/v1beta/models"
TIMEOUT_S = 20                 # give up on Gemini if it goes quiet for this long
RETRY_S = 60                   # after a per-minute limit or a network problem
DAILY_RETRY_S = 3600           # after the daily limit: look again in an hour


def load_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key
    for path in KEY_FILES:
        try:
            key = path.read_text(encoding="utf-8-sig").strip().strip("\"'")
        except OSError:
            continue
        if key:
            return key
    return ""


def build_body(messages: list, temperature: float, thinking: str) -> dict:
    """Turn Ollama-style messages into a Gemini request."""
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    contents = []
    for m in messages:
        if m["role"] == "system" or not m["content"]:
            continue
        parts = [{"text": m["content"]}]
        for image in m.get("images", []):
            parts.append({"inlineData": {"mimeType": "image/jpeg", "data": base64.b64encode(image).decode("ascii")}})
        contents.append({"role": "model" if m["role"] == "assistant" else "user", "parts": parts})
    while contents and contents[0]["role"] != "user":
        contents.pop(0)
    config = {"temperature": temperature}
    if thinking:
        config["thinkingConfig"] = {"thinkingLevel": thinking}
    return {"systemInstruction": {"parts": [{"text": system}]}, "contents": contents,
            "generationConfig": config}


class Gemini:
    def __init__(self):
        self.key = load_key()
        self.paused = {}              # model -> time when it may be tried again

    def _open(self, model: str, body: dict):
        request = urllib.request.Request(
            f"{API}/{model}:streamGenerateContent?alt=sse",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "x-goog-api-key": self.key},
        )
        return urllib.request.urlopen(request, timeout=TIMEOUT_S)

    def _stream(self, model: str, thinking: str, messages: list, temperature: float):
        try:
            response = self._open(model, build_body(messages, temperature, thinking))
        except urllib.error.HTTPError as e:
            if e.code != 400:
                raise
            e.detail = e.read().decode("utf-8", "replace")       # can only be read once: keep it
            if "thinking" not in e.detail.lower():
                raise
            response = self._open(model, build_body(messages, temperature, ""))    # setting not accepted
        with response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                for candidate in json.loads(line[5:]).get("candidates", [])[:1]:
                    for part in candidate.get("content", {}).get("parts", []):
                        if part.get("text") and not part.get("thought"):
                            yield part["text"]

    def _pause(self, model: str, error: Exception):
        seconds, why = RETRY_S, f"unreachable ({type(error).__name__})"
        if isinstance(error, urllib.error.HTTPError):
            detail = getattr(error, "detail", None)
            if detail is None:
                try:
                    detail = error.read().decode("utf-8", "replace")
                except (OSError, ValueError):
                    detail = ""
            why = f"error {error.code}"
            if error.code == 429:
                daily = "perday" in detail.lower()
                seconds, why = (DAILY_RETRY_S, "daily limit used up") if daily else (RETRY_S, "rate limit reached")
            elif error.code in (401, 403) or "API_KEY_INVALID" in detail or "API key not valid" in detail:
                self.key = ""                          # no point trying again this session
                print("   [gemini: your API key was rejected, using the local model. Check gemini_key.txt]")
                return
            elif error.code == 404:
                seconds, why = float("inf"), "model not found"
        self.paused[model] = time.time() + seconds
        print(f"   [gemini: {model} {why}]")

    def stream(self, messages: list, temperature: float):
        """Yield the reply in pieces. Yields nothing at all if Gemini cannot answer right now."""
        for model, thinking in MODELS:
            if not self.key:
                return
            if time.time() < self.paused.get(model, 0):
                continue
            answered = False
            try:
                for text in self._stream(model, thinking, messages, temperature):
                    if not answered:
                        answered = True
                        print(f"   [brain: {model}]")
                    yield text
            except Exception as e:
                self._pause(model, e)
            if answered:                              # never restart a reply she has already begun
                return
