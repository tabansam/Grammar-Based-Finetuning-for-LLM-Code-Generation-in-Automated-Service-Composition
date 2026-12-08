from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

MODEL = os.getenv("OPENAI_MODEL", "gpt-5.6-luna")
TIMEOUT_SECONDS = float(os.getenv("OPENAI_TIMEOUT", "300"))

_client = None
_log_file: Path | None = None
_log_lock = threading.Lock()


def get_client():
    global _client
    if _client is None:
        from openai import OpenAI

        _client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"), max_retries=0)
    return _client


def set_log_file(path: Path | None) -> None:
    global _log_file
    _log_file = path
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)


def _log(entry: dict) -> None:
    if _log_file is None:
        return
    with _log_lock, _log_file.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


def structured_completion(
    system: str,
    user: str,
    schema: dict,
    name: str,
    client=None,
    model: str = MODEL,
    retries: int = 2,
) -> dict:
    client = client or get_client()
    last_error = None
    for attempt in range(retries + 1):
        entry = {"time": datetime.now(timezone.utc).isoformat(), "name": name, "model": model,
                 "attempt": attempt, "system": system, "user": user}
        started = time.monotonic()
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": name, "strict": True, "schema": schema},
                },
                timeout=TIMEOUT_SECONDS,
            )
            choice = response.choices[0]
            entry["response"] = choice.message.content
            usage = getattr(response, "usage", None)
            entry["usage"] = {"prompt": getattr(usage, "prompt_tokens", None),
                              "completion": getattr(usage, "completion_tokens", None)}
            if choice.finish_reason != "stop":
                raise ValueError(f"Incomplete LLM response: {choice.finish_reason}")
            result = json.loads(choice.message.content)
            _log({**entry, "seconds": round(time.monotonic() - started, 1)})
            return result
        except Exception as error:
            last_error = error
            seconds = round(time.monotonic() - started, 1)
            _log({**entry, "seconds": seconds, "error": str(error)})
            if attempt < retries:
                print(f"  LLM request '{name}' failed after {seconds}s ({type(error).__name__}); "
                      f"retry {attempt + 1}/{retries}")
    raise RuntimeError(f"LLM request '{name}' failed: {last_error}") from last_error
