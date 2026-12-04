"""Naming unknown objects with a model at GWDG (Academic Cloud) instead of
the one on this machine's graphics card.

Why (Majd, 2026-12-04: "we have a memory issue because of the big Qwen model
running with YOLO"): the local naming service (Qwen3-VL-8B behind
llama-server) holds 4.0 GB of the 8 GB card next to the trained YOLO, YOLOE
and GraspGen. The same API that already hears for Morty serves larger Qwen
models with image input. Measured that day with the pipeline's exact request
(a crop of at most 224 px, "What object is this? Answer with 1-3 words
only.", 6 tokens) on 11 crops, twice each:

    Qwen 3.6 35B (cloud)   0.20 s median, 0.22 s p90, 7 of 11 names right
    Qwen 3 Omni 30B        0.20 s         0.24 s      6 of 11
    Qwen 3.5 397B          0.28 s         0.39 s      6 of 11
    Qwen 3.8 27B           0.30 s         1.45 s      one failure, a 3 s answer
    Qwen3-VL-8B (local)    0.23 s on an idle card, 0.94 s median while the
                           pipeline ran (335 names that afternoon); 6 of 11

So the cloud is as fast as the idle local model and frees the whole 4 GB.
What it costs is requests: the key allows 10 per 10 s, 400 per hour, about
800 per day and 3000 per month, shared with the hearing — and the local
service answered 1072 naming requests in three hours that day, because a box
that drops out of the picture for a second comes back as a new track and is
named again. Hence the two objects here:

* ``NameMemory`` — an object that was named keeps its name when it comes
  back: where it stood, or anywhere when it looks the same. Only what
  matches nothing is asked.
* ``CloudNamer`` — the request, with a daily and a monthly budget of its own
  (persisted, so a restart does not reset it) and a pause after a failure,
  so a dead network costs one timeout, not one per object.

Qwen 3.6 thinks before it answers and spends the 6 tokens on that; thinking
is switched off in the request (``_NO_THINK``).

No ROS, no torch: importable and testable on its own. Privacy: the crops of
the objects on the table leave the machine and go to GWDG, a German academic
data centre.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import re
import socket
import time
import urllib.error
import urllib.request
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

GWDG_CHAT_URL = "https://chat-ai.academiccloud.de/v1/chat/completions"
CLOUD_MODEL = "qwen3.6-35b-a3b"
USAGE_PATH = "~/.morty/gwdg_naming_usage.json"

# How each model is told not to think (verified 2026-12-04; with thinking on
# the answer is empty at 6 tokens). Models that do not think need nothing.
_NO_THINK: Dict[str, dict] = {
    "qwen3.6-35b-a3b": {"chat_template_kwargs": {"enable_thinking": False}},
    "qwen3.5-397b-a17b": {"chat_template_kwargs": {"enable_thinking": False}},
    "qwen3.8-27b": {"reasoning_effort": "none"},
}


def api_key() -> str:
    """GWDG_API_KEY from the environment, else from ~/morty_ws/.morty_env
    (the voice layer gets it through morty.sh; the pipeline is started by
    the GUI, whose environment does not carry it). Never logged."""
    key = os.environ.get("GWDG_API_KEY", "").strip().strip('"').strip("'")
    if key:
        return key
    try:
        with open(os.path.expanduser("~/morty_ws/.morty_env")) as fh:
            for line in fh:
                m = re.match(r"\s*(?:export\s+)?GWDG_API_KEY\s*=\s*['\"]?([^'\"\s#]+)", line)
                if m:
                    return m.group(1)
    except OSError:
        pass
    return ""


def read_usage(path: str = USAGE_PATH) -> Dict[str, object]:
    """The persisted request counter ({} when there is none) — for the GUI."""
    try:
        with open(os.path.expanduser(path)) as fh:
            d = json.load(fh)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix
    return ix / ua if ua > 0 else 0.0


class NameMemory:
    """Names already given, found again by place or by look.

    A crop's look is its hue/saturation histogram (lighting and a few pixels
    of box jitter barely move it) plus the box's aspect ratio. A new crop
    takes a remembered name when

    * it stands where that object stood (boxes overlap by half) and looks
      roughly like it — the object that flickered out and back; or
    * it looks the same and has the same shape, wherever it is — the same
      object seen again after the arm (and with it the camera) moved.

    The thresholds come from seven objects of Majd's table (2026-12-04): a
    box shifted by up to 6 px or resized by 10 % correlates 0.86 to 0.99
    with its own object (per-object median 0.94 to 0.99), two different
    objects 0.90 at most (the bowl and the bottle standing in it, whose
    shapes differ by 2.4). So "same place" needs only a rough likeness
    (0.60), while "same look anywhere" needs 0.94 and the same shape — it
    misses some returns (one more request), and did not confuse any of the
    21 pairs. An object swapped for another at the same spot looks different
    and is asked again; two objects that really look alike get the same
    name, which is what the model would say too. Entries are forgotten
    ``keep_s`` after they were last seen.
    """

    PLACE_IOU = 0.5
    PLACE_LOOK = 0.60
    LOOK_ALONE = 0.94
    SHAPE_RATIO = 1.3

    def __init__(self, keep_s: float = 600.0, max_entries: int = 64) -> None:
        self.keep_s = float(keep_s)
        self._max = int(max_entries)
        self._entries: List[dict] = []
        self.hits = 0
        self.misses = 0

    @staticmethod
    def signature(crop: np.ndarray) -> Optional[np.ndarray]:
        if crop is None or crop.size == 0 or crop.ndim != 3:
            return None
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256])
        total = float(hist.sum())
        return (hist / total).astype(np.float32) if total > 0 else None

    def _fresh(self, now: float) -> None:
        self._entries = [e for e in self._entries if now - e["t"] <= self.keep_s]

    def lookup(self, crop: np.ndarray, bbox: Sequence[int], now: float) -> Optional[str]:
        sig = self.signature(crop)
        if sig is None:
            return None
        self._fresh(now)
        h, w = crop.shape[:2]
        aspect = w / max(1.0, float(h))
        best, best_look = None, 0.0
        for e in self._entries:
            look = float(cv2.compareHist(sig, e["sig"], cv2.HISTCMP_CORREL))
            ratio = max(aspect, e["aspect"]) / max(1e-6, min(aspect, e["aspect"]))
            same_place = _iou(bbox, e["bbox"]) >= self.PLACE_IOU and look >= self.PLACE_LOOK
            same_look = look >= self.LOOK_ALONE and ratio <= self.SHAPE_RATIO
            if (same_place or same_look) and look > best_look:
                best, best_look = e, look
        if best is None:
            self.misses += 1
            return None
        best["t"], best["bbox"] = now, list(bbox)
        self.hits += 1
        return str(best["name"])

    def remember(self, crop: np.ndarray, bbox: Sequence[int], name: str, now: float) -> None:
        sig = self.signature(crop)
        if sig is None or not name or name == "object":
            return
        h, w = crop.shape[:2]
        self._fresh(now)
        self._entries.append({"sig": sig, "aspect": w / max(1.0, float(h)), "bbox": list(bbox),
                              "name": name, "t": now})
        del self._entries[:-self._max]

    def clear(self) -> None:
        self._entries = []


class CloudNamer:
    """One crop (base64 PNG) in, the model's words out — or ``None`` with the
    reason when it cannot answer: no key, budget used up, paused after a
    failure, timeout, HTTP error."""

    def __init__(self,
                 log: Callable[[str, str], None],
                 url: str = GWDG_CHAT_URL,
                 model: str = CLOUD_MODEL,
                 timeout_s: float = 3.0,
                 day_cap: int = 300,
                 month_cap: int = 1500,
                 usage_path: str = USAGE_PATH,
                 key: Optional[str] = None) -> None:
        self._log = log
        self._url = url
        self.model = model
        self._timeout_s = float(timeout_s)
        self.day_cap = int(day_cap)
        self.month_cap = int(month_cap)
        self._usage_path = os.path.expanduser(usage_path)
        self._key = api_key() if key is None else key
        self._usage = read_usage(self._usage_path)
        self._paused_until = 0.0
        self._budget_warned = ""
        if not self._key:
            self._log("warn", "[open-set] cloud naming: GWDG_API_KEY is not set (environment or "
                              "~/morty_ws/.morty_env) — unknown objects stay 'object'")

    @property
    def available(self) -> bool:
        return bool(self._key)

    # ---- budget (persisted: the monthly cap outlives pipeline restarts) ----
    def _roll(self) -> None:
        today = _dt.date.today()
        day, month = today.isoformat(), today.strftime("%Y-%m")
        if self._usage.get("day") != day:
            self._usage.update(day=day, day_n=0)
        if self._usage.get("month") != month:
            self._usage.update(month=month, month_n=0)

    def usage(self) -> Tuple[int, int]:
        self._roll()
        return int(self._usage.get("day_n", 0)), int(self._usage.get("month_n", 0))

    def _budget_left(self) -> bool:
        day_n, month_n = self.usage()
        over = "day" if day_n >= self.day_cap else "month" if month_n >= self.month_cap else ""
        mark = f"{over}:{self._usage.get('day')}"
        if over and self._budget_warned != mark:
            self._budget_warned = mark
            cap = self.day_cap if over == "day" else self.month_cap
            self._log("warn", f"[open-set] cloud naming: the {'daily' if over == 'day' else 'monthly'} budget of "
                              f"{cap} requests is used — new unknown objects stay 'object' until it resets "
                              "(or switch the naming model to the one on this machine)")
        return not over

    def _count(self) -> None:
        self._usage["day_n"] = int(self._usage.get("day_n", 0)) + 1
        self._usage["month_n"] = int(self._usage.get("month_n", 0)) + 1
        try:
            os.makedirs(os.path.dirname(self._usage_path), exist_ok=True)
            tmp = self._usage_path + ".tmp"
            with open(tmp, "w") as fh:
                json.dump(self._usage, fh)
            os.replace(tmp, self._usage_path)
        except OSError as exc:
            self._log("warn", f"[open-set] cloud naming: could not save the request counter: {exc}")

    def _pause(self, seconds: float, why: str) -> str:
        self._paused_until = time.monotonic() + seconds
        self._log("warn", f"[open-set] cloud naming: {why} — no requests for the next {seconds:.0f} s")
        return why

    # ---- the request ---------------------------------------------------------
    def ask(self, png_b64: str, prompt: str, max_tokens: int = 6) -> Tuple[Optional[str], Optional[str]]:
        if not self._key:
            return None, "no GWDG_API_KEY"
        if time.monotonic() < self._paused_until:
            return None, None            # already said why when the pause began
        if not self._budget_left():
            return None, None            # said once per day by _budget_left
        payload = {"model": self.model, "temperature": 0, "max_tokens": int(max_tokens),
                   "messages": [{"role": "user", "content": [
                       {"type": "image_url", "image_url": {"url": "data:image/png;base64," + png_b64}},
                       {"type": "text", "text": prompt}]}]}
        payload.update(_NO_THINK.get(self.model, {}))
        req = urllib.request.Request(
            self._url, data=json.dumps(payload).encode(), method="POST",
            headers={"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"})
        self._count()
        try:
            with urllib.request.urlopen(req, timeout=self._timeout_s) as r:
                body = json.loads(r.read())
            text = str(body["choices"][0]["message"].get("content") or "").strip()
        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                try:
                    wait = float(exc.headers.get("Retry-After") or 60)
                except (TypeError, ValueError):
                    wait = 60.0
                return None, self._pause(min(max(wait, 5.0), 3600.0), "GWDG rate limit (HTTP 429)")
            return None, self._pause(30.0, f"HTTP {exc.code}")
        except (socket.timeout, TimeoutError):
            return None, self._pause(30.0, f"no answer within {self._timeout_s:.1f} s")
        except (urllib.error.URLError, OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            if isinstance(getattr(exc, "reason", None), (socket.timeout, TimeoutError)):
                return None, self._pause(30.0, f"no answer within {self._timeout_s:.1f} s")
            return None, self._pause(30.0, f"request failed ({type(exc).__name__}: {str(exc)[:80]})")
        if not text:
            return None, "empty answer"
        return text, None
