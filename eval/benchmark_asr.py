"""ASR evaluation harness for Hmatsu.

Scores ASR model variants on the same Burmese/English audio with
character/word error rates, real-time factor and silence-hallucination
checks, so a model or setting can be picked per device.

The module is stdlib-only. Optional dependencies are imported lazily by the
code path that needs them:

* ``mlx_qwen3_asr`` -- the ``mlx`` backend (project venv on the Mac)
* ``datasets`` + ``huggingface_hub`` -- ``--fleurs``

Examples (run from the repository root)::

    python -m eval.benchmark_asr --audio-dir data/eval/clips --backend mlx

    python -m eval.benchmark_asr --manifest eval.jsonl --backend http \
        --asr-url http://127.0.0.1:8080 --out results.md --label Raj-1.7B-GGUF

    python -m eval.benchmark_asr --manifest eval.jsonl --backend hmatsu \
        --hmatsu-url https://example.up.railway.app --token "$HMATSU_API_TOKEN"

    python -m eval.benchmark_asr --fleurs my_mm --limit 50 --out results.md
"""
from __future__ import annotations

import argparse
import csv
import http.client
import io
import json
import re
import shutil
import statistics
import sys
import tempfile
import time
import unicodedata
import urllib.error
import urllib.parse
import uuid
import wave
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = REPO_ROOT / "model" / "Raj-1.7B"

# Phrases ASR models emit on silence/noise (the classic hallucination set).
HALLUCINATION_PHRASES = (
    "thank you",
    "thanks for watching",
    "subscribe",
    "字幕",
    "ご視聴",
    "amara.org",
)

EXAMPLES = r"""examples:
  # local MLX model (project venv) on a directory of wav+txt pairs
  .venv/bin/python -m eval.benchmark_asr --audio-dir data/eval/clips --backend mlx

  # llama.cpp Raj GGUF over HTTP, tagged so runs can be compared
  python -m eval.benchmark_asr --manifest eval.jsonl --backend http \
      --asr-url http://127.0.0.1:8080 --out results.md --label Raj-1.7B-GGUF

  # Hmatsu server (its /transcribe endpoint, optional bearer token)
  python -m eval.benchmark_asr --manifest eval.jsonl --backend hmatsu \
      --hmatsu-url https://example.up.railway.app --token "$HMATSU_API_TOKEN"

  # FLEURS Burmese test split (needs the optional datasets package)
  python -m eval.benchmark_asr --fleurs my_mm --limit 50 --out results.md
"""


def warn(message: str) -> None:
    """Print a non-fatal warning to stderr."""
    print(f"warning: {message}", file=sys.stderr, flush=True)


# --------------------------------------------------------------- text scoring
_TIMESTAMP_RE = re.compile(r"\[\d{1,3}:\d{2}(?::\d{2})?\]")


def normalize_text(text: str, lowercase: bool = True) -> str:
    """Normalize ASR/reference text for scoring.

    Strips ``[MM:SS]`` (and ``[H:MM:SS]``) markers, NFC-normalizes, replaces
    every Unicode punctuation mark (ASCII and Burmese ``။``/``၊``) and control
    character with a space, optionally lower-cases, and collapses whitespace.
    Myanmar canonical ordering is deliberately *not* touched here.
    """
    if not text:
        return ""
    text = _TIMESTAMP_RE.sub(" ", text)
    text = unicodedata.normalize("NFC", text)
    out: List[str] = []
    for ch in text:
        if ch.isspace():
            out.append(" ")
            continue
        category = unicodedata.category(ch)
        if category.startswith("P") or category.startswith("C"):
            out.append(" ")
        else:
            out.append(ch)
    text = "".join(out)
    if lowercase:
        text = text.lower()
    return " ".join(text.split())


# Myanmar combining marks that extend the preceding base letter. This is the
# grapheme-ish approximation Hmatsu uses for CER -- not a full Unicode
# grapheme-cluster implementation (See: UAX #29).
MYANMAR_MARK_RANGES = (
    (0x102B, 0x103E),
    (0x1056, 0x1059),
    (0x105E, 0x1060),
    (0x1062, 0x1064),
    (0x1067, 0x1069),
    (0x106E, 0x1070),
    (0x1075, 0x1081),
    (0x1082, 0x1082),
    (0x1085, 0x1086),
    (0x1089, 0x108A),
    (0x1090, 0x1091),
)

# Blocks treated as Myanmar base text (main block plus the extensions).
_MYANMAR_BLOCKS = ((0x1000, 0x109F), (0xA9E0, 0xA9FF), (0xAA60, 0xAA7F))


def is_myanmar_mark(ch: str) -> bool:
    """True for a Myanmar combining mark in MYANMAR_MARK_RANGES."""
    code = ord(ch)
    return any(low <= code <= high for low, high in MYANMAR_MARK_RANGES)


def _is_myanmar_char(ch: str) -> bool:
    code = ord(ch)
    return any(low <= code <= high for low, high in _MYANMAR_BLOCKS)


def _is_ascii_word_char(ch: str) -> bool:
    return ch.isascii() and (ch.isalnum() or ch == "_")


def segment_units(text: str) -> List[str]:
    """Split text into CER units.

    A Burmese base letter plus its following combining marks is one unit,
    a run of ASCII letters/digits/underscore is one unit, spaces are ignored,
    and any other non-space character is its own unit.
    """
    units: List[str] = []
    word: List[str] = []
    last_myanmar = False

    def flush_word() -> None:
        nonlocal word
        if word:
            units.append("".join(word))
            word = []

    for ch in text:
        if ch.isspace():
            flush_word()
            last_myanmar = False
            continue
        if _is_ascii_word_char(ch):
            word.append(ch)
            last_myanmar = False
            continue
        flush_word()
        if is_myanmar_mark(ch) and last_myanmar and units:
            units[-1] += ch
            continue
        units.append(ch)
        last_myanmar = _is_myanmar_char(ch) and not is_myanmar_mark(ch)
    flush_word()
    return units


def edit_distance(reference: Sequence[str], hypothesis: Sequence[str]) -> int:
    """Levenshtein distance over two sequences (O(min(n, m)) memory)."""
    if len(reference) < len(hypothesis):
        reference, hypothesis = hypothesis, reference
    previous = list(range(len(hypothesis) + 1))
    for i, ref_item in enumerate(reference, 1):
        current = [i]
        for j, hyp_item in enumerate(hypothesis, 1):
            current.append(min(
                previous[j] + 1,            # deletion
                current[j - 1] + 1,         # insertion
                previous[j - 1] + (ref_item != hyp_item),  # substitution
            ))
        previous = current
    return previous[-1]


def _error_rate(reference: Sequence[str], hypothesis: Sequence[str]) -> Tuple[float, int]:
    """Return (rate, edits). Empty reference: 0 when both empty, else 1."""
    edits = edit_distance(reference, hypothesis)
    if not reference:
        return (0.0 if not hypothesis else 1.0), edits
    return edits / len(reference), edits


def cer(reference: str, hypothesis: str, lowercase: bool = True) -> float:
    """Character error rate over segment_units() of normalized text."""
    ref = segment_units(normalize_text(reference, lowercase))
    hyp = segment_units(normalize_text(hypothesis, lowercase))
    return _error_rate(ref, hyp)[0]


def wer(reference: str, hypothesis: str, lowercase: bool = True) -> float:
    """Word error rate over whitespace tokens of normalized text."""
    ref = normalize_text(reference, lowercase).split()
    hyp = normalize_text(hypothesis, lowercase).split()
    return _error_rate(ref, hyp)[0]


def score_pair(reference: str, hypothesis: str, lowercase: bool = True) -> Dict[str, object]:
    """All per-file scores: CER, WER, exact match and the counts behind them."""
    norm_ref = normalize_text(reference, lowercase)
    norm_hyp = normalize_text(hypothesis, lowercase)
    ref_units = segment_units(norm_ref)
    hyp_units = segment_units(norm_hyp)
    cer_rate, cer_edits = _error_rate(ref_units, hyp_units)
    ref_words = norm_ref.split()
    hyp_words = norm_hyp.split()
    wer_rate, wer_edits = _error_rate(ref_words, hyp_words)
    return {
        "normalized_reference": norm_ref,
        "normalized_hypothesis": norm_hyp,
        "cer": cer_rate,
        "cer_edits": cer_edits,
        "ref_units": len(ref_units),
        "wer": wer_rate,
        "wer_edits": wer_edits,
        "ref_words": len(ref_words),
        "exact_match": norm_ref == norm_hyp,
    }


# ------------------------------------------------------------------ WAV files
def wav_duration_sec(path: Path) -> Optional[float]:
    """Duration of a PCM WAV in seconds, or None when it cannot be read."""
    try:
        with wave.open(str(path), "rb") as wav:
            rate = wav.getframerate()
            return wav.getnframes() / float(rate) if rate else None
    except (wave.Error, EOFError, OSError):
        return None


def write_silence_wav(path: Path, seconds: float, rate: int = 16000) -> Path:
    """Write `seconds` of 16-bit mono silence (zeros) and return the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = max(0, int(round(seconds * rate)))
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(b"\x00\x00" * frames)
    return path


def silence_durations(count: int) -> List[float]:
    """Durations for N synthesized silence clips: 5 s, 30 s, then 10 s each."""
    base = [5.0, 30.0]
    return (base + [10.0] * max(0, count - len(base)))[:max(0, count)]


def write_pcm_wav(path: Path, samples, rate: int) -> Path:
    """Write float/int samples as 16-bit mono PCM (used by the FLEURS loader)."""
    import array

    try:
        import numpy as np  # optional: datasets already depends on numpy
    except ImportError:  # pragma: no cover - only on exotic installs
        np = None
    if np is not None:
        values = np.asarray(samples)
        if values.dtype.kind == "f":
            values = np.clip(values, -1.0, 1.0)
            pcm = (values * 32767.0).astype("<i2").tobytes()
        else:
            pcm = values.astype("<i2").tobytes()
    else:  # pragma: no cover - slow fallback
        pcm = array.array(
            "h", (int(max(-1.0, min(1.0, float(s))) * 32767) for s in samples)
        ).tobytes()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(int(rate))
        wav.writeframes(pcm)
    return path


# ------------------------------------------------------------ input manifests
@dataclass
class EvalItem:
    """One evaluation clip: audio file + reference transcript."""

    audio: Path
    text: str
    duration: Optional[float] = None


def _coerce_duration(value, source: str) -> Optional[float]:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        warn(f"{source}: bad duration {value!r}; reading it from the WAV header instead")
        return None


def _item_from_row(row: Dict[str, object], base_dir: Path, source: str) -> Optional[EvalItem]:
    audio = row.get("audio") or row.get("path") or row.get("file")
    text = row.get("text")
    if text is None:
        text = row.get("transcript", row.get("reference"))
    if not audio:
        warn(f"{source}: row without an 'audio' field; skipping")
        return None
    if text is None:
        warn(f"{source}: row for {audio!r} has no 'text'; skipping")
        return None
    audio_path = Path(str(audio)).expanduser()
    if not audio_path.is_absolute():
        audio_path = base_dir / audio_path
    return EvalItem(
        audio=audio_path,
        text=str(text),
        duration=_coerce_duration(row.get("duration", row.get("duration_sec")), source),
    )


def _load_jsonl(path: Path) -> List[EvalItem]:
    items: List[EvalItem] = []
    text = path.read_text(encoding="utf-8-sig")
    for lineno, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            warn(f"{path}:{lineno}: invalid JSON ({exc}); skipping")
            continue
        if not isinstance(row, dict):
            warn(f"{path}:{lineno}: expected a JSON object; skipping")
            continue
        item = _item_from_row(row, path.parent, f"{path}:{lineno}")
        if item is not None:
            items.append(item)
    return items


def _load_json_array(path: Path) -> List[EvalItem]:
    try:
        rows = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: invalid JSON ({exc})") from exc
    if not isinstance(rows, list):
        raise ValueError(f"{path}: expected a JSON array of objects")
    items: List[EvalItem] = []
    for index, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            warn(f"{path}: item {index} is not an object; skipping")
            continue
        item = _item_from_row(row, path.parent, f"{path}:{index}")
        if item is not None:
            items.append(item)
    return items


def _load_delimited(path: Path, delimiter: str) -> List[EvalItem]:
    text = path.read_text(encoding="utf-8-sig")
    reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
    fields = set(reader.fieldnames or [])
    if not fields:
        raise ValueError(f"{path}: empty manifest")
    if not fields & {"audio", "path", "file"}:
        raise ValueError(f"{path}: needs an 'audio' column (got {sorted(fields)})")
    if not fields & {"text", "transcript", "reference"}:
        raise ValueError(f"{path}: needs a 'text' column (got {sorted(fields)})")
    items: List[EvalItem] = []
    for lineno, row in enumerate(reader, 2):
        item = _item_from_row(row, path.parent, f"{path}:{lineno}")
        if item is not None:
            items.append(item)
    return items


def load_manifest(path: Path, limit: Optional[int] = None) -> List[EvalItem]:
    """Load a JSONL/JSON/TSV/CSV manifest of {audio, text, duration?} rows.

    Relative audio paths are resolved against the manifest's directory.
    """
    path = Path(path).expanduser()
    if not path.is_file():
        raise SystemExit(f"manifest not found: {path}")
    suffix = path.suffix.lower()
    if suffix in (".jsonl", ".ndjson"):
        items = _load_jsonl(path)
    elif suffix == ".json":
        items = _load_json_array(path)
    elif suffix == ".tsv":
        items = _load_delimited(path, "\t")
    elif suffix == ".csv":
        items = _load_delimited(path, ",")
    else:
        raise SystemExit(
            f"unsupported manifest type {suffix!r}: use .jsonl, .json, .tsv or .csv"
        )
    if limit and limit > 0:
        items = items[:limit]
    return items


def load_audio_dir(directory: Path, limit: Optional[int] = None) -> List[EvalItem]:
    """Build items from a directory of <name>.wav + <name>.txt pairs."""
    directory = Path(directory).expanduser()
    if not directory.is_dir():
        raise SystemExit(f"audio directory not found: {directory}")
    items: List[EvalItem] = []
    for wav_path in sorted(directory.glob("*.wav")):
        txt_path = wav_path.with_suffix(".txt")
        if not txt_path.is_file():
            warn(f"no transcript for {wav_path.name} ({txt_path.name} missing); skipping")
            continue
        try:
            text = txt_path.read_text(encoding="utf-8-sig").strip()
        except (OSError, UnicodeDecodeError) as exc:
            warn(f"cannot read {txt_path}: {exc}; skipping")
            continue
        items.append(EvalItem(audio=wav_path, text=text))
        if limit and len(items) >= limit:
            break
    return items


def load_fleurs(
    config: str,
    limit: Optional[int] = None,
    split: str = "test",
    work_dir: Optional[Path] = None,
) -> List[EvalItem]:
    """Load FLEURS rows (e.g. config ``my_mm`` for Burmese) as eval items.

    Imports ``datasets``/``huggingface_hub`` lazily: neither is a project
    dependency, so this fails with install instructions when they are absent.
    """
    try:
        import datasets  # noqa: F401
        import huggingface_hub  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "FLEURS loading needs the optional 'datasets' and 'huggingface_hub' "
            "packages, which are not installed.\n"
            "Install them where you run this, e.g.:\n"
            "    .venv/bin/pip install datasets huggingface_hub\n"
            "then re-run:\n"
            "    python -m eval.benchmark_asr --fleurs my_mm --limit 50 --out results.md"
        ) from exc
    from datasets import load_dataset

    dataset = load_dataset("google/fleurs", name=config, split=split)
    work_dir = Path(work_dir or tempfile.mkdtemp(prefix="athan-fleurs-"))
    work_dir.mkdir(parents=True, exist_ok=True)
    items: List[EvalItem] = []
    for index, row in enumerate(dataset):
        if limit and len(items) >= limit:
            break
        text = row.get("transcription") or row.get("text") or row.get("sentence") or ""
        if not text:
            warn(f"FLEURS row {index} has no transcription; skipping")
            continue
        audio = row.get("audio")
        if isinstance(audio, dict) and audio.get("array") is not None:
            rate = int(audio.get("sampling_rate") or 16000)
            wav_path = work_dir / f"fleurs-{index:05d}.wav"
            write_pcm_wav(wav_path, audio["array"], rate)
            duration = len(audio["array"]) / float(rate) if rate else None
            items.append(EvalItem(audio=wav_path, text=text, duration=duration))
        elif isinstance(audio, str) and Path(audio).is_file():
            items.append(EvalItem(audio=Path(audio), text=text))
        else:
            warn(f"FLEURS row {index}: unsupported audio field; skipping")
    if not items:
        raise SystemExit(f"FLEURS config {config!r} ({split} split) produced no usable rows")
    return items


# ------------------------------------------------------------------- backends
def asr_endpoint(base_url: str) -> str:
    """Full /v1/audio/transcriptions URL from a base URL (idempotent)."""
    base = base_url.rstrip("/")
    suffix = "/v1/audio/transcriptions"
    return base if base.endswith(suffix) else base + suffix


def athan_endpoint(base_url: str) -> str:
    """Full /transcribe URL from an Hmatsu server URL (idempotent)."""
    base = base_url.rstrip("/")
    return base if base.endswith("/transcribe") else base + "/transcribe"


def multipart_wav(wav_bytes: bytes, filename: str = "audio.wav") -> Tuple[bytes, str]:
    """OpenAI-style multipart body for /v1/audio/transcriptions (file + model)."""
    boundary = "----hmatsu-eval" + uuid.uuid4().hex
    safe_name = Path(filename).name or "audio.wav"
    head = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{safe_name}"\r\n'
        "Content-Type: audio/wav\r\n\r\n"
    ).encode()
    model = (
        f"\r\n--{boundary}\r\n"
        'Content-Disposition: form-data; name="model"\r\n\r\n'
        "whisper-1"
    ).encode()
    tail = f"\r\n--{boundary}--\r\n".encode()
    return b"".join([head, wav_bytes, model, tail]), \
        f"multipart/form-data; boundary={boundary}"


def parse_asr_response(raw: bytes) -> Tuple[str, Optional[str]]:
    """Parse an OpenAI-style ASR response, including llama.cpp's asr_text prefix."""
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("ASR response is not a JSON object")
    if data.get("error"):
        raise RuntimeError(str(data["error"]))
    text = data.get("text") or ""
    language = data.get("language")
    if "<asr_text>" in text:
        prefix, _, text = text.partition("<asr_text>")
        if language is None and prefix.lower().startswith("language "):
            language = prefix[len("language "):].strip()
    if language in ("None", "", None):
        language = None
    return text.strip(), language


class _PostClient:
    """Minimal keepalive POST client for one endpoint (one TCP connection)."""

    def __init__(self, url: str, timeout: float = 600.0, headers: Optional[Dict[str, str]] = None):
        parts = urllib.parse.urlsplit(url)
        if parts.scheme not in ("http", "https"):
            raise ValueError(f"unsupported URL (need http/https): {url!r}")
        self.url = url
        self.scheme = parts.scheme
        self.host = parts.hostname or "127.0.0.1"
        self.port = parts.port or (443 if self.scheme == "https" else 80)
        self.path = parts.path or "/"
        if parts.query:
            self.path += "?" + parts.query
        self.timeout = timeout
        self.headers = dict(headers or {})
        self._conn: Optional[http.client.HTTPConnection] = None

    def _connect(self) -> http.client.HTTPConnection:
        if self._conn is None:
            cls = http.client.HTTPSConnection if self.scheme == "https" \
                else http.client.HTTPConnection
            self._conn = cls(self.host, self.port, timeout=self.timeout)
        return self._conn

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except OSError:  # pragma: no cover - close is best effort
                pass
            self._conn = None

    def post(self, body: bytes, headers: Optional[Dict[str, str]] = None) -> bytes:
        """POST the body, retrying once on a stale/dropped connection."""
        merged = dict(self.headers)
        merged.update(headers or {})
        last_error: Optional[BaseException] = None
        for attempt in range(2):
            conn = self._connect()
            conn.timeout = self.timeout
            if conn.sock is not None:
                conn.sock.settimeout(self.timeout)
            try:
                conn.request("POST", self.path, body=body, headers=merged)
                response = conn.getresponse()
                raw = response.read()
                status = response.status
                reason = response.reason
                response_headers = response.headers
            except urllib.error.HTTPError:
                self.close()
                raise
            except (http.client.HTTPException, OSError) as exc:
                self.close()
                last_error = exc
                if attempt == 0:
                    continue
                raise
            if response.will_close or conn.sock is None:
                self.close()
            if 200 <= status < 400:
                return raw
            detail = raw[:300].decode("utf-8", "replace")
            raise urllib.error.HTTPError(
                self.url, status,
                f"HTTP {status} {reason}: {detail}",
                response_headers, None,
            )
        raise last_error  # pragma: no cover - loop always returns or raises


class Backend:
    """One ASR model/server behind a common transcribe() method."""

    name = "base"

    def transcribe(self, wav_path: Path) -> Tuple[str, Optional[str]]:
        raise NotImplementedError

    def close(self) -> None:
        """Release model/connection resources (best effort)."""


class MLXBackend(Backend):
    """Local Raj via mlx_qwen3_asr.Session (Apple Silicon, project venv)."""

    name = "mlx"

    def __init__(self, model_dir: Path = DEFAULT_MODEL_DIR):
        self.model_dir = Path(model_dir)
        if not self.model_dir.exists():
            raise SystemExit(
                f"MLX model directory not found: {self.model_dir} (pass --model-dir)"
            )
        try:
            from mlx_qwen3_asr import Session
        except ImportError as exc:
            raise SystemExit(
                "The MLX backend needs mlx_qwen3_asr from the project venv.\n"
                "Run it with: .venv/bin/python -m eval.benchmark_asr ...\n"
                f"(import failed: {exc})"
            ) from exc
        self._session = Session(model=str(self.model_dir))

    def transcribe(self, wav_path: Path) -> Tuple[str, Optional[str]]:
        result = self._session.transcribe(str(wav_path))
        text = getattr(result, "text", None) or ""
        return text.strip(), getattr(result, "language", None)


class HTTPAsrBackend(Backend):
    """llama.cpp/OpenAI-compatible /v1/audio/transcriptions server."""

    name = "http"

    def __init__(self, asr_url: str, timeout: float = 600.0):
        self.endpoint = asr_endpoint(asr_url)
        self._client = _PostClient(self.endpoint, timeout=timeout)

    def transcribe(self, wav_path: Path) -> Tuple[str, Optional[str]]:
        wav_path = Path(wav_path)
        body, content_type = multipart_wav(wav_path.read_bytes(), wav_path.name)
        raw = self._client.post(body, {"Content-Type": content_type})
        return parse_asr_response(raw)

    def close(self) -> None:
        self._client.close()


class HmatsuBackend(Backend):
    """An Hmatsu server's raw-WAV POST /transcribe endpoint."""

    name = "hmatsu"

    def __init__(self, athan_url: str, token: Optional[str] = None, timeout: float = 600.0):
        headers = {"Content-Type": "audio/wav"}
        if token:
            headers["Authorization"] = "Bearer " + token
        self.endpoint = athan_endpoint(athan_url)
        self._client = _PostClient(self.endpoint, timeout=timeout, headers=headers)

    def transcribe(self, wav_path: Path) -> Tuple[str, Optional[str]]:
        raw = self._client.post(Path(wav_path).read_bytes())
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Hmatsu /transcribe response is not a JSON object")
        if data.get("error"):
            raise RuntimeError(str(data["error"]))
        return (data.get("text") or "").strip(), data.get("language")

    def close(self) -> None:
        self._client.close()


def make_backend(args: argparse.Namespace) -> Backend:
    """Build the backend selected by --backend (deps imported only here)."""
    if args.backend == "mlx":
        model_dir = Path(args.model_dir).expanduser() if args.model_dir else DEFAULT_MODEL_DIR
        return MLXBackend(model_dir)
    if args.backend == "http":
        if not args.asr_url:
            raise SystemExit("--backend http needs --asr-url (e.g. http://127.0.0.1:8080)")
        return HTTPAsrBackend(args.asr_url, timeout=args.timeout)
    if args.backend in ("hmatsu", "athan"):
        if not args.athan_url:
            raise SystemExit("--backend hmatsu needs --hmatsu-url")
        return HmatsuBackend(args.athan_url, token=args.token, timeout=args.timeout)
    raise SystemExit(f"unknown backend: {args.backend!r}")


# ------------------------------------------------------------------ benchmark
@dataclass
class Row:
    """One evaluated clip (speech or synthesized silence)."""

    kind: str = "speech"          # "speech" | "silence"
    audio: str = ""
    duration_sec: Optional[float] = None
    transcribe_seconds: Optional[float] = None
    rtf: Optional[float] = None
    reference: str = ""
    hypothesis: str = ""
    normalized_reference: str = ""
    normalized_hypothesis: str = ""
    cer: Optional[float] = None
    wer: Optional[float] = None
    exact_match: Optional[bool] = None
    ref_units: int = 0
    cer_edits: int = 0
    ref_words: int = 0
    wer_edits: int = 0
    language: Optional[str] = None
    hallucination: bool = False
    hallucination_reason: str = ""
    error: str = ""

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class BenchmarkResult:
    """Rows from one run plus how many inputs were skipped."""

    rows: List[Row]
    skipped: int = 0


def hallucination_reason(text: str) -> str:
    """Why a silence output looks hallucinated ('' when it does not)."""
    text = (text or "").strip()
    if not text:
        return ""
    lowered = text.lower()
    for phrase in HALLUCINATION_PHRASES:
        if phrase in lowered:
            return f"phrase:{phrase}"
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) >= 2 and len(set(lines)) == 1:
        return "repeated-line"
    return ""


def evaluate_one(
    backend: Backend,
    audio_path: Path,
    reference: str,
    duration: Optional[float] = None,
    kind: str = "speech",
    name: Optional[str] = None,
    lowercase: bool = True,
) -> Row:
    """Transcribe one clip, timing it and scoring it against the reference."""
    row = Row(
        kind=kind,
        audio=name or str(audio_path),
        duration_sec=duration,
        reference=reference or "",
    )
    started = time.perf_counter()
    try:
        text, language = backend.transcribe(Path(audio_path))
    except Exception as exc:  # noqa: BLE001 - one bad clip must not stop the run
        row.error = f"{type(exc).__name__}: {exc}"
    else:
        row.hypothesis = (text or "").strip()
        row.language = language
        if kind == "speech":
            scores = score_pair(row.reference, row.hypothesis, lowercase=lowercase)
            row.normalized_reference = str(scores["normalized_reference"])
            row.normalized_hypothesis = str(scores["normalized_hypothesis"])
            row.cer = float(scores["cer"])
            row.wer = float(scores["wer"])
            row.exact_match = bool(scores["exact_match"])
            row.ref_units = int(scores["ref_units"])
            row.cer_edits = int(scores["cer_edits"])
            row.ref_words = int(scores["ref_words"])
            row.wer_edits = int(scores["wer_edits"])
    row.transcribe_seconds = time.perf_counter() - started
    if duration and duration > 0:
        row.rtf = row.transcribe_seconds / duration
    return row


def _print_progress(index: int, total: int, row: Row) -> None:
    name = Path(row.audio).name if row.kind == "speech" else row.audio
    if row.error:
        status = f"ERROR {row.error[:100]}"
    else:
        bits = []
        if row.cer is not None:
            bits.append(f"CER {row.cer:.3f}")
        if row.wer is not None:
            bits.append(f"WER {row.wer:.3f}")
        if row.rtf is not None:
            bits.append(f"RTF {row.rtf:.2f}")
        status = " ".join(bits) or "ok"
    print(f"[{index}/{total}] {name}: {status}", file=sys.stderr, flush=True)


def run_benchmark(
    items: Sequence[EvalItem],
    backend: Backend,
    silence_count: int = 0,
    silence_dir: Optional[Path] = None,
    progress: bool = False,
    case_sensitive: bool = False,
) -> BenchmarkResult:
    """Evaluate every item, then N synthesized silence clips.

    Missing audio files are skipped with a warning; per-file ASR errors are
    recorded on the row and do not stop the run.
    """
    result = BenchmarkResult(rows=[])
    lowercase = not case_sensitive
    total = len(items) + max(0, silence_count)
    index = 0

    for item in items:
        index += 1
        audio_path = Path(item.audio)
        if not audio_path.is_file():
            warn(f"missing audio file, skipping: {audio_path}")
            result.skipped += 1
            continue
        duration = item.duration if item.duration is not None else wav_duration_sec(audio_path)
        row = evaluate_one(
            backend, audio_path, item.text, duration=duration,
            kind="speech", lowercase=lowercase,
        )
        result.rows.append(row)
        if progress:
            _print_progress(index, total, row)

    if silence_count > 0:
        temp_dir: Optional[tempfile.TemporaryDirectory] = None
        if silence_dir is None:
            temp_dir = tempfile.TemporaryDirectory(prefix="athan-eval-silence-")
            silence_dir = Path(temp_dir.name)
        else:
            silence_dir = Path(silence_dir)
            silence_dir.mkdir(parents=True, exist_ok=True)
        try:
            for seconds in silence_durations(silence_count):
                index += 1
                wav_path = write_silence_wav(
                    silence_dir / f"silence-{seconds:g}s.wav", seconds
                )
                row = evaluate_one(
                    backend, wav_path, "", duration=seconds,
                    kind="silence", name=f"<silence {seconds:g}s>",
                    lowercase=lowercase,
                )
                if not row.error:
                    row.hallucination = bool(row.hypothesis.strip())
                    reason = hallucination_reason(row.hypothesis)
                    row.hallucination_reason = reason or (
                        "non-empty" if row.hallucination else ""
                    )
                result.rows.append(row)
                if progress:
                    _print_progress(index, total, row)
        finally:
            if temp_dir is not None:
                temp_dir.cleanup()
    return result


# -------------------------------------------------------------------- summary
def _mean(values: Sequence[float]) -> Optional[float]:
    return statistics.mean(values) if values else None


def _median(values: Sequence[float]) -> Optional[float]:
    return statistics.median(values) if values else None


def _ratio(numerator: float, denominator: float) -> Optional[float]:
    return numerator / denominator if denominator else None


def summarize(
    result: BenchmarkResult,
    label: str = "",
    backend: str = "",
    model: str = "",
) -> Dict[str, object]:
    """Aggregate rows into means/totals for the Markdown report."""
    rows = result.rows
    speech = [row for row in rows if row.kind == "speech"]
    silence = [row for row in rows if row.kind == "silence"]
    speech_ok = [row for row in speech if not row.error]
    scored = [row for row in speech_ok if row.cer is not None]
    rtf_rows = [
        row for row in speech_ok
        if row.rtf is not None and row.duration_sec
    ]
    rtf_values = [row.rtf for row in rtf_rows]
    audio_sec = sum(row.duration_sec for row in rtf_rows)
    transcribe_sec = sum(row.transcribe_seconds for row in rtf_rows)

    silence_ok = [row for row in silence if not row.error]
    silence_nonempty = [row for row in silence_ok if row.hypothesis.strip()]
    silence_flagged = [
        row for row in silence_ok
        if row.hallucination_reason and row.hallucination_reason != "non-empty"
    ]
    examples = [
        f"{row.audio}: {row.hypothesis[:120]}"
        for row in silence_nonempty
    ][:5]
    error_examples = [
        f"{row.audio}: {row.error}" for row in rows if row.error
    ][:5]

    cer_denominator = sum(row.ref_units for row in scored)
    cer_numerator = sum(row.cer_edits for row in scored)
    wer_denominator = sum(row.ref_words for row in scored)
    wer_numerator = sum(row.wer_edits for row in scored)

    return {
        "label": label,
        "backend": backend,
        "model": model,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "files": len(speech),
        "evaluated": len(speech_ok),
        "errors": len(speech) - len(speech_ok),
        "skipped": result.skipped,
        "audio_sec": audio_sec,
        "transcribe_sec": transcribe_sec,
        "rtf_mean": _mean(rtf_values),
        "rtf_p50": _median(rtf_values),
        "rtf_overall": _ratio(transcribe_sec, audio_sec),
        "cer_mean": _mean([row.cer for row in scored]),
        "cer_micro": _ratio(cer_numerator, cer_denominator),
        "wer_mean": _mean([row.wer for row in scored]),
        "wer_micro": _ratio(wer_numerator, wer_denominator),
        "exact_match": _mean([1.0 if row.exact_match else 0.0 for row in scored]),
        "error_examples": error_examples,
        "silence": {
            "clips": len(silence),
            "evaluated": len(silence_ok),
            "errors": len(silence) - len(silence_ok),
            "nonempty": len(silence_nonempty),
            "flagged": len(silence_flagged),
            "rate": _ratio(len(silence_nonempty), len(silence_ok)),
            "examples": examples,
        },
    }


# ------------------------------------------------------------------- reports
CSV_FIELDS = (
    "label", "backend", "model", "kind", "audio", "duration_sec",
    "transcribe_seconds", "rtf", "reference", "hypothesis",
    "normalized_reference", "normalized_hypothesis", "cer", "wer",
    "exact_match", "ref_units", "cer_edits", "ref_words", "wer_edits",
    "language", "hallucination", "hallucination_reason", "error",
)


def _csv_value(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def write_csv(
    rows: Sequence[Row],
    path: Path,
    label: str = "",
    backend: str = "",
    model: str = "",
    append: bool = False,
) -> Path:
    """Write the per-file table. Appends (without a second header) when asked."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append and path.exists() and path.stat().st_size else "w"
    with path.open(mode, newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        if mode == "w":
            writer.writeheader()
        for row in rows:
            data = row.to_dict()
            data.update(label=label, backend=backend, model=model)
            writer.writerow({key: _csv_value(data.get(key)) for key in CSV_FIELDS})
    return path


def _pct(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{100.0 * value:.2f}%"


def _num(value: Optional[float], digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _seconds(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:.1f} s"


def render_markdown(summary: Dict[str, object]) -> str:
    """Render the summary as one Markdown section (safe to append)."""
    label = str(summary.get("label") or summary.get("backend") or "run")
    lines = [f"## ASR benchmark: {label}", ""]
    meta = [f"_{summary.get('created_at', '')}_"]
    if summary.get("backend"):
        meta.append(f"backend `{summary['backend']}`")
    if summary.get("model"):
        meta.append(f"model `{summary['model']}`")
    lines.append(" · ".join(meta))
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|---|---:|")

    def add(name: str, value: object) -> None:
        lines.append(f"| {name} | {value} |")

    add("Speech files evaluated", summary["evaluated"])
    add("Errors", summary["errors"])
    add("Skipped (missing audio)", summary["skipped"])
    add("Audio evaluated", _seconds(summary["audio_sec"]))
    add("Transcription time", _seconds(summary["transcribe_sec"]))
    add("RTF mean", _num(summary["rtf_mean"]))
    add("RTF p50", _num(summary["rtf_p50"]))
    add("RTF overall", _num(summary["rtf_overall"]))
    add("CER mean (macro)", _pct(summary["cer_mean"]))
    add("CER corpus (micro)", _pct(summary["cer_micro"]))
    add("WER mean (macro)", _pct(summary["wer_mean"]))
    add("WER corpus (micro)", _pct(summary["wer_micro"]))
    add("Sentence exact match", _pct(summary["exact_match"]))
    silence = summary["silence"]
    add("Silence clips", silence["clips"])
    add("Silence non-empty outputs", silence["nonempty"])
    add("Silence hallucination rate", _pct(silence["rate"]))
    add("Known hallucination phrases", silence["flagged"])

    if silence["examples"]:
        lines += ["", "**Hallucination examples**", ""]
        lines += [f"- {example}" for example in silence["examples"]]
    if summary.get("error_examples"):
        lines += ["", "**Errors**", ""]
        lines += [f"- {example}" for example in summary["error_examples"]]
    lines.append("")
    return "\n".join(lines)


def write_markdown(path: Path, text: str, append: bool = False) -> Path:
    """Write (or append) a Markdown section, separating appended runs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    prefix = ""
    if append and path.exists() and path.stat().st_size:
        prefix = "\n\n"
    with path.open("a" if append else "w", encoding="utf-8") as handle:
        handle.write(prefix + text.rstrip() + "\n")
    return path


# ----------------------------------------------------------------------- CLI
def collect_items(args: argparse.Namespace, cleanup_dirs: List[Path]) -> List[EvalItem]:
    """Load items from --manifest, --audio-dir or --fleurs."""
    if args.fleurs:
        work_dir = Path(tempfile.mkdtemp(prefix="athan-fleurs-"))
        cleanup_dirs.append(work_dir)
        return load_fleurs(
            args.fleurs, limit=args.limit, split=args.fleurs_split, work_dir=work_dir
        )
    if args.manifest:
        return load_manifest(args.manifest, limit=args.limit)
    if args.audio_dir:
        return load_audio_dir(args.audio_dir, limit=args.limit)
    raise SystemExit(
        "no input: pass --manifest FILE, --audio-dir DIR or --fleurs CONFIG"
    )


def _model_name(args: argparse.Namespace) -> str:
    if args.backend == "mlx":
        return Path(args.model_dir).name if args.model_dir else DEFAULT_MODEL_DIR.name
    if args.backend == "http":
        return args.asr_url or ""
    return args.athan_url or ""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m eval.benchmark_asr",
        description=(
            "Compare ASR model variants on Burmese/English audio: CER, WER, "
            "sentence exact match, RTF and silence-hallucination rate."
        ),
        epilog=EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--manifest", type=Path, metavar="PATH",
        help="JSONL/TSV/CSV manifest with rows {audio, text, duration?}",
    )
    source.add_argument(
        "--audio-dir", type=Path, metavar="DIR",
        help="directory of <name>.wav + <name>.txt pairs",
    )
    source.add_argument(
        "--fleurs", metavar="CONFIG",
        help="load FLEURS Burmese from google/fleurs (config e.g. my_mm); "
             "needs the optional datasets package",
    )
    parser.add_argument(
        "--fleurs-split", default="test", metavar="SPLIT",
        help="FLEURS split for --fleurs (default: test)",
    )
    parser.add_argument(
        "--backend", choices=("mlx", "http", "hmatsu", "athan"), default="mlx",
        help="ASR backend (default: mlx)",
    )
    parser.add_argument(
        "--model-dir", metavar="DIR",
        help="MLX model directory (default: model/Raj-1.7B)",
    )
    parser.add_argument(
        "--asr-url", metavar="URL",
        help="llama.cpp/OpenAI-compatible ASR base URL for --backend http",
    )
    parser.add_argument(
        "--hmatsu-url", "--athan-url", metavar="URL", dest="athan_url",
        help="Hmatsu server URL for --backend hmatsu (--athan-url is a legacy alias)",
    )
    parser.add_argument(
        "--token", metavar="TOKEN",
        help="bearer token for --backend hmatsu/athan",
    )
    parser.add_argument(
        "--limit", type=int, metavar="N",
        help="evaluate at most N items (0 = all)",
    )
    parser.add_argument(
        "--out", type=Path, metavar="PATH",
        help="Markdown summary path (appends when --label is set and the file exists)",
    )
    parser.add_argument(
        "--csv", type=Path, metavar="PATH",
        help="per-file CSV path (default: next to --out)",
    )
    parser.add_argument(
        "--label", metavar="NAME",
        help="tag this run (e.g. Raj-1.7B, Raj-0.6B, Dolphin) for comparison",
    )
    parser.add_argument(
        "--silence-count", type=int, default=2, metavar="N",
        help="synthesize N silence clips for hallucination checks "
             "(default: 2, i.e. 5 s and 30 s; 0 disables)",
    )
    parser.add_argument(
        "--timeout", type=float, default=600.0, metavar="SEC",
        help="HTTP timeout per request for http/athan backends (default: 600)",
    )
    parser.add_argument(
        "--case-sensitive", action="store_true",
        help="keep English case in CER/WER (default: case-insensitive)",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 0:
        parser.error("--limit must be >= 0")
    if args.silence_count < 0:
        parser.error("--silence-count must be >= 0")

    cleanup_dirs: List[Path] = []
    try:
        items = collect_items(args, cleanup_dirs)
        if not items:
            print("error: no audio items to evaluate", file=sys.stderr)
            return 1
        backend = make_backend(args)
        try:
            result = run_benchmark(
                items, backend,
                silence_count=args.silence_count,
                progress=True,
                case_sensitive=args.case_sensitive,
            )
        finally:
            backend.close()

        model = _model_name(args)
        summary = summarize(result, label=args.label, backend=args.backend, model=model)
        markdown = render_markdown(summary)
        append = bool(args.label and args.out and Path(args.out).exists())
        if args.out:
            write_markdown(args.out, markdown, append=append)
            print(f"wrote {args.out}")
        else:
            print(markdown)

        if args.csv:
            csv_path = Path(args.csv)
        elif args.out:
            csv_path = Path(args.out).with_suffix(".csv")
        else:
            csv_path = None
        if csv_path:
            write_csv(
                result.rows, csv_path, label=args.label,
                backend=args.backend, model=model, append=append,
            )
            print(f"wrote {csv_path}")

        return 0 if summary["evaluated"] else 1
    finally:
        for directory in cleanup_dirs:
            shutil.rmtree(directory, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
