"""Optional speaker diarization for Hmatsu's Mac recorder (pyannote.audio).

Off unless ALL of these hold:
  * ``HMATSU_DIARIZE=1`` (legacy ``ATHAN_DIARIZE=1`` also works)
  * a Hugging Face token in ``HF_TOKEN`` or ``HUGGINGFACE_TOKEN`` (accept the
    model terms on the model page first)
  * ``pyannote.audio`` is installed

Install (Mac)::

    pip install pyannote.audio      # also needs ffmpeg on PATH

Model: ``pyannote/speaker-diarization-community-1`` (override with
``DIARIZE_MODEL``). Nothing heavy is imported at module import time; the
pipeline is loaded lazily and cached for the life of the process.
"""
import os
import threading

DEFAULT_MODEL = "pyannote/speaker-diarization-community-1"

_PIPELINE = None
_PIPELINE_MODEL = None
_PIPELINE_LOCK = threading.Lock()

_TRUTHY = ("1", "true", "yes", "on")


def _hf_token():
    return (os.environ.get("HF_TOKEN")
            or os.environ.get("HUGGINGFACE_TOKEN") or "").strip()


def enabled():
    return (os.environ.get("HMATSU_DIARIZE") or os.environ.get("ATHAN_DIARIZE") or "").strip().lower() in _TRUTHY


def model_id():
    return (os.environ.get("DIARIZE_MODEL") or "").strip() or DEFAULT_MODEL


def available():
    """True only when enabled, a HF token is set and pyannote.audio imports."""
    if not enabled() or not _hf_token():
        return False
    try:
        import pyannote.audio  # noqa: F401
    except Exception:
        return False
    return True


def _get_pipeline():
    global _PIPELINE, _PIPELINE_MODEL
    model = model_id()
    with _PIPELINE_LOCK:
        if _PIPELINE is not None and _PIPELINE_MODEL == model:
            return _PIPELINE
        from pyannote.audio import Pipeline
        token = _hf_token()
        try:
            pipeline = Pipeline.from_pretrained(model, token=token)
        except TypeError:
            # Older pyannote/huggingface_hub used use_auth_token=.
            pipeline = Pipeline.from_pretrained(model, use_auth_token=token)
        _PIPELINE, _PIPELINE_MODEL = pipeline, model
        return pipeline


def diarize_file(path, num_speakers=None):
    """Diarize one audio file; returns [{start, end, speaker}] sorted by time.

    Raises RuntimeError with a clear message when diarization is unavailable.
    """
    if not enabled():
        raise RuntimeError("Diarization is off: set HMATSU_DIARIZE=1 (legacy ATHAN_DIARIZE also works) to enable it.")
    if not _hf_token():
        raise RuntimeError(
            "Diarization needs a Hugging Face token: set HF_TOKEN (or "
            "HUGGINGFACE_TOKEN) after accepting the model terms.")
    if not available():
        raise RuntimeError(
            "Diarization needs pyannote.audio: pip install pyannote.audio "
            "(and make sure ffmpeg is on PATH).")
    pipeline = _get_pipeline()
    kwargs = {}
    if num_speakers:
        kwargs["num_speakers"] = int(num_speakers)
    output = pipeline(str(path), **kwargs)
    # community-1 returns a DiarizeOutput; older pipelines return an Annotation.
    annotation = getattr(output, "speaker_diarization", None)
    if annotation is None:
        annotation = output
    turns = []
    for turn, _track, speaker in annotation.itertracks(yield_label=True):
        turns.append({"start": round(float(turn.start), 2),
                      "end": round(float(turn.end), 2),
                      "speaker": str(speaker)})
    turns.sort(key=lambda t: (t["start"], t["end"]))
    return turns


def assign_speakers(segments, turns):
    """Return copies of segments with their dominant overlapping speaker.

    ``speaker`` is the label with the largest time overlap with the segment,
    or None when no diarization turn overlaps. Ties go to the earliest turn,
    then to the label, so the result is deterministic. Segments are dicts with
    ``start_sec``/``duration_sec``; turns are ``{start, end, speaker}``.
    """
    clean_turns = []
    for t in turns or []:
        start = float(t.get("start") or 0.0)
        end = float(t.get("end") or 0.0)
        if end > start:
            clean_turns.append((start, end, str(t.get("speaker") or "")))
    out = []
    for seg in segments or []:
        start = float(seg.get("start_sec") or 0.0)
        end = start + float(seg.get("duration_sec") or 0.0)
        overlap = {}
        first_start = {}
        for turn_start, turn_end, label in clean_turns:
            lo, hi = max(start, turn_start), min(end, turn_end)
            if hi <= lo:
                continue
            overlap[label] = overlap.get(label, 0.0) + (hi - lo)
            first_start.setdefault(label, turn_start)
        speaker = None
        if overlap:
            speaker = sorted(overlap,
                             key=lambda k: (-overlap[k], first_start[k], k))[0]
        copy = dict(seg)
        copy["speaker"] = speaker
        out.append(copy)
    return out
