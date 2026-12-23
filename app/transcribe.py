"""Transcribe a session's WAV segments (or a single WAV file) with local Raj MLX.

Optional speaker diarization (see app/diarize.py) is off by default: set
HMATSU_DIARIZE=1 (legacy ATHAN_DIARIZE=1 also works), HF_TOKEN and install pyannote.audio to label each segment
with its dominant speaker.
"""
import json
import os
import sys
import tempfile
import time
import wave
from datetime import datetime
from pathlib import Path

from . import diarize
from .capture import wav_duration_sec

# The pure-Python VAD lives next to the server code (no numpy needed there).
_SERVER_DIR = Path(__file__).resolve().parents[1] / "server"


def _load_vad():
    """Import server/vad.py, or None when unavailable.

    Tries an already-importable `vad` first (server/ on sys.path), then adds
    the repo's server dir itself so this works from any cwd.
    """
    try:
        import vad
        if hasattr(vad, "analyze_wav"):
            return vad
    except ImportError:
        pass
    if str(_SERVER_DIR) not in sys.path:
        sys.path.insert(0, str(_SERVER_DIR))
    try:
        import vad
        return vad if hasattr(vad, "analyze_wav") else None
    except ImportError:
        return None


def _vad_enabled() -> bool:
    raw = (os.environ.get("ASR_VAD") or "").strip().lower()
    return raw not in ("0", "false", "no", "off")


def fmt_ts(sec: float) -> str:
    m, s = divmod(int(sec), 60)
    return f"{m:02d}:{s:02d}"


def collect_session_files(session_dir: Path):
    audio_dir = session_dir / "audio"
    if audio_dir.is_dir():
        return sorted(audio_dir.glob("*.wav"))
    return sorted(session_dir.glob("*.wav"))


def _combined_wav(files, dest: Path):
    """Concatenate WAV files into dest; None when their formats differ."""
    params = None
    frames = []
    for f in files:
        with wave.open(str(f), "rb") as w:
            fmt = (w.getnchannels(), w.getsampwidth(), w.getframerate())
            if params is None:
                params = fmt
            elif fmt != params:
                return None
            frames.append(w.readframes(w.getnframes()))
    if params is None:
        return None
    with wave.open(str(dest), "wb") as out:
        out.setnchannels(params[0])
        out.setsampwidth(params[1])
        out.setframerate(params[2])
        for frame in frames:
            out.writeframes(frame)
    return dest


def _session_turns(files):
    """Diarize the whole session once (concatenated), or file by file.

    Returns [{start, end, speaker}] in seconds from the session start, or
    None when there is nothing to diarize. Raises on diarization errors.
    """
    if not files:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        combined = _combined_wav(files, Path(tmp) / "session.wav")
        if combined is not None:
            return diarize.diarize_file(combined)
    # Mixed formats: diarize each file and shift its turns by its offset.
    turns = []
    offset = 0.0
    for f in files:
        for t in diarize.diarize_file(f):
            turns.append({"start": round(t["start"] + offset, 2),
                          "end": round(t["end"] + offset, 2),
                          "speaker": t["speaker"]})
        offset += wav_duration_sec(f)
    return turns


def transcribe_files(model_dir: Path, files, out_dir: Path) -> dict:
    try:
        from mlx_qwen3_asr import Session
    except ImportError as exc:
        raise SystemExit(
            "Local transcription needs Apple Silicon macOS (the MLX runtime "
            "mlx_qwen3_asr is Apple-only).\n"
            "On Windows, open the hosted Hmatsu web app in a browser "
            "(cloud mode) instead — no local install is needed."
        ) from exc

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loading model from {model_dir} ...", flush=True)
    t0 = time.time()
    session = Session(model=str(model_dir))
    print(f"Model loaded in {time.time() - t0:.1f}s; transcribing {len(files)} file(s)...", flush=True)

    vad = _load_vad() if _vad_enabled() else None
    if vad is None:
        print("VAD unavailable/disabled; transcribing every file.", flush=True)
    diarize_on = diarize.available()

    segments = []
    offset = 0.0
    skipped_silent = 0
    skipped_silence_sec = 0.0
    t_start = time.time()
    for i, f in enumerate(files):
        dur = wav_duration_sec(f)
        silence = False
        if vad is not None:
            try:
                silence = not vad.analyze_wav(f.read_bytes())["has_speech"]
            except Exception as e:  # never skip real audio on a VAD error
                print(f"  VAD failed on {f.name} ({e}); transcribing it anyway", flush=True)
        if silence:
            # Keep the segment so indices/offsets stay stable, but don't pay
            # for the model on pure silence (it only hallucinates there).
            seg = {
                "index": i,
                "file": f.name,
                "start_sec": round(offset, 2),
                "duration_sec": round(dur, 2),
                "text": "",
                "language": None,
                "transcribe_seconds": 0.0,
            }
            segments.append(seg)
            skipped_silent += 1
            skipped_silence_sec += dur
            print(f"  [{fmt_ts(offset)}] {f.name}: (silence, skipped)", flush=True)
            offset += dur
            continue
        t1 = time.time()
        result = session.transcribe(str(f))
        text = (result.text or "").strip()
        seg = {
            "index": i,
            "file": f.name,
            "start_sec": round(offset, 2),
            "duration_sec": round(dur, 2),
            "text": text,
            "language": result.language,
            "transcribe_seconds": round(time.time() - t1, 2),
        }
        segments.append(seg)
        print(f"  [{fmt_ts(offset)}] {f.name}: {text[:80]}", flush=True)
        offset += dur

    diarization = None
    if diarize_on:
        try:
            turns = _session_turns(files)
            if turns is not None:
                segments = diarize.assign_speakers(segments, turns)
                speakers = sorted({s["speaker"] for s in segments if s.get("speaker")})
                diarization = {"model": diarize.model_id(), "speakers": speakers}
                print(f"  Diarization: {len(turns)} turn(s), "
                      f"{len(speakers)} speaker(s) {speakers}", flush=True)
        except Exception as e:  # optional feature: never lose the transcript
            print(f"  Diarization failed ({e}); continuing without speakers",
                  flush=True)
    lines = []
    for seg in segments:
        if not seg["text"]:
            continue
        speaker = seg.get("speaker")
        prefix = f"({speaker}) " if speaker else ""
        lines.append(f"[{fmt_ts(seg['start_sec'])}] {prefix}{seg['text']}")

    payload = {
        "model": str(model_dir),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "total_audio_sec": round(offset, 2),
        "transcribe_seconds": round(time.time() - t_start, 2),
        "segments": segments,
        "full_text": "\n".join(s["text"] for s in segments if s["text"]),
        "skipped_silent_files": skipped_silent,
        "skipped_silence_sec": round(skipped_silence_sec, 2),
    }
    if diarization is not None:
        payload["diarization"] = diarization
    (out_dir / "transcript.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "transcript.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {out_dir / 'transcript.txt'} and transcript.json "
          f"({payload['transcribe_seconds']}s for {payload['total_audio_sec']}s audio"
          + (f", skipped {skipped_silent} silent file(s)" if skipped_silent else "") + ")")
    return payload
