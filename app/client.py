"""Upload a finished session (metadata + transcript) to the Railway server."""
import json
import os
import urllib.error
import urllib.request
from pathlib import Path


def upload_session(server_url: str, session_dir: Path, api_token: str = "") -> dict:
    meta = json.loads((session_dir / "session.json").read_text(encoding="utf-8"))
    transcript = json.loads((session_dir / "transcript.json").read_text(encoding="utf-8"))
    text_path = session_dir / "transcript.txt"
    payload = {
        "title": meta.get("title", ""),
        "subject": meta.get("subject", ""),
        "class_group": meta.get("class_group", ""),
        "started_at": meta.get("started_at", ""),
        "duration_sec": transcript.get("total_audio_sec", meta.get("total_audio_sec", 0)),
        "transcript_text": text_path.read_text(encoding="utf-8") if text_path.exists() else transcript.get("full_text", ""),
        "segments": transcript.get("segments", []),
        # Lets the server dedupe retries of the same upload (no duplicate
        # Notion pages / Telegram messages if you re-run `upload`).
        "client_session_id": session_dir.name,
    }
    token = api_token or os.environ.get("HMATSU_API_TOKEN") or os.environ.get("ATHAN_API_TOKEN") or os.environ.get("API_TOKEN") or ""
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    url = server_url.rstrip("/") + "/api/sessions"
    req = urllib.request.Request(
        url, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        raise RuntimeError(f"server returned HTTP {e.code}: {body}") from e
