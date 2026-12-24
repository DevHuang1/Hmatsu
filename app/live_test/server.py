#!/usr/bin/env python3
"""Raj Live Test — tiny local server.

Serves index.html and exposes POST /transcribe (raw WAV body -> JSON).
Model is loaded once with mlx-qwen3-asr's Session API.
Run with the raj-venv interpreter:
    raj-venv/bin/python raj-live/server.py [--port 8765]
"""
import argparse
import hmac
import json
import os
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parents[1] / "model" / "Raj-1.7B" / "mlx"
MAX_UPLOAD = 50 * 1024 * 1024  # 50 MB
MAX_STRUCTURE = 5 * 1024 * 1024  # 5 MB of transcript JSON

# Reuse the main Hmatsu server's AI structuring (OpenRouter etc.). Importing
# it also loads the project .env into this process (dev convenience; the
# key itself is never sent to the browser — /health only reports a boolean).
sys.path.insert(0, str(HERE.parents[1] / "server"))
try:
    import server as hmatsu_server
except Exception:
    hmatsu_server = None

session = None
load_seconds = None

# Per-IP fixed-window rate limiting (same scheme as server/server.py).
_RATE_LOCK = threading.Lock()
_RATE_HITS = {}


def _rate_record(key, limit, window=60):
    now = time.time()
    with _RATE_LOCK:
        hits = [t for t in _RATE_HITS.get(key, []) if now - t < window]
        hits.append(now)
        _RATE_HITS[key] = hits
        return len(hits) > limit


def load_model():
    global session, load_seconds
    try:
        from mlx_qwen3_asr import Session
    except ImportError as exc:
        raise SystemExit(
            "This local model server needs Apple Silicon macOS (MLX).\n"
            "On Windows, open the hosted Hmatsu web app in a browser instead."
        ) from exc

    t0 = time.time()
    session = Session(model=str(MODEL_DIR))
    load_seconds = round(time.time() - t0, 2)
    print(f"Model loaded from {MODEL_DIR} in {load_seconds}s", flush=True)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # keep console tidy
        print(f"{self.command} {self.path} - {fmt % args}", flush=True)

    def _json(self, obj, status=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _client_ip(self):
        xff = (self.headers.get("X-Forwarded-For") or "").split(",")[0].strip()
        return xff or (self.client_address[0] if self.client_address else "?")

    def _authorized(self):
        # Local dev: open unless API_TOKEN is set (same value the UI sends).
        token = os.environ.get("API_TOKEN")
        if not token:
            return True
        given = self.headers.get("X-API-Key") or ""
        auth = self.headers.get("Authorization") or ""
        return hmac.compare_digest(given, token) or \
            hmac.compare_digest(auth, f"Bearer {token}")

    def _guard(self):
        """Auth + rate limit for /transcribe and /structure."""
        limit = 120 if self.path == "/transcribe" else 60
        if _rate_record(f"{self.path}:{self._client_ip()}", limit, 60):
            self._json({"error": "rate limit exceeded — slow down"}, 429)
            return False
        if not self._authorized():
            if _rate_record(f"authfail:{self._client_ip()}", 10, 60):
                self._json({"error": "too many failed attempts — try again in a minute"}, 429)
            else:
                self._json({"error": "unauthorized"}, 401)
            return False
        return True

    _CSP = ("default-src 'self'; script-src 'self' 'unsafe-inline'; "
            "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
            "font-src 'self' https://fonts.gstatic.com data:; "
            "img-src 'self' data: blob:; media-src 'self' blob:; "
            "connect-src 'self' https: http:; worker-src 'self'; "
            "manifest-src 'self'; frame-ancestors 'none'; base-uri 'self'")

    # Static UI files served from HERE: path -> (name, content type, cache).
    _STATIC = {
        "/": ("index.html", "text/html; charset=utf-8", "no-cache"),
        "/index.html": ("index.html", "text/html; charset=utf-8", "no-cache"),
        "/manifest.webmanifest": ("manifest.webmanifest",
                                  "application/manifest+json; charset=utf-8",
                                  "public, max-age=86400"),
        "/sw.js": ("sw.js", "text/javascript; charset=utf-8", "no-store"),
        "/recorder-worklet.js": ("recorder-worklet.js",
                                 "text/javascript; charset=utf-8",
                                 "public, max-age=3600"),
        "/icon.svg": ("icon.svg", "image/svg+xml", "public, max-age=86400"),
    }

    def _send_static(self, path):
        """Serve one whitelisted UI file from HERE, or a JSON 404."""
        name, content_type, cache = self._STATIC[path]
        try:
            data = (HERE / name).read_bytes()
            st = (HERE / name).stat()
            etag = f'"{st.st_size:x}-{st.st_mtime_ns:x}"'
        except OSError:
            self._json({"error": "not found", "expected": name}, 404)
            return
        inm = {part.strip().removeprefix("W/").strip()
               for part in (self.headers.get("If-None-Match") or "").split(",")
               if part.strip()}
        if etag in inm or "*" in inm:
            self.send_response(304)
            self.send_header("ETag", etag)
            self.send_header("Cache-Control", cache)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("ETag", etag)
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", self._CSP)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in self._STATIC:
            self._send_static(path)
        elif path == "/favicon.ico":
            self.send_response(204)
            self.send_header("Cache-Control", "public, max-age=86400")
            self.end_headers()
        elif path == "/health":
            self._json({
                "ok": session is not None,
                "model": str(MODEL_DIR),
                "load_seconds": load_seconds,
                "llm": bool(os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")),
                "ai_model": os.environ.get("LLM_MODEL") or "gpt-4o-mini",
                "auth_required": bool(os.environ.get("API_TOKEN")),
            })
        else:
            self._json({"error": "not found"}, 404)

    def _handle_structure(self):
        """POST /structure {text, title?, subject?} -> structured notes JSON.

        Delegates to the main Hmatsu server's llm_structure (OpenRouter /
        any OpenAI-compatible API from .env / environment), with its
        extractive fallback. Localhost dev tool only.
        """
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > MAX_STRUCTURE:
            self._json({"error": f"bad payload size: {length}"}, 400)
            return
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception:
            self._json({"error": "invalid JSON"}, 400)
            return
        text = (payload.get("text") or "").strip()
        if not text:
            self._json({"error": "empty transcript text"}, 400)
            return
        sess = {
            "title": str(payload.get("title") or "Live test session"),
            "subject": str(payload.get("subject") or ""),
            "transcript_text": text,
        }
        if hmatsu_server is None:
            self._json({"error": "AI structuring module unavailable (server/server.py import failed)"}, 503)
            return
        try:
            # Same pipeline as the server: correct ASR errors first, then
            # structure. cleaned_text is returned for the UI to display.
            structured, clean_text, clean_meta = hmatsu_server.structure_with_cleanup(sess)
            structured["cleaned_text"] = clean_text or ""
        except Exception as e:
            structured = hmatsu_server.fallback_structure(sess)
            structured["error"] = f"AI structuring failed ({e}); used fallback"
            structured["cleaned_text"] = ""
            structured["transcript_cleanup"] = {"status": "error", "detail": str(e)}
        self._json(structured)

    def do_POST(self):
        if self.path in ("/structure", "/transcribe") and not self._guard():
            return
        if self.path == "/structure":
            self._handle_structure()
            return
        if self.path != "/transcribe":
            self._json({"error": "not found"}, 404)
            return
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > MAX_UPLOAD:
            self._json({"error": f"bad upload size: {length}"}, 400)
            return
        data = self.rfile.read(length)
        if not data[:4] == b"RIFF":
            self._json({"error": "expected a WAV file (RIFF header missing)"}, 400)
            return
        t0 = time.time()
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as f:
                f.write(data)
                f.flush()
                result = session.transcribe(f.name)
        except Exception as e:  # surface model errors to the page
            self._json({"error": f"transcription failed: {e}"}, 500)
            return
        self._json({
            "text": result.text or "",
            "language": result.language,
            "seconds": round(time.time() - t0, 2),
            "audio_bytes": length,
        })


def main():
    parser = argparse.ArgumentParser(description="Raj Live Test server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    load_model()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Raj Live Test ready at http://{args.host}:{args.port}/  (Ctrl-C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
