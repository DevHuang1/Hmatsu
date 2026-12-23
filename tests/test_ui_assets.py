"""Tests for the PWA shell assets and static UI serving.

Run from the repository root:
    python3 -m unittest discover -s tests -v
"""
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
LIVE_DIR = REPO_ROOT / "app" / "live_test"
ENV_KEYS = ("UI_PATH", "DATA_DIR", "DATABASE_URL", "API_TOKEN")


def load_module(name, path):
    saved_no_dotenv = os.environ.get("ATHAN_NO_DOTENV")
    os.environ["ATHAN_NO_DOTENV"] = "1"
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        if saved_no_dotenv is None:
            os.environ.pop("ATHAN_NO_DOTENV", None)
        else:
            os.environ["ATHAN_NO_DOTENV"] = saved_no_dotenv


def http_get(base, path, headers=None):
    request = urllib.request.Request(base + path, headers=headers or {})
    try:
        with urllib.request.urlopen(request, timeout=15) as resp:
            return resp.status, resp.headers, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, err.headers, err.read()


def save_env():
    return {key: os.environ.get(key) for key in ENV_KEYS}


def restore_env(saved):
    for key, value in saved.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


def make_ui_dir(root):
    """A UI directory with the real shell assets plus a dummy worklet."""
    ui = root / "ui"
    ui.mkdir()
    shutil.copy(LIVE_DIR / "index.html", ui / "index.html")
    for name in ("manifest.webmanifest", "sw.js", "icon.svg"):
        shutil.copy(LIVE_DIR / name, ui / name)
    (ui / "recorder-worklet.js").write_text("// dummy AudioWorklet\n", encoding="utf-8")
    return ui


class MainServerUITests(unittest.TestCase):
    """server/server.py: whitelisted UI assets, headers and auth."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.ui_dir = make_ui_dir(root)

        cls.saved_env = save_env()
        os.environ["UI_PATH"] = str(cls.ui_dir / "index.html")
        os.environ["DATA_DIR"] = str(root / "data")
        # Empty rather than absent so a stray .env cannot re-add them.
        os.environ["DATABASE_URL"] = ""
        os.environ["API_TOKEN"] = ""

        cls.server = load_module("athan_server_ui_test",
                                 REPO_ROOT / "server" / "server.py")

        class QuietHandler(cls.server.Handler):
            def log_message(self, fmt, *args):
                pass

        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), QuietHandler)
        cls.base = "http://127.0.0.1:%d" % cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.thread.join(timeout=5)
        restore_env(cls.saved_env)
        cls.tmp.cleanup()

    def test_index_page_and_csp(self):
        status, headers, body = http_get(self.base, "/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", headers.get("Content-Type"))
        self.assertEqual(headers.get("Cache-Control"), "no-store")
        self.assertEqual(headers.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(headers.get("X-Frame-Options"), "DENY")
        csp = headers.get("Content-Security-Policy") or ""
        for directive in (
                "default-src 'self'", "worker-src 'self'", "manifest-src 'self'",
                "connect-src 'self' https: http:", "media-src 'self' blob:",
                "frame-ancestors 'none'", "base-uri 'self'"):
            with self.subTest(directive=directive):
                self.assertIn(directive, csp)
        self.assertIn(b"<html", body.lower())

    def test_manifest_asset(self):
        status, headers, body = http_get(self.base, "/manifest.webmanifest")
        self.assertEqual(status, 200)
        self.assertEqual(headers.get("Content-Type"),
                         "application/manifest+json; charset=utf-8")
        self.assertEqual(headers.get("X-Content-Type-Options"), "nosniff")
        manifest = json.loads(body.decode("utf-8"))
        self.assertEqual(manifest["name"], "Hmatsu")
        self.assertEqual(manifest["short_name"], "Hmatsu")
        self.assertEqual(manifest["start_url"], "/")
        self.assertEqual(manifest["scope"], "/")
        self.assertEqual(manifest["display"], "standalone")
        self.assertTrue(manifest["description"])
        self.assertRegex(manifest["background_color"], r"^#[0-9a-fA-F]{6}$")
        self.assertRegex(manifest["theme_color"], r"^#[0-9a-fA-F]{6}$")
        self.assertTrue(any(
            icon.get("src") == "/icon.svg"
            and icon.get("type") == "image/svg+xml"
            and icon.get("sizes") == "any"
            and "maskable" in icon.get("purpose", "")
            for icon in manifest["icons"]))

    def test_service_worker_asset(self):
        status, headers, body = http_get(self.base, "/sw.js")
        self.assertEqual(status, 200)
        self.assertEqual(headers.get("Content-Type"),
                         "text/javascript; charset=utf-8")
        self.assertEqual(headers.get("Cache-Control"), "no-store")
        self.assertIn(b"addEventListener", body)
        self.assertIn(b"install", body)

    def test_icon_asset(self):
        status, headers, body = http_get(self.base, "/icon.svg")
        self.assertEqual(status, 200)
        self.assertEqual(headers.get("Content-Type"), "image/svg+xml")
        self.assertIn(b"<svg", body)

    def test_recorder_worklet_asset(self):
        status, headers, body = http_get(self.base, "/recorder-worklet.js")
        self.assertEqual(status, 200)
        self.assertEqual(headers.get("Content-Type"),
                         "text/javascript; charset=utf-8")
        self.assertIn(b"dummy AudioWorklet", body)

    def test_missing_asset_is_a_graceful_404(self):
        worklet = self.ui_dir / "recorder-worklet.js"
        worklet.unlink()
        try:
            status, headers, body = http_get(self.base, "/recorder-worklet.js")
        finally:
            worklet.write_text("// dummy AudioWorklet\n", encoding="utf-8")
        self.assertEqual(status, 404)
        self.assertEqual(headers.get("Content-Type"),
                         "application/json; charset=utf-8")
        self.assertIn("error", json.loads(body.decode("utf-8")))

    def test_path_traversal_is_refused(self):
        for path in ("/../server.py", "/..%2Fserver.py", "/%2e%2e/server.py",
                     "/server.py", "/ui/manifest.webmanifest"):
            with self.subTest(path=path):
                status, _headers, body = http_get(self.base, path)
                self.assertEqual(status, 404)
                self.assertNotIn(b"def do_GET", body)

    def test_favicon_returns_204(self):
        status, _headers, body = http_get(self.base, "/favicon.ico")
        self.assertEqual(status, 204)
        self.assertEqual(body, b"")

    def test_health_is_public(self):
        status, _headers, body = http_get(self.base, "/health")
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(body.decode("utf-8"))["ok"])

    def test_api_auth_still_enforced(self):
        saved = os.environ.get("API_TOKEN")
        os.environ["API_TOKEN"] = "test-token-123"
        try:
            status, _headers, _body = http_get(self.base, "/api/sessions")
            self.assertEqual(status, 401)
            status, _headers, body = http_get(
                self.base, "/api/sessions",
                headers={"Authorization": "Bearer test-token-123"})
            self.assertEqual(status, 200)
            self.assertIn("sessions", json.loads(body.decode("utf-8")))
            # The shell assets stay public even when a token is configured.
            status, _headers, _body = http_get(self.base, "/sw.js")
            self.assertEqual(status, 200)
        finally:
            if saved is None:
                os.environ.pop("API_TOKEN", None)
            else:
                os.environ["API_TOKEN"] = saved


class LiveServerStaticTests(unittest.TestCase):
    """app/live_test/server.py: same static assets from HERE."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.ui_dir = make_ui_dir(root)

        cls.saved_env = save_env()
        os.environ["DATA_DIR"] = str(root / "data")
        os.environ["DATABASE_URL"] = ""
        os.environ["API_TOKEN"] = ""

        cls.live = load_module("athan_live_server_test",
                               REPO_ROOT / "app" / "live_test" / "server.py")
        cls.saved_here = cls.live.HERE
        cls.live.HERE = cls.ui_dir

        class QuietHandler(cls.live.Handler):
            def log_message(self, fmt, *args):
                pass

        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), QuietHandler)
        cls.base = "http://127.0.0.1:%d" % cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.thread.join(timeout=5)
        cls.live.HERE = cls.saved_here
        restore_env(cls.saved_env)
        cls.tmp.cleanup()

    def test_static_assets_and_headers(self):
        for path, content_type in (
                ("/manifest.webmanifest",
                 "application/manifest+json; charset=utf-8"),
                ("/sw.js", "text/javascript; charset=utf-8"),
                ("/recorder-worklet.js", "text/javascript; charset=utf-8"),
                ("/icon.svg", "image/svg+xml")):
            with self.subTest(path=path):
                status, headers, body = http_get(self.base, path)
                self.assertEqual(status, 200)
                self.assertEqual(headers.get("Content-Type"), content_type)
                self.assertTrue(body)
                self.assertEqual(headers.get("X-Content-Type-Options"), "nosniff")
        _status, headers, _body = http_get(self.base, "/sw.js")
        self.assertEqual(headers.get("Cache-Control"), "no-store")

    def test_index_csp_allows_worker_and_manifest(self):
        status, headers, body = http_get(self.base, "/")
        self.assertEqual(status, 200)
        self.assertEqual(headers.get("Cache-Control"), "no-store")
        csp = headers.get("Content-Security-Policy") or ""
        self.assertIn("worker-src 'self'", csp)
        self.assertIn("manifest-src 'self'", csp)
        self.assertIn(b"<html", body.lower())

    def test_missing_file_is_404(self):
        worklet = self.ui_dir / "recorder-worklet.js"
        worklet.unlink()
        try:
            status, _headers, body = http_get(self.base, "/recorder-worklet.js")
        finally:
            worklet.write_text("// dummy AudioWorklet\n", encoding="utf-8")
        self.assertEqual(status, 404)
        self.assertIn("error", json.loads(body.decode("utf-8")))

    def test_unknown_path_is_404(self):
        status, _headers, body = http_get(self.base, "/../server.py")
        self.assertEqual(status, 404)
        self.assertNotIn(b"def do_GET", body)


if __name__ == "__main__":
    unittest.main()
