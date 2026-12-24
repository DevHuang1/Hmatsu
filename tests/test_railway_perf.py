"""Tests for Railway performance paths (stdlib unittest only).

Covers:
  * gzip + in-memory caching for UI assets and large JSON responses,
  * HTTP/1.1 keepalive on the main server,
  * ASR HTTP keepalive reuse and connection-pool retry/error mapping,
  * ASR concurrency default aligned with the llama.cpp server's 4 slots,
  * Postgres connection pooling (with a fake psycopg module; no DB needed).

Run from the repo root:  python3 -m unittest discover -s tests -v
"""
import gzip
import http.client
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import threading
import types
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
LIVE_DIR = ROOT / "app" / "live_test"
sys.path.insert(0, str(ROOT / "server"))

_ENV_KEYS = ("DATA_DIR", "DATABASE_URL", "UI_PATH", "API_TOKEN",
             "ASR_CONCURRENCY", "DB_POOL_SIZE", "DB_POOL_IDLE_SEC",
             "DB_POOL_PING_SEC")


def load_server_module(name, tmpdir, ui_path=None):
    """Import server/server.py with isolated env (no .env, no Postgres)."""
    saved_env = {key: os.environ.get(key) for key in _ENV_KEYS}
    saved_cwd = os.getcwd()
    try:
        os.environ["DATA_DIR"] = str(tmpdir)
        os.environ["DATABASE_URL"] = ""
        os.environ["API_TOKEN"] = ""
        if ui_path is not None:
            os.environ["UI_PATH"] = str(ui_path)
        else:
            os.environ.pop("UI_PATH", None)
        for key in ("ASR_CONCURRENCY", "DB_POOL_SIZE", "DB_POOL_IDLE_SEC",
                    "DB_POOL_PING_SEC"):
            os.environ.pop(key, None)
        saved_no_dotenv = os.environ.get("ATHAN_NO_DOTENV")
        os.environ["ATHAN_NO_DOTENV"] = "1"
        os.chdir(tmpdir)  # never read a developer's .env into the test env
        spec = importlib.util.spec_from_file_location(name, ROOT / "server" / "server.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        finally:
            if saved_no_dotenv is None:
                os.environ.pop("ATHAN_NO_DOTENV", None)
            else:
                os.environ["ATHAN_NO_DOTENV"] = saved_no_dotenv
        return module
    finally:
        os.chdir(saved_cwd)
        for key, value in saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def make_ui_dir(root):
    ui = root / "ui"
    ui.mkdir()
    shutil.copy(LIVE_DIR / "index.html", ui / "index.html")
    for name in ("manifest.webmanifest", "sw.js", "icon.svg"):
        shutil.copy(LIVE_DIR / name, ui / name)
    (ui / "recorder-worklet.js").write_text("// dummy AudioWorklet\n", encoding="utf-8")
    return ui


def http_get(base, path, headers=None):
    request = urllib.request.Request(base + path, headers=headers or {})
    try:
        with urllib.request.urlopen(request, timeout=15) as resp:
            return resp.status, resp.headers, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, err.headers, err.read()


class GzipAndKeepaliveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.ui_dir = make_ui_dir(root)
        cls.server = load_server_module("athan_railway_ui_test", root,
                                        ui_path=cls.ui_dir / "index.html")

        class QuietHandler(cls.server.Handler):
            def log_message(self, fmt, *args):
                pass

        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), QuietHandler)
        cls.host, cls.port = cls.httpd.server_address
        cls.base = "http://127.0.0.1:%d" % cls.port
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.thread.join(timeout=5)
        cls.server._STATIC_CACHE.clear()
        cls.tmp.cleanup()

    def test_index_is_gzipped_when_accepted(self):
        index_bytes = (self.ui_dir / "index.html").read_bytes()
        status, headers, body = http_get(self.base, "/", {"Accept-Encoding": "gzip"})
        self.assertEqual(status, 200)
        self.assertEqual(headers.get("Content-Encoding"), "gzip")
        self.assertEqual(headers.get("Vary"), "Accept-Encoding")
        self.assertEqual(int(headers.get("Content-Length")), len(body))
        self.assertLess(len(body), len(index_bytes) // 2)
        self.assertEqual(gzip.decompress(body), index_bytes)
        # Security headers still present on the compressed response.
        self.assertEqual(headers.get("Cache-Control"), "no-cache")
        self.assertTrue(headers.get("ETag"))
        self.assertIn("default-src 'self'", headers.get("Content-Security-Policy") or "")

    def test_index_identity_without_gzip_header(self):
        index_bytes = (self.ui_dir / "index.html").read_bytes()
        status, headers, body = http_get(self.base, "/")
        self.assertEqual(status, 200)
        self.assertIsNone(headers.get("Content-Encoding"))
        self.assertEqual(headers.get("Vary"), "Accept-Encoding")
        self.assertEqual(int(headers.get("Content-Length")), len(body))
        self.assertEqual(body, index_bytes)

    def test_gzip_q_zero_is_not_compressed(self):
        status, headers, body = http_get(self.base, "/sw.js",
                                         {"Accept-Encoding": "gzip;q=0, *"})
        self.assertEqual(status, 200)
        self.assertIsNone(headers.get("Content-Encoding"))
        self.assertEqual(body, (self.ui_dir / "sw.js").read_bytes())
        self.assertTrue(self.server._accepts_gzip("gzip, deflate, br"))
        self.assertTrue(self.server._accepts_gzip("*;q=0.5"))
        self.assertFalse(self.server._accepts_gzip("identity"))
        self.assertFalse(self.server._accepts_gzip(""))

    def test_static_asset_cache_reuses_bytes(self):
        status, _headers, body = http_get(self.base, "/icon.svg")
        self.assertEqual(status, 200)
        # Second request serves the cached entry (still identical bytes).
        status2, _headers2, body2 = http_get(self.base, "/icon.svg",
                                             {"Accept-Encoding": "gzip"})
        self.assertEqual(status2, 200)
        self.assertEqual(gzip.decompress(body2), body)

    def test_large_json_is_gzipped_and_small_is_not(self):
        index_bytes = (self.ui_dir / "index.html").read_bytes()
        self.assertGreater(len(index_bytes), 4096)
        # Insert a session row with a long transcript into the temp SQLite DB.
        conn = self.server.db()
        try:
            conn.execute(
                "INSERT INTO sessions (id,title,subject,started_at,duration_sec,"
                "transcript_text,segments_json,status,created_at,updated_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                ("gziptest", "T", "S", "2026-01-01", 1.0,
                 "ဒီနေ့ သင်ခန်းစာ " * 800, "[]", "done", "2026-01-01", "2026-01-01"))
            conn.commit()
        finally:
            conn.close()
        status, headers, raw = http_get(self.base, "/api/sessions/gziptest",
                                        {"Accept-Encoding": "gzip"})
        self.assertEqual(status, 200)
        self.assertEqual(headers.get("Content-Encoding"), "gzip")
        self.assertIn("Accept-Encoding", headers.get("Vary") or "")
        plain = gzip.decompress(raw)
        self.assertEqual(json.loads(plain.decode("utf-8"))["id"], "gziptest")
        # Identity request gets the same JSON uncompressed.
        status2, headers2, plain2 = http_get(self.base, "/api/sessions/gziptest")
        self.assertEqual(status2, 200)
        self.assertIsNone(headers2.get("Content-Encoding"))
        self.assertEqual(plain, plain2)
        # The tiny status reply stays uncompressed even when gzip is offered.
        status3, headers3, small = http_get(self.base, "/api/sessions/gziptest/status",
                                            {"Accept-Encoding": "gzip"})
        self.assertEqual(status3, 200)
        self.assertIsNone(headers3.get("Content-Encoding"))
        self.assertEqual(json.loads(small.decode("utf-8"))["status"], "done")

    def test_http11_connection_is_reused(self):
        conn = http.client.HTTPConnection(self.host, self.port, timeout=10)
        try:
            conn.request("GET", "/health")
            r1 = conn.getresponse()
            body1 = r1.read()
            self.assertEqual(r1.status, 200)
            self.assertEqual(r1.version, 11)
            self.assertFalse(r1.will_close)
            sock1 = conn.sock
            self.assertIsNotNone(sock1)
            conn.request("GET", "/health")
            r2 = conn.getresponse()
            body2 = r2.read()
            self.assertEqual(r2.status, 200)
            self.assertEqual(json.loads(body2.decode("utf-8"))["ok"], True)
            self.assertIs(conn.sock, sock1, "server closed the keepalive connection")
            self.assertEqual(body1, body2)
        finally:
            conn.close()


class FakeAsrHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    connections = 0
    requests = 0
    statuses = []

    def setup(self):
        super().setup()
        type(self).connections += 1

    def log_message(self, fmt, *args):
        pass

    def do_POST(self):
        cls = type(self)
        cls.requests += 1
        length = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(length)
        if cls.statuses:
            status = cls.statuses.pop(0)
        else:
            status = 200
        if status == 200:
            payload = json.dumps({"text": "language Burmese<asr_text>hello"}).encode()
        else:
            payload = b'{"error":"busy"}'
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


class AsrPerformanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.server = load_server_module("athan_railway_asr_test", cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        self._drain_pool()
        FakeAsrHandler.connections = 0
        FakeAsrHandler.requests = 0
        FakeAsrHandler.statuses = []
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), FakeAsrHandler)
        self.httpd.daemon_threads = True
        host, port = self.httpd.server_address
        self.base = "http://127.0.0.1:%d" % port
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self._drain_pool()
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)

    def _drain_pool(self):
        with self.server._HTTP_POOL_LOCK:
            for conns in self.server._HTTP_POOL.values():
                for conn in conns:
                    try:
                        conn.close()
                    except Exception:
                        pass
            self.server._HTTP_POOL.clear()

    def test_asr_requests_reuse_one_keepalive_connection(self):
        first = self.server._asr_request_once(self.base, b"RIFF")
        second = self.server._asr_request_once(self.base, b"RIFF")
        self.assertEqual(first, ("hello", "Burmese"))
        self.assertEqual(second, ("hello", "Burmese"))
        self.assertEqual(FakeAsrHandler.requests, 2)
        self.assertEqual(FakeAsrHandler.connections, 1)

    def test_asr_error_status_maps_to_http_error_and_retries(self):
        FakeAsrHandler.statuses = [500, 200]
        with mock.patch.object(self.server.time, "sleep", return_value=None):
            result = self.server._asr_request(self.base, b"RIFF")
        self.assertEqual(result, ("hello", "Burmese"))
        self.assertEqual(FakeAsrHandler.requests, 2)
        # A non-retryable 4xx surfaces as HTTPError with the right code.
        FakeAsrHandler.statuses = [400]
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.server._asr_request_once(self.base, b"RIFF")
        self.assertEqual(ctx.exception.code, 400)

    def test_asr_concurrency_defaults_to_four_slots(self):
        saved = os.environ.pop("ASR_CONCURRENCY", None)
        try:
            self.assertEqual(self.server._asr_workers(), 4)
        finally:
            if saved is not None:
                os.environ["ASR_CONCURRENCY"] = saved
        with mock.patch.dict(os.environ, {"ASR_CONCURRENCY": "1"}):
            self.assertEqual(self.server._asr_workers(), 1)
        with mock.patch.dict(os.environ, {"ASR_CONCURRENCY": "99"}):
            self.assertEqual(self.server._asr_workers(), 4)
        with mock.patch.dict(os.environ, {"ASR_CONCURRENCY": "bad"}):
            self.assertEqual(self.server._asr_workers(), 4)


class FakeCursor:
    def __init__(self, raw):
        self.raw = raw

    def fetchone(self):
        return (1,)

    def fetchall(self):
        return []

    def close(self):
        pass


class FakeRawConn:
    def __init__(self, idx, dsn):
        self.idx = idx
        self.dsn = dsn
        self.closed = False
        self.calls = []
        self.rollbacks = 0
        self.commits = 0
        self.fail_execute = False
        self.fail_rollback = False

    def execute(self, sql, params=()):
        if self.fail_execute:
            raise RuntimeError("execute failed")
        self.calls.append((sql, params))
        return FakeCursor(self)

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1
        if self.fail_rollback:
            raise RuntimeError("rollback failed")

    def close(self):
        self.closed = True


class PostgresPoolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.server = load_server_module("athan_railway_pg_test", cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        srv = self.server
        self.dsn = "postgresql://fake/athan"
        self.raws = []
        self.connect_calls = []
        srv._PG_POOL.clear()
        self._saved_ready = dict(srv._DB_READY)
        srv._DB_READY.clear()
        srv._DB_READY[("pg", self.dsn)] = True  # schema already done

        def fake_connect(dsn, **kwargs):
            self.connect_calls.append((dsn, kwargs))
            raw = FakeRawConn(len(self.raws), dsn)
            self.raws.append(raw)
            return raw

        psycopg_mod = types.ModuleType("psycopg")
        rows_mod = types.ModuleType("psycopg.rows")
        rows_mod.dict_row = object()
        psycopg_mod.rows = rows_mod
        psycopg_mod.connect = fake_connect
        self._sys_modules = mock.patch.dict(
            sys.modules, {"psycopg": psycopg_mod, "psycopg.rows": rows_mod})
        self._sys_modules.start()
        self._patches = [
            mock.patch.object(srv, "DATABASE_URL", self.dsn),
            mock.patch.dict(os.environ, {"DB_POOL_SIZE": "8",
                                         "DB_POOL_IDLE_SEC": "300",
                                         "DB_POOL_PING_SEC": "30"}),
        ]
        for patch in self._patches:
            patch.start()

    def tearDown(self):
        for patch in reversed(self._patches):
            patch.stop()
        self._sys_modules.stop()
        self.server._PG_POOL.clear()
        self.server._DB_READY.clear()
        self.server._DB_READY.update(self._saved_ready)

    def _raw(self, conn):
        return conn.conn

    def test_connection_reused_after_close_and_rolled_back(self):
        c1 = self.server.db()
        raw1 = self._raw(c1)
        self.assertEqual(c1.execute("SELECT 1").fetchone(), (1,))
        c1.close()
        self.assertEqual(len(self.connect_calls), 1)
        self.assertGreaterEqual(raw1.rollbacks, 1)
        self.assertFalse(raw1.closed)
        c2 = self.server.db()
        self.assertIs(self._raw(c2), raw1)
        self.assertEqual(len(self.connect_calls), 1)
        c2.close()
        self.assertFalse(raw1.closed)

    def test_two_simultaneous_checkouts_get_distinct_connections(self):
        c1 = self.server.db()
        c2 = self.server.db()
        self.assertIsNot(self._raw(c1), self._raw(c2))
        self.assertEqual(len(self.connect_calls), 2)
        c1.close()
        c2.close()
        c3 = self.server.db()
        c4 = self.server.db()
        self.assertIsNot(self._raw(c3), self._raw(c4))
        self.assertEqual(len(self.connect_calls), 2)
        c3.close()
        c4.close()

    def test_pool_size_bounds_idle_connections(self):
        with mock.patch.dict(os.environ, {"DB_POOL_SIZE": "1"}):
            c1 = self.server.db()
            c2 = self.server.db()
            raw1, raw2 = self._raw(c1), self._raw(c2)
            c1.close()
            c2.close()
            self.assertFalse(raw1.closed)
            self.assertTrue(raw2.closed)
            c3 = self.server.db()
            self.assertIs(self._raw(c3), raw1)
            c3.close()

    def test_pool_can_be_disabled(self):
        with mock.patch.dict(os.environ, {"DB_POOL_SIZE": "0"}):
            c1 = self.server.db()
            raw1 = self._raw(c1)
            c1.close()
            self.assertTrue(raw1.closed)
            c2 = self.server.db()
            self.assertIsNot(self._raw(c2), raw1)
            self.assertEqual(len(self.connect_calls), 2)
            c2.close()

    def test_closed_connection_is_discarded_on_checkout(self):
        c1 = self.server.db()
        raw1 = self._raw(c1)
        c1.close()
        raw1.closed = True  # simulate a connection the backend dropped
        c2 = self.server.db()
        self.assertIsNot(self._raw(c2), raw1)
        self.assertEqual(len(self.connect_calls), 2)
        c2.close()

    def test_idle_connection_pinged_and_failed_ping_replaced(self):
        with mock.patch.dict(os.environ, {"DB_POOL_PING_SEC": "0",
                                          "DB_POOL_IDLE_SEC": "60"}):
            c1 = self.server.db()
            raw1 = self._raw(c1)
            c1.close()
            c2 = self.server.db()
            self.assertIs(self._raw(c2), raw1)
            self.assertTrue(any(sql == "SELECT 1" for sql, _ in raw1.calls))
            c2.close()
            raw1.fail_execute = True
            c3 = self.server.db()
            self.assertIsNot(self._raw(c3), raw1)
            self.assertTrue(raw1.closed)
            self.assertEqual(len(self.connect_calls), 2)
            c3.close()

    def test_idle_expiry_creates_new_connection(self):
        with mock.patch.dict(os.environ, {"DB_POOL_IDLE_SEC": "10",
                                          "DB_POOL_PING_SEC": "300"}):
            with mock.patch.object(self.server.time, "monotonic", return_value=100.0):
                c1 = self.server.db()
                raw1 = self._raw(c1)
                c1.close()
            with mock.patch.object(self.server.time, "monotonic", return_value=111.0):
                c2 = self.server.db()
                self.assertIsNot(self._raw(c2), raw1)
                self.assertEqual(len(self.connect_calls), 2)
                c2.close()

    def test_rollback_failure_discards_connection_on_return(self):
        c1 = self.server.db()
        raw1 = self._raw(c1)
        raw1.fail_rollback = True
        c1.close()
        self.assertTrue(raw1.closed)
        c1.close()  # double close is a no-op
        raw1.fail_rollback = False
        c2 = self.server.db()
        self.assertIsNot(self._raw(c2), raw1)
        self.assertEqual(len(self.connect_calls), 2)
        with self.assertRaises(RuntimeError):
            c1.execute("SELECT 1")  # closed wrapper is not reusable
        c2.close()


if __name__ == "__main__":
    unittest.main()
