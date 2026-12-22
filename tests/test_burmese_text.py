"""Tests for Myanmar text normalization / Zawgyi detection and the
POST /api/sessions wiring (stdlib unittest only, no network).

Run from the repo root:  python3 -m unittest discover -s tests -v
"""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SERVER_DIR = ROOT / "server"
sys.path.insert(0, str(SERVER_DIR))

import burmese_text as bt  # noqa: E402  (needs SERVER_DIR on sys.path)

ZAWGYI_SAMPLE = "ေနကောင်းတယ်"
UNICODE_SAMPLE = "နေကောင်းတယ်"
UNICODE_LECTURE = "ဒီနေ့ သင်ခန်းစာမှာ ဘာသာစကား အသစ်တွေ လေ့လာမယ်။"


def load_server_module(name, tmpdir):
    """Import server/server.py with isolated env (no .env, no Postgres)."""
    saved = {k: os.environ.get(k) for k in
             ("DATA_DIR", "DATABASE_URL", "API_TOKEN", "ATHAN_NO_DOTENV")}
    saved_cwd = os.getcwd()
    try:
        os.environ["DATA_DIR"] = str(tmpdir)
        os.environ["DATABASE_URL"] = ""
        os.environ["API_TOKEN"] = ""
        os.environ["ATHAN_NO_DOTENV"] = "1"
        os.chdir(tmpdir)  # never read a developer's .env
        spec = importlib.util.spec_from_file_location(name, ROOT / "server" / "server.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        os.chdir(saved_cwd)
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def http_post_json(base, path, payload):
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(base + path, data=data, method="POST",
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=15) as resp:
            return resp.status, resp.headers, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, err.headers, err.read()


class NormalizeTests(unittest.TestCase):
    def test_medials_before_vowels(self):
        scrambled = "က" + "\u103D" + "\u102C" + "\u103B" + "\u1031"
        self.assertEqual(bt.normalize_myanmar(scrambled), "က\u103B\u103D\u1031\u102C")

    def test_trailing_marks_sorted(self):
        scrambled = "က" + "\u1038" + "\u103A" + "\u1037" + "\u1036" + "\u102C" + "\u1031"
        self.assertEqual(bt.normalize_myanmar(scrambled),
                         "က\u1031\u102C\u1036\u1037\u103A\u1038")

    def test_e_before_aa_is_canonical(self):
        self.assertEqual(bt.normalize_myanmar("က\u102C\u1031"), "က\u1031\u102C")
        self.assertEqual(bt.normalize_myanmar("တ\u102C\u1031\u103A"),
                         "တ\u1031\u102C\u103A")

    def test_common_text_is_unchanged(self):
        for text in (UNICODE_SAMPLE, UNICODE_LECTURE,
                     "ကျွန်တော်တို့ဒီနေ့သင်ခန်းစာကိုလေ့လာမယ်",
                     "သင်္ချာ ဗုဒ္ဓ မြန်မာစာ ၁၂၃ hello world"):
            with self.subTest(text=text):
                self.assertEqual(bt.normalize_myanmar(text), text)

    def test_idempotent(self):
        samples = [UNICODE_SAMPLE, UNICODE_LECTURE, "က\u1038\u103A\u1037\u1036\u102C\u1031",
                   "က\u103D\u103B\u1031", "hello က\u102C\u1031 world"]
        for text in samples:
            once = bt.normalize_myanmar(text)
            self.assertEqual(bt.normalize_myanmar(once), once)

    def test_non_myanmar_preserved(self):
        text = "Hello, 世界! က\u102C\u1031 123"
        self.assertEqual(bt.normalize_myanmar(text), "Hello, 世界! က\u1031\u102C 123")

    def test_zwsp_dropped_joiners_kept(self):
        text = "က\u200b\u1031\u200d\u102c\u200c\u1037"
        out = bt.normalize_myanmar(text)
        self.assertNotIn("\u200b", out)
        self.assertIn("\u200d", out)
        self.assertIn("\u200c", out)

    def test_kinzi_not_reordered(self):
        kinzi = "\u1004\u103A\u1039"  # nga + asat + virama before the base
        text = kinzi + "ချာ"
        self.assertEqual(bt.normalize_myanmar(text), text)

    def test_not_a_zawgyi_converter(self):
        self.assertEqual(bt.normalize_myanmar(ZAWGYI_SAMPLE), ZAWGYI_SAMPLE)

    def test_empty(self):
        self.assertEqual(bt.normalize_myanmar(""), "")


class ZawgyiDetectionTests(unittest.TestCase):
    def test_real_looking_pair(self):
        self.assertTrue(bt.is_zawgyi(ZAWGYI_SAMPLE))
        self.assertFalse(bt.is_zawgyi(UNICODE_SAMPLE))
        self.assertGreater(bt.zawgyi_score(ZAWGYI_SAMPLE),
                           bt.zawgyi_score(UNICODE_SAMPLE))

    def test_zawgyi_inside_running_text(self):
        self.assertTrue(bt.is_zawgyi("မင်္ဂလာပါ " + ZAWGYI_SAMPLE))

    def test_unicode_lecture_not_flagged(self):
        self.assertFalse(bt.is_zawgyi(UNICODE_LECTURE))
        self.assertFalse(bt.is_zawgyi("ကျွန်တော်တို့ဟာဘာသာစကားသင်တယ်"))

    def test_pali_stacked_not_flagged(self):
        self.assertFalse(bt.is_zawgyi("ဗုဒ္ဓ"))

    def test_ascii_and_empty_not_flagged(self):
        for text in ("", "hello world", "12345", None):
            with self.subTest(text=text):
                self.assertFalse(bt.is_zawgyi(text))

    def test_mostly_ascii_not_flagged(self):
        self.assertFalse(bt.is_zawgyi("this is mostly english text with " + ZAWGYI_SAMPLE))


class PrepareTextTests(unittest.TestCase):
    def test_reorder_without_zawgyi_flag(self):
        with mock.patch.object(bt.shutil, "which", return_value=None):
            text, meta = bt.prepare_text("က\u102C\u1031")
        self.assertEqual(text, "က\u1031\u102C")
        self.assertTrue(meta["changed"])
        self.assertFalse(meta["zawgyi_suspected"])
        self.assertNotIn("converted_with", meta)

    def test_zawgyi_flagged_but_not_converted_without_tool(self):
        with mock.patch.object(bt.shutil, "which", return_value=None):
            text, meta = bt.prepare_text(ZAWGYI_SAMPLE)
        self.assertEqual(text, ZAWGYI_SAMPLE)
        self.assertTrue(meta["zawgyi_suspected"])
        self.assertFalse(meta["changed"])
        self.assertNotIn("converted_with", meta)

    def test_zawgyi_converted_with_external_tool(self):
        # Mock the converter process so this test is platform-neutral (no
        # /bin/sh script or chmod, both of which fail on Windows).
        completed = subprocess.CompletedProcess(
            args=["zg2uni"], returncode=0, stdout=UNICODE_SAMPLE + "\n", stderr="")
        with mock.patch.object(bt.shutil, "which", return_value="zg2uni"), \
                mock.patch.object(bt.subprocess, "run", return_value=completed) as run:
            text, meta = bt.prepare_text(ZAWGYI_SAMPLE)
        self.assertEqual(text, UNICODE_SAMPLE)
        self.assertTrue(meta["zawgyi_suspected"])
        self.assertEqual(meta["converted_with"], "zg2uni")
        self.assertTrue(meta["changed"])
        self.assertEqual(run.call_args.kwargs.get("input"), ZAWGYI_SAMPLE)
        self.assertEqual(run.call_args.kwargs.get("timeout"), 10)

    def test_converter_timeout_falls_back_to_original(self):
        with mock.patch.object(bt.shutil, "which", return_value="zg2uni"), \
                mock.patch.object(bt.subprocess, "run",
                                  side_effect=subprocess.TimeoutExpired("zg2uni", 10)):
            text, meta = bt.prepare_text(ZAWGYI_SAMPLE)
        self.assertEqual(text, ZAWGYI_SAMPLE)
        self.assertTrue(meta["zawgyi_suspected"])
        self.assertNotIn("converted_with", meta)

    def test_empty_text(self):
        self.assertEqual(bt.prepare_text(""), ("", {"zawgyi_suspected": False,
                                                    "changed": False}))


class SessionsEndpointTests(unittest.TestCase):
    """POST /api/sessions stores normalized text and reports the Zawgyi flag."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.server = load_server_module("athan_burmese_endpoint_test", root)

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
        cls.tmp.cleanup()

    def _post(self, payload):
        # No real delivery in the background; no zg2uni even if installed.
        with mock.patch.object(self.server, "process_session"), \
                mock.patch.object(self.server.burmese_text.shutil, "which",
                                  return_value=None):
            return http_post_json(self.base, "/api/sessions", payload)

    def _stored_text(self, session_id):
        conn = self.server.db()
        try:
            row = conn.execute("SELECT transcript_text FROM sessions WHERE id=?",
                               (session_id,)).fetchone()
        finally:
            conn.close()
        return row["transcript_text"]

    def test_zawgyi_looking_transcript_still_stored_and_flagged(self):
        sent = ZAWGYI_SAMPLE + " ဒီနေ့ သင်ခန်းစာ"
        status, _headers, body = self._post({"title": "Zawgyi", "transcript_text": sent})
        data = json.loads(body.decode("utf-8"))
        self.assertEqual(status, 202)
        self.assertTrue(data["zawgyi_suspected"])
        self.assertEqual(self._stored_text(data["id"]), bt.normalize_myanmar(sent))

    def test_unicode_transcript_not_flagged_and_normalized(self):
        sent = "က\u102C\u1031 " + UNICODE_LECTURE
        status, _headers, body = self._post({"title": "Unicode", "transcript_text": sent})
        data = json.loads(body.decode("utf-8"))
        self.assertEqual(status, 202)
        self.assertFalse(data["zawgyi_suspected"])
        self.assertEqual(self._stored_text(data["id"]), bt.normalize_myanmar(sent))


if __name__ == "__main__":
    unittest.main()
