"""Tests for the study pack (server/study.py + its server endpoints).

stdlib unittest only, same isolation pattern as test_railway_perf.py: the
server module is imported with ATHAN_NO_DOTENV=1 and a temporary DATA_DIR, and
the real ThreadingHTTPServer is used for endpoint tests.

Run from the repo root:  python3 -m unittest discover -s tests -v
"""
import csv
import importlib.util
import io
import json
import os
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
sys.path.insert(0, str(ROOT / "server"))

import study  # noqa: E402  (server/ is on sys.path)

_ENV_KEYS = ("DATA_DIR", "DATABASE_URL", "API_TOKEN", "TTS_URL", "OCR_URL",
             "TTS_MODEL", "TTS_VOICE", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID")

SID = "abcdef1234567890"

STRUCTURED = {
    "title": "Photosynthesis (အလင်းဓာတုဖိုးစည်း)",
    "summary": "Plants use light energy to make glucose. Chlorophyll absorbs "
               "light. Oxygen is released as a by-product.",
    "key_points": [
        "Photosynthesis converts light energy into chemical energy stored in glucose.",
        "Chlorophyll is the pigment that absorbs light inside the chloroplast.",
        "The light reactions produce ATP and NADPH for the Calvin cycle.",
        "Carbon dioxide enters the leaf through the stomata.",
    ],
    "topics": ["Biology", "Energy"],
    "homework": ["Read chapter 4", "Draw the Calvin cycle"],
    "vocabulary": [
        {"term": "Chlorophyll",
         "note": "The green pigment that absorbs light energy in plants."},
        {"term": "Glucose",
         "note": "A sugar produced by photosynthesis and used for energy."},
        {"term": "Stomata",
         "note": "Small pores on leaves that let gases in and out."},
        {"term": "ATP", "note": "The energy currency molecule of the cell."},
        {"term": "NADPH",
         "note": "An electron carrier used in the Calvin cycle."},
    ],
    "questions": ["What is the role of chlorophyll?",
                  "Why do plants release oxygen?"],
    "sections": [
        {"heading": "Light reactions",
         "items": ["Water is split and oxygen is released.",
                   "ATP and NADPH are produced."]},
        {"heading": "Calvin cycle",
         "items": ["Carbon dioxide is fixed into glucose.",
                   "It happens in the stroma."]},
    ],
}


def load_server_module(name, tmpdir):
    """Import server/server.py with isolated env (no .env, no Postgres)."""
    saved_env = {key: os.environ.get(key) for key in _ENV_KEYS}
    saved_cwd = os.getcwd()
    try:
        os.environ["DATA_DIR"] = str(tmpdir)
        os.environ["DATABASE_URL"] = ""
        os.environ["API_TOKEN"] = ""
        for key in ("TTS_URL", "OCR_URL", "TTS_MODEL", "TTS_VOICE",
                    "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"):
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


def http_request(url, method="GET", payload=None, headers=None):
    hdrs = dict(headers or {})
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    request = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(request, timeout=15) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers), err.read()


# --------------------------------------------------------------- study.py
class StudyModuleTests(unittest.TestCase):
    def test_quiz_has_four_distinct_options_and_one_correct(self):
        quiz = study.make_quiz(STRUCTURED)
        self.assertTrue(quiz)
        for item in quiz:
            self.assertEqual(len(item["options"]), 4)
            self.assertEqual(len({o.casefold() for o in item["options"]}), 4)
            self.assertTrue(0 <= item["correct_index"] < 4)
            self.assertTrue(item["options"][item["correct_index"]])
            self.assertLessEqual(len(item["question"]), 300)
        self.assertLessEqual(len(quiz), 8)

    def test_quiz_is_deterministic_and_respects_limit(self):
        self.assertEqual(study.make_quiz(STRUCTURED), study.make_quiz(STRUCTURED))
        self.assertLessEqual(len(study.make_quiz(STRUCTURED, 2)), 2)
        # Same content, different dict insertion order -> same quiz.
        reordered = dict(reversed(list(STRUCTURED.items())))
        self.assertEqual(study.make_quiz(STRUCTURED), study.make_quiz(reordered))

    def test_quiz_skips_items_with_fewer_than_four_options(self):
        self.assertEqual(study.make_quiz({"key_points": ["Only one point"]}), [])
        self.assertEqual(study.make_quiz({"vocabulary": [{"term": "x"}]}), [])

    def test_flashcards_from_vocab(self):
        cards = study.make_flashcards(STRUCTURED)
        by_front = {c["front"]: c for c in cards}
        self.assertIn("Chlorophyll", by_front)
        self.assertIn("pigment", by_front["Chlorophyll"]["back"])
        self.assertEqual(by_front["Chlorophyll"]["tags"], "hmatsu vocabulary")
        for card in cards:
            self.assertTrue(card["front"] and card["back"] and card["tags"])
        self.assertLessEqual(len(cards), 20)

    def test_mindmap_is_mermaid_markdown(self):
        text = study.make_mindmap(STRUCTURED)
        lines = text.splitlines()
        self.assertEqual(lines[0], "```mermaid")
        self.assertEqual(lines[1], "mindmap")
        self.assertTrue(lines[2].startswith("  root(("))
        self.assertEqual(lines[-1], "```")
        self.assertIn("Light reactions", text)
        self.assertIn("Topics", text)
        self.assertIn("Homework", text)
        for line in lines[2:-1]:
            self.assertIn(len(line) - len(line.lstrip(" ")), (0, 2, 4, 6))
            self.assertNotIn('"', line)

    def test_csv_escaping_round_trips(self):
        cards = [{"front": 'He said "hi", then left',
                  "back": "line1\nline2",
                  "tags": ["a", "b"]}]
        out = study.cards_to_anki_csv(cards)
        rows = list(csv.reader(io.StringIO(out)))
        self.assertEqual(rows, [[
            'He said "hi", then left', "line1\nline2", "a b"]])

    def test_empty_and_malformed_input(self):
        for value in (None, {}, [], "junk", {"vocabulary": "nope",
                                             "sections": [None, {"items": "x"}]}):
            pack = study.make_study_pack(value)
            self.assertEqual(set(pack), {"quiz", "flashcards", "mindmap"})
            self.assertEqual(pack["quiz"], [])
            self.assertEqual(pack["flashcards"], [])
            self.assertIn("mindmap", pack["mindmap"])
        self.assertEqual(study.cards_to_anki_csv([]), "")
        self.assertEqual(study.cards_to_anki_csv(None), "")

    def test_apkg_without_genanki_raises_clear_error(self):
        with mock.patch.dict(sys.modules, {"genanki": None}):
            with self.assertRaises(RuntimeError) as ctx:
                study.build_apkg([], "Deck")
        self.assertIn("genanki", str(ctx.exception))


# ------------------------------------------------------- server endpoints
class StudyEndpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.server = load_server_module("athan_study_pack_test", cls.tmp.name)

        class QuietHandler(cls.server.Handler):
            def log_message(self, fmt, *args):
                pass

        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), QuietHandler)
        cls.httpd.daemon_threads = True
        host, port = cls.httpd.server_address
        cls.base = "http://127.0.0.1:%d" % port
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()
        conn = cls.server.db()
        try:
            conn.execute(
                "INSERT INTO sessions (id,title,subject,started_at,duration_sec,"
                "transcript_text,segments_json,status,structured_json,created_at,updated_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (SID, "Photosynthesis", "Biology", "2026-01-01", 60.0,
                 "Plants use light.", "[]", "done",
                 json.dumps(STRUCTURED, ensure_ascii=False),
                 "2026-01-01", "2026-01-01"))
            conn.commit()
        finally:
            conn.close()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.thread.join(timeout=5)
        cls.tmp.cleanup()

    def setUp(self):
        with self.server._RATE_LOCK:
            self.server._RATE_HITS.clear()
        self.server.set_setting(f"quiz_index:{SID}", "")

    def _get(self, path, headers=None):
        return http_request(self.base + path, headers=headers)

    def _post(self, path, payload, headers=None):
        return http_request(self.base + path, method="POST", payload=payload,
                            headers=headers)

    def test_study_endpoint_auth(self):
        with mock.patch.dict(os.environ, {"API_TOKEN": "sekret"}):
            status, _headers, _body = self._get(f"/api/sessions/{SID}/study")
            self.assertEqual(status, 401)
            status, _headers, _body = self._get(
                f"/api/sessions/{SID}/study",
                {"Authorization": "Bearer sekret"})
            self.assertEqual(status, 200)

    def test_study_json_shape(self):
        with mock.patch.dict(os.environ, {"API_TOKEN": ""}):
            status, _headers, body = self._get(f"/api/sessions/{SID}/study")
        self.assertEqual(status, 200)
        data = json.loads(body.decode("utf-8"))
        self.assertEqual(data["session_id"], SID)
        self.assertEqual(set(("quiz", "flashcards", "mindmap")) - set(data), set())
        self.assertTrue(data["quiz"])
        for item in data["quiz"]:
            self.assertEqual(len(item["options"]), 4)
            self.assertTrue(0 <= item["correct_index"] < 4)
        # Unknown session is a 404, not an empty pack.
        status, _headers, _body = self._get("/api/sessions/nope/study")
        self.assertEqual(status, 404)

    def test_mindmap_content_type(self):
        status, headers, body = self._get(f"/api/sessions/{SID}/mindmap")
        self.assertEqual(status, 200)
        self.assertTrue(headers.get("Content-Type", "").startswith("text/markdown"))
        text = body.decode("utf-8")
        self.assertIn("mindmap", text)
        self.assertIn("root((", text)

    def test_anki_csv_attachment(self):
        status, headers, body = self._get(f"/api/sessions/{SID}/anki")
        self.assertEqual(status, 200)
        self.assertTrue(headers.get("Content-Type", "").startswith("text/csv"))
        self.assertIn(f"flashcards-{SID[:8]}.csv",
                      headers.get("Content-Disposition", ""))
        self.assertIn("Chlorophyll", body.decode("utf-8"))

    def test_anki_apkg_falls_back_to_csv_without_genanki(self):
        with mock.patch.dict(sys.modules, {"genanki": None}):
            status, headers, body = self._get(
                f"/api/sessions/{SID}/anki?format=apkg")
        self.assertEqual(status, 200)
        self.assertTrue(headers.get("Content-Type", "").startswith("text/csv"))
        self.assertIn(f"flashcards-{SID[:8]}.csv",
                      headers.get("Content-Disposition", ""))

    def test_tts_503_when_unset_and_proxies_when_configured(self):
        with mock.patch.dict(os.environ, {"TTS_URL": ""}):
            status, _headers, body = self._post("/api/tts", {"text": "hi"})
        self.assertEqual(status, 503)
        self.assertEqual(json.loads(body.decode())["error"], "TTS not configured")
        with mock.patch.dict(os.environ,
                             {"TTS_URL": "http://tts.local/v1/audio/speech"}), \
                mock.patch.object(self.server, "http_bytes",
                                  return_value=(b"ID3fake", "audio/mpeg")) as http_bytes:
            status, headers, body = self._post(
                "/api/tts", {"text": "hello", "voice": "nova"})
        self.assertEqual(status, 200)
        self.assertEqual(headers.get("Content-Type"), "audio/mpeg")
        self.assertEqual(body, b"ID3fake")
        url, payload = http_bytes.call_args[0]
        self.assertEqual(url, "http://tts.local/v1/audio/speech")
        self.assertEqual(payload["input"], "hello")
        self.assertEqual(payload["voice"], "nova")

    def test_ocr_503_when_unset_and_proxies_when_configured(self):
        with mock.patch.dict(os.environ, {"OCR_URL": ""}):
            status, _headers, body = self._post("/api/ocr", {"image_base64": "abc"})
        self.assertEqual(status, 503)
        self.assertEqual(json.loads(body.decode())["error"], "OCR not configured")
        with mock.patch.dict(os.environ, {"OCR_URL": "http://ocr.local/ocr"}), \
                mock.patch.object(self.server, "http_json",
                                  return_value={"text": "hello"}) as http_json:
            status, _headers, body = self._post(
                "/api/ocr", {"image_base64": "abc"})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body.decode()), {"text": "hello"})
        url, payload = http_json.call_args[0]
        self.assertEqual(url, "http://ocr.local/ocr")
        self.assertEqual(payload, {"image_base64": "abc"})

    def test_health_reports_tts_and_ocr(self):
        with mock.patch.dict(os.environ, {"TTS_URL": "", "OCR_URL": ""}):
            status, _headers, body = self._get("/health")
        self.assertEqual(status, 200)
        data = json.loads(body.decode())
        self.assertFalse(data["tts"])
        self.assertFalse(data["ocr"])
        with mock.patch.dict(os.environ,
                             {"TTS_URL": "http://t", "OCR_URL": "http://o"}):
            _status, _headers, body = self._get("/health")
        data = json.loads(body.decode())
        self.assertTrue(data["tts"])
        self.assertTrue(data["ocr"])

    def test_quiz_endpoint_sends_quiz_poll_and_cycles(self):
        expected = self.server.make_quiz_items(STRUCTURED)
        self.assertGreaterEqual(len(expected), 2)
        with mock.patch.object(self.server, "telegram_api",
                               return_value={"ok": True}) as tg_api:
            status, _headers, body = self._post(
                f"/api/sessions/{SID}/quiz", {"chat_id": "42"})
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(body.decode())["question_index"], 0)
            status, _headers, body = self._post(
                f"/api/sessions/{SID}/quiz", {"chat_id": "42"})
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(body.decode())["question_index"], 1)
        poll_calls = [c for c in tg_api.call_args_list if c[0][0] == "sendPoll"]
        self.assertEqual(len(poll_calls), 2)
        payload = poll_calls[0][0][1]
        self.assertEqual(payload["type"], "quiz")
        self.assertTrue(payload["is_anonymous"])
        self.assertEqual(payload["chat_id"], "42")
        self.assertEqual(payload["correct_option_id"],
                         expected[0]["correct_index"])
        self.assertLessEqual(len(payload["question"]), 300)
        self.assertTrue(all(len(o) <= 100 for o in payload["options"]))
        self.assertGreaterEqual(len(payload["options"]), 2)

    def test_quiz_callback_sends_poll_and_keeps_other_callbacks(self):
        with mock.patch.dict(os.environ, {"TELEGRAM_CHAT_ID": "42"}), \
                mock.patch.object(self.server, "telegram_api",
                                  return_value={"ok": True}) as tg_api:
            self.server.telegram_handle_callback({
                "id": "cb1", "data": f"quiz:{SID[:16]}",
                "message": {"chat": {"id": 42, "type": "group"}}})
            poll_calls = [c for c in tg_api.call_args_list
                          if c[0][0] == "sendPoll"]
            self.assertEqual(len(poll_calls), 1)
            self.assertEqual(poll_calls[0][0][1]["type"], "quiz")
            # Existing callbacks still route (history list).
            with mock.patch.object(self.server, "telegram_send_history") as history:
                self.server.telegram_handle_callback({
                    "id": "cb2", "data": "hist",
                    "message": {"chat": {"id": 42, "type": "group"}}})
            history.assert_called_once()

    def test_notes_message_has_quiz_button(self):
        session = {"id": SID, "title": "Photosynthesis", "started_at": "2026-01-01"}
        with mock.patch.dict(os.environ,
                             {"TELEGRAM_BOT_TOKEN": "x", "TELEGRAM_CHAT_ID": "42"}), \
                mock.patch.object(self.server, "http_json",
                                  return_value={"ok": True,
                                                "result": {"message_id": 7}}) as http_json:
            self.server.send_telegram(session, STRUCTURED, None)
        payload = http_json.call_args[0][1]
        buttons = [b for row in payload["reply_markup"]["inline_keyboard"]
                   for b in row]
        callbacks = {b["callback_data"] for b in buttons}
        self.assertIn(f"quiz:{SID[:16]}", callbacks)
        self.assertIn(f"notes:{SID[:16]}", callbacks)
        self.assertIn("hist", callbacks)


if __name__ == "__main__":
    unittest.main()
