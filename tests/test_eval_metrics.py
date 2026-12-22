"""Tests for eval/benchmark_asr.py (stdlib unittest only).

Run from the repo root:  python3 -m unittest discover -s tests -v
"""
import contextlib
import builtins
import csv
import io
import json
import sys
import tempfile
import types
import unittest
import wave
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval import benchmark_asr as bench  # noqa: E402


def write_wav(path, seconds=0.05, rate=16000):
    """Write a tiny valid 16-bit mono WAV and return its path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(b"\x00\x00" * max(1, int(rate * seconds)))
    return path


class ScriptedBackend:
    """Fake ASR backend: returns scripted replies and records the WAV paths."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def transcribe(self, wav_path):
        self.calls.append(Path(wav_path))
        reply = self.script.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return reply

    def close(self):
        pass


class SegmentationTests(unittest.TestCase):
    def test_burmese_base_plus_marks_is_one_unit(self):
        # မ | င + ္ | ဂ | လ + ာ | ပ + ါ
        self.assertEqual(
            bench.segment_units("မင်္ဂလာပါ"),
            ["မ", "င်္", "ဂ", "လာ", "ပါ"],
        )

    def test_burmese_medials_and_vowels(self):
        self.assertEqual(
            bench.segment_units("ကျွန်တော်"),
            ["ကျွ", "န်", "တော်"],
        )

    def test_ascii_words_are_units_and_spaces_ignored(self):
        self.assertEqual(
            bench.segment_units("hello မြန်မာ world"),
            ["hello", "မြ", "န်", "မာ", "world"],
        )


class NormalizationTests(unittest.TestCase):
    def test_timestamps_and_punctuation(self):
        self.assertEqual(
            bench.normalize_text("[00:12] မင်္ဂလာပါ။ [01:05] Hello, world!"),
            "မင်္ဂလာပါ hello world",
        )

    def test_long_timestamp(self):
        self.assertEqual(bench.normalize_text("[1:02:03] မင်္ဂလာပါ"), "မင်္ဂလာပါ")

    def test_case_sensitive(self):
        self.assertEqual(
            bench.normalize_text("Hello World", lowercase=False), "Hello World"
        )

    def test_whitespace_collapsed(self):
        self.assertEqual(bench.normalize_text("  က\tခ \n ဂ  "), "က ခ ဂ")


class ErrorRateTests(unittest.TestCase):
    def test_cer_identical(self):
        self.assertEqual(bench.cer("မင်္ဂလာပါ", "မင်္ဂလာပါ"), 0.0)

    def test_cer_empty_cases(self):
        self.assertEqual(bench.cer("", ""), 0.0)
        self.assertEqual(bench.cer("", "abc"), 1.0)
        self.assertEqual(bench.cer("abc", ""), 1.0)

    def test_cer_one_substitution(self):
        self.assertAlmostEqual(bench.cer("abc def", "abc deg"), 0.5)

    def test_cer_burmese_one_substitution(self):
        # five units: မ င် ဂ လာ ပါ -> မ င် ဂ လာ ဘ
        self.assertAlmostEqual(bench.cer("မင်္ဂလာပါ", "မင်္ဂလာဘ"), 0.2)

    def test_wer(self):
        self.assertEqual(bench.wer("hello world", "hello world"), 0.0)
        self.assertAlmostEqual(bench.wer("hello world", "hello word"), 0.5)
        self.assertAlmostEqual(bench.wer("hello world", "hello big world"), 0.5)

    def test_wer_burmese_spacing(self):
        self.assertAlmostEqual(bench.wer("မင်္ဂလာ ပါ", "မင်္ဂလာ ဘ"), 0.5)

    def test_score_pair_exact_match_after_normalization(self):
        scores = bench.score_pair("Hello, world!", "hello world")
        self.assertTrue(scores["exact_match"])
        self.assertEqual(scores["normalized_reference"], "hello world")
        self.assertEqual(scores["cer"], 0.0)

    def test_score_pair_counts(self):
        scores = bench.score_pair("က ခ ဂ", "က ခ")
        self.assertEqual(scores["ref_units"], 3)
        self.assertEqual(scores["cer_edits"], 1)
        self.assertAlmostEqual(scores["cer"], 1 / 3)


class ManifestTests(unittest.TestCase):
    def test_jsonl_relative_paths_and_duration(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            # Use a real absolute path on this OS (a POSIX "/abs/..." path is
            # not absolute on Windows, where it lacks a drive letter).
            abs_audio = tmp / "elsewhere" / "b.wav"
            manifest = tmp / "eval.jsonl"
            manifest.write_text(
                json.dumps(
                    {"audio": "a.wav", "text": "မင်္ဂလာပါ", "duration": 1.5},
                    ensure_ascii=False,
                )
                + "\n# comment\n"
                + json.dumps({"audio": str(abs_audio), "text": "hello"})
                + "\n",
                encoding="utf-8",
            )
            items = bench.load_manifest(manifest)
            self.assertEqual(len(items), 2)
            self.assertEqual(items[0].audio, tmp / "a.wav")
            self.assertEqual(items[0].text, "မင်္ဂလာပါ")
            self.assertEqual(items[0].duration, 1.5)
            self.assertEqual(items[1].audio, abs_audio)
            self.assertIsNone(items[1].duration)

    def test_tsv(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            manifest = tmp / "eval.tsv"
            manifest.write_text(
                "audio\ttext\tduration\na.wav\tပါ\t2\n", encoding="utf-8"
            )
            items = bench.load_manifest(manifest)
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0].duration, 2.0)
            self.assertEqual(items[0].audio, tmp / "a.wav")

    def test_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "eval.jsonl"
            manifest.write_text(
                "\n".join(
                    json.dumps({"audio": f"{i}.wav", "text": "x"}) for i in range(3)
                ),
                encoding="utf-8",
            )
            self.assertEqual(len(bench.load_manifest(manifest, limit=2)), 2)
            self.assertEqual(len(bench.load_manifest(manifest, limit=0)), 3)

    def test_audio_dir_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            write_wav(tmp / "a.wav")
            (tmp / "a.txt").write_text(" မင်္ဂလာပါ \n", encoding="utf-8")
            write_wav(tmp / "b.wav")  # no b.txt -> skipped with a warning
            with contextlib.redirect_stderr(io.StringIO()):
                items = bench.load_audio_dir(tmp)
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0].audio, tmp / "a.wav")
            self.assertEqual(items[0].text, "မင်္ဂလာပါ")

    def test_missing_manifest_raises_system_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SystemExit):
                bench.load_manifest(Path(tmp) / "missing" / "eval.jsonl")


class FleursLoaderTests(unittest.TestCase):
    def test_missing_datasets_gives_install_hint(self):
        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == "datasets" or name.startswith("datasets.") \
                    or name == "huggingface_hub":
                raise ImportError(f"No module named {name!r}")
            return real_import(name, *args, **kwargs)

        with mock.patch("builtins.__import__", side_effect=fake_import):
            with self.assertRaises(SystemExit) as caught:
                bench.load_fleurs("my_mm", limit=1)
        message = str(caught.exception)
        self.assertIn("datasets", message)
        self.assertIn("pip install", message)

    def test_rows_are_written_as_wavs_with_limit(self):
        fake_datasets = types.ModuleType("datasets")
        rows = [
            {"audio": {"array": [0.0, 0.5, -0.5], "sampling_rate": 16000},
             "transcription": "မင်္ဂလာပါ"},
            {"audio": {"array": [0.0], "sampling_rate": 8000},
             "transcription": "hello"},
            {"audio": {"array": [0.0], "sampling_rate": 8000},
             "transcription": ""},
        ]
        fake_datasets.load_dataset = lambda *a, **k: rows
        fake_hub = types.ModuleType("huggingface_hub")
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(
                sys.modules, {"datasets": fake_datasets, "huggingface_hub": fake_hub}
            ):
                items = bench.load_fleurs("my_mm", limit=2, work_dir=Path(tmp))
            self.assertEqual(len(items), 2)
            self.assertEqual(items[0].text, "မင်္ဂလာပါ")
            self.assertAlmostEqual(items[0].duration, 3 / 16000)
            self.assertAlmostEqual(bench.wav_duration_sec(items[0].audio), 3 / 16000)
            self.assertAlmostEqual(items[1].duration, 1 / 8000)


class BenchmarkTests(unittest.TestCase):
    def _items(self, directory, names=("a.wav",)):
        return [
            bench.EvalItem(audio=write_wav(directory / name), text="hello world")
            for name in names
        ]

    def test_scores_and_rtf(self):
        with tempfile.TemporaryDirectory() as tmp:
            items = self._items(Path(tmp))
            backend = ScriptedBackend([("hello world", "Burmese")])
            result = bench.run_benchmark(items, backend, silence_count=0)
            row = result.rows[0]
            self.assertEqual(row.error, "")
            self.assertEqual(row.cer, 0.0)
            self.assertEqual(row.wer, 0.0)
            self.assertTrue(row.exact_match)
            self.assertEqual(row.language, "Burmese")
            self.assertIsNotNone(row.rtf)
            self.assertGreater(row.duration_sec, 0)

    def test_missing_audio_is_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            items = [bench.EvalItem(audio=Path(tmp) / "missing.wav", text="x")]
            backend = ScriptedBackend([])
            with contextlib.redirect_stderr(io.StringIO()):
                result = bench.run_benchmark(items, backend, silence_count=0)
            self.assertEqual(result.rows, [])
            self.assertEqual(result.skipped, 1)
            self.assertEqual(backend.calls, [])

    def test_per_file_error_does_not_stop_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            items = self._items(Path(tmp), names=("a.wav", "b.wav"))
            backend = ScriptedBackend([RuntimeError("boom"), ("hello world", None)])
            result = bench.run_benchmark(items, backend, silence_count=0)
            self.assertEqual(len(result.rows), 2)
            self.assertIn("RuntimeError: boom", result.rows[0].error)
            self.assertEqual(result.rows[1].error, "")
            self.assertEqual(result.rows[1].cer, 0.0)
            summary = bench.summarize(result, label="x", backend="fake", model="fake")
            self.assertEqual(summary["evaluated"], 1)
            self.assertEqual(summary["errors"], 1)

    def test_silence_hallucination_counting(self):
        with tempfile.TemporaryDirectory() as tmp:
            backend = ScriptedBackend([
                ("", None),
                ("Thank you for watching.", None),
                ("hello\nhello", None),
            ])
            result = bench.run_benchmark(
                [], backend, silence_count=3, silence_dir=Path(tmp)
            )
            rows = result.rows
            self.assertEqual(len(rows), 3)
            self.assertFalse(rows[0].hallucination)
            self.assertTrue(rows[1].hallucination)
            self.assertIn("phrase:", rows[1].hallucination_reason)
            self.assertTrue(rows[2].hallucination)
            self.assertEqual(rows[2].hallucination_reason, "repeated-line")

            summary = bench.summarize(result)
            silence = summary["silence"]
            self.assertEqual(silence["clips"], 3)
            self.assertEqual(silence["evaluated"], 3)
            self.assertEqual(silence["nonempty"], 2)
            self.assertEqual(silence["flagged"], 2)
            self.assertAlmostEqual(silence["rate"], 2 / 3)
            # The synthesized clips are real WAVs of the requested durations.
            durations = [bench.wav_duration_sec(path) for path in backend.calls]
            self.assertEqual(durations, [5.0, 30.0, 10.0])

    def test_silence_error_not_counted(self):
        with tempfile.TemporaryDirectory() as tmp:
            backend = ScriptedBackend([RuntimeError("no model")])
            result = bench.run_benchmark(
                [], backend, silence_count=1, silence_dir=Path(tmp)
            )
            self.assertFalse(result.rows[0].hallucination)
            summary = bench.summarize(result)
            self.assertEqual(summary["silence"]["evaluated"], 0)
            self.assertIsNone(summary["silence"]["rate"])


class HallucinationTests(unittest.TestCase):
    def test_known_phrases(self):
        self.assertTrue(bench.hallucination_reason("Thank you for watching!"))
        self.assertTrue(bench.hallucination_reason("字幕：こんにちは"))
        self.assertEqual(bench.hallucination_reason(""), "")
        self.assertEqual(bench.hallucination_reason("မင်္ဂလာပါ"), "")

    def test_repeated_line(self):
        self.assertEqual(
            bench.hallucination_reason("same line\nsame line"), "repeated-line"
        )


class EndpointTests(unittest.TestCase):
    def test_asr_endpoint(self):
        self.assertEqual(
            bench.asr_endpoint("http://h:8080"),
            "http://h:8080/v1/audio/transcriptions",
        )
        self.assertEqual(
            bench.asr_endpoint("http://h:8080/"),
            "http://h:8080/v1/audio/transcriptions",
        )
        self.assertEqual(
            bench.asr_endpoint("http://h:8080/v1/audio/transcriptions"),
            "http://h:8080/v1/audio/transcriptions",
        )

    def test_athan_endpoint(self):
        self.assertEqual(
            bench.athan_endpoint("https://x.up.railway.app"),
            "https://x.up.railway.app/transcribe",
        )
        self.assertEqual(
            bench.athan_endpoint("https://x/transcribe"),
            "https://x/transcribe",
        )

    def test_parse_asr_response_strips_llama_prefix(self):
        raw = json.dumps(
            {"text": "language Burmese<asr_text>မင်္ဂလာပါ"}
        ).encode()
        self.assertEqual(
            bench.parse_asr_response(raw), ("မင်္ဂလာပါ", "Burmese")
        )

    def test_parse_asr_response_error(self):
        with self.assertRaises(RuntimeError):
            bench.parse_asr_response(b'{"error": "no model"}')

    def test_multipart_body(self):
        body, content_type = bench.multipart_wav(b"RIFFdata", "clip.wav")
        self.assertIn("multipart/form-data; boundary=", content_type)
        self.assertIn(b'name="file"; filename="clip.wav"', body)
        self.assertIn(b"RIFFdata", body)
        self.assertIn(b'name="model"', body)
        self.assertIn(b"whisper-1", body)


class ReportTests(unittest.TestCase):
    def _rows(self):
        return [
            bench.Row(
                kind="speech", audio="a.wav", duration_sec=10.0,
                transcribe_seconds=2.0, rtf=0.2,
                reference="က ခ", hypothesis="က ဂ",
                normalized_reference="က ခ", normalized_hypothesis="က ဂ",
                cer=0.5, wer=0.5, exact_match=False,
                ref_units=2, cer_edits=1, ref_words=2, wer_edits=1,
            ),
            bench.Row(
                kind="speech", audio="b.wav", duration_sec=5.0,
                transcribe_seconds=1.0, rtf=0.2,
                reference="hello", hypothesis="hello",
                normalized_reference="hello", normalized_hypothesis="hello",
                cer=0.0, wer=0.0, exact_match=True,
                ref_units=1, cer_edits=0, ref_words=1, wer_edits=0,
            ),
        ]

    def test_markdown_summary(self):
        result = bench.BenchmarkResult(rows=self._rows(), skipped=1)
        summary = bench.summarize(
            result, label="Raj-test", backend="mlx", model="Raj-1.7B"
        )
        markdown = bench.render_markdown(summary)
        self.assertIn("## ASR benchmark: Raj-test", markdown)
        self.assertIn("| Metric | Value |", markdown)
        self.assertIn("| CER mean (macro) | 25.00% |", markdown)
        self.assertIn("| RTF overall | 0.200 |", markdown)
        self.assertIn("Raj-1.7B", markdown)

    def test_markdown_append(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "results.md"
            bench.write_markdown(path, "## run 1")
            bench.write_markdown(path, "## run 2", append=True)
            text = path.read_text(encoding="utf-8")
            self.assertIn("## run 1", text)
            self.assertIn("## run 2", text)

    def test_csv_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "out.csv"
            bench.write_csv(
                self._rows(), path,
                label="Raj-test", backend="mlx", model="Raj-1.7B",
            )
            with path.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["label"], "Raj-test")
            self.assertEqual(rows[0]["hypothesis"], "က ဂ")
            self.assertEqual(rows[0]["cer"], "0.5")
            self.assertEqual(rows[0]["exact_match"], "0")
            self.assertEqual(rows[1]["exact_match"], "1")

    def test_csv_append_keeps_one_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "out.csv"
            bench.write_csv(self._rows()[:1], path, label="run-1")
            bench.write_csv(self._rows()[1:], path, label="run-2", append=True)
            with path.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2)
            self.assertEqual([row["label"] for row in rows], ["run-1", "run-2"])


if __name__ == "__main__":
    unittest.main()
