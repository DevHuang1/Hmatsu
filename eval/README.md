# ASR evaluation harness

`eval/benchmark_asr.py` runs the same clips through different ASR variants
(MLX Raj on the Mac, Raj GGUF behind llama.cpp on Railway, the Hmatsu server)
and reports CER, WER, sentence exact match, real-time factor and a
silence-hallucination check, so a model or setting can be picked per device.

Stdlib only. Optional dependencies (`mlx_qwen3_asr`, `datasets` +
`huggingface_hub`) are imported lazily by the backend or loader that needs
them -- nothing is added to `requirements.txt`.

## Quick start

From the repository root:

```bash
# a directory of clip.wav + clip.txt pairs, local MLX Raj
.venv/bin/python -m eval.benchmark_asr --audio-dir data/eval/clips --backend mlx

# llama.cpp Raj GGUF over HTTP (one JSONL manifest)
python -m eval.benchmark_asr --manifest eval.jsonl --backend http \
  --asr-url http://127.0.0.1:8080 --out results.md --label Raj-1.7B-GGUF

# Hmatsu server /transcribe (raw WAV + optional bearer token)
python -m eval.benchmark_asr --manifest eval.jsonl --backend hmatsu \
  --hmatsu-url https://YOUR-APP.up.railway.app --token "$HMATSU_API_TOKEN"

# FLEURS Burmese test split (needs `pip install datasets huggingface_hub`)
python -m eval.benchmark_asr --fleurs my_mm --limit 50 --out results.md
```

Later runs with `--label` and the same `--out` append a new section, so
`Raj-1.7B`, `Raj-0.6B`, `Dolphin`, ... end up side by side in one file.

## Inputs

Manifest (JSONL; TSV/CSV with a header also work):

```json
{"audio": "clips/a.wav", "text": "မင်္ဂလာပါ", "duration": 3.2}
{"audio": "clips/b.wav", "text": "hello world"}
```

`audio` is resolved relative to the manifest file; `duration` is optional and
read from the WAV header when absent. `--audio-dir` instead pairs every
`<name>.wav` with `<name>.txt` (UTF-8 transcript). Missing audio files are
skipped with a warning; a failing file is recorded in its row and the run
continues.

## Backends

| `--backend` | What it calls | Needs |
|---|---|---|
| `mlx` (default) | `mlx_qwen3_asr.Session(model=...).transcribe()` | Apple Silicon, project venv, `--model-dir` (default `model/Raj-1.7B`) |
| `http` | `POST --asr-url/v1/audio/transcriptions` (multipart `file` + `model=whisper-1`) | a llama.cpp ASR server |
| `hmatsu` (legacy alias: `athan`) | `POST --hmatsu-url/transcribe` (raw WAV, optional `--token`) | an Hmatsu server |

For `http`, each file is sent as one request: keep clips short (llama.cpp
silently truncates beyond its ASR context, ~30 s of audio). The Hmatsu server
chunks long audio itself, so `hmatsu` is the right backend for long recordings.

## Metrics

Text is normalized first: `[MM:SS]` markers stripped, NFC, all Unicode
punctuation (ASCII and `။`/`၊`) and control characters turned into spaces,
optional lower-casing (on by default; `--case-sensitive` keeps case),
whitespace collapsed. Myanmar canonical reordering is deliberately out of
scope.

- **CER** -- Levenshtein over "grapheme-ish" units: a Burmese base letter plus
  its following combining marks (U+102B-U+103E and the other Myanmar mark
  ranges) is one unit, an ASCII word (`[A-Za-z0-9_]+`) is one unit, spaces are
  ignored, other characters count one each.
- **WER** -- Levenshtein over whitespace tokens. Raj often emits spaced
  Burmese syllables, so treat this as a reference number, not the main metric.
- **Sentence exact match** -- normalized reference equals hypothesis.
- **RTF** -- `transcribe_seconds / audio_seconds`, reported as mean, p50
  (median) and overall (total time / total audio). Model load time is not
  included; silence clips are excluded from the RTF summary.
- **Hallucination rate** -- `--silence-count N` synthesizes N silent WAVs
  (5 s, 30 s, then 10 s each), transcribes them and counts non-empty outputs.
  Outputs containing known phrases ("thank you", "subscribe", `字幕`, `ご視聴`,
  ...) or a repeated identical line are flagged separately. Any non-empty
  output on pure silence is a hallucination.

CER/WER are shown both as a macro mean (each file weighted equally) and as a
micro/corpus rate (total edits / total reference units or words). With few or
very uneven files the two can differ a lot -- quote both.

## Outputs

- `--out results.md` -- Markdown summary (means, totals, hallucination and
  error examples).
- `--csv rows.csv` -- per-file table (default `results.csv` next to `--out`):
  reference/hypothesis, normalized text, CER/WER, edit counts, RTF and errors.
  Appended without a second header when the Markdown is appended.

Exit code is 0 when at least one speech item was transcribed, 1 otherwise.

## Tests

```bash
python3 -m unittest discover -s tests -v
```
