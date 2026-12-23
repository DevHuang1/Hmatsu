"""Hmatsu CLI.

  record      Capture a class period from the mic, transcribe it locally,
              then upload the transcript to the Railway server.
  transcribe  Transcribe an existing WAV file or a recorded session folder.
  upload      (Re-)upload a session folder's transcript to the server.
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "model" / "Raj-1.7B" / "mlx"
DEFAULT_DATA = ROOT / "data" / "sessions"


def cmd_record(args) -> int:
    from .capture import record_session, list_devices
    if args.list_devices:
        list_devices()
        return 0
    session_dir = record_session(
        out_root=Path(args.out_root),
        duration_sec=args.duration_sec,
        segment_sec=args.segment_sec,
        device=args.device,
        title=args.title,
        subject=args.subject,
        class_group=args.class_group,
    )
    if not any((session_dir / "audio").glob("*.wav")):
        print("No audio recorded — nothing to transcribe.")
        return 1
    if not args.no_transcribe:
        run_transcribe(session_dir, Path(args.model))
    server_url = args.server_url or os.environ.get("HMATSU_SERVER_URL") or os.environ.get("ATHAN_SERVER_URL") or os.environ.get("RAILWAY_URL")
    if server_url and not args.no_upload:
        run_upload(session_dir, server_url, getattr(args, "api_token", ""))
    elif not args.no_upload:
        print("\nNo server URL set — transcript saved locally. Upload later with:")
        print(f"  python -m app.main upload {session_dir} --server-url https://YOUR-APP.up.railway.app")
    return 0


def run_transcribe(session_dir: Path, model: Path) -> None:
    from .transcribe import collect_session_files, transcribe_files
    files = collect_session_files(session_dir)
    if not files:
        raise SystemExit(f"No WAV files found in {session_dir}")
    transcribe_files(model, files, session_dir)


def run_upload(session_dir: Path, server_url: str, api_token: str = "") -> None:
    from .client import upload_session
    print(f"Uploading {session_dir} to {server_url} ...", flush=True)
    try:
        result = upload_session(server_url, session_dir, api_token)
    except Exception as e:
        print(f"Upload failed: {e}", file=sys.stderr)
        print("The transcript is saved locally. Retry with:")
        print(f"  python -m app.main upload {session_dir} --server-url {server_url}")
        raise SystemExit(2)
    print(f"Server accepted session: {result}")
    (session_dir / "upload_result.json").write_text(
        __import__("json").dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


def cmd_transcribe(args) -> int:
    from .transcribe import transcribe_files
    path = Path(args.path)
    if path.is_dir():
        from .transcribe import collect_session_files
        files = collect_session_files(path)
        out_dir = path
    else:
        files = [path]
        out_dir = Path(args.out_dir) if args.out_dir else DEFAULT_DATA / path.stem
    if not files:
        print(f"No WAV files found at {path}", file=sys.stderr)
        return 1
    transcribe_files(Path(args.model), files, out_dir)
    return 0


def cmd_upload(args) -> int:
    server_url = args.server_url or os.environ.get("HMATSU_SERVER_URL") or os.environ.get("ATHAN_SERVER_URL") or os.environ.get("RAILWAY_URL")
    if not server_url:
        print("--server-url (or HMATSU_SERVER_URL env) is required", file=sys.stderr)
        return 2
    run_upload(Path(args.path), server_url, getattr(args, "api_token", ""))
    return 0


def main() -> int:
    p = argparse.ArgumentParser(prog="hmatsu", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("record", help="record a period, transcribe, upload")
    r.add_argument("--duration-sec", type=int, default=2700, help="period length (default 2700 = 45 min); 0 = until Ctrl-C")
    r.add_argument("--segment-sec", type=int, default=30, help="WAV chunk length (default 30s)")
    r.add_argument("--device", default=None, help="sounddevice input device index or name (see --list-devices)")
    r.add_argument("--list-devices", action="store_true")
    r.add_argument("--title", default="")
    r.add_argument("--subject", default="")
    r.add_argument("--class-group", default="", help="label for the classroom Telegram group")
    r.add_argument("--out-root", default=str(DEFAULT_DATA))
    r.add_argument("--model", default=str(DEFAULT_MODEL))
    r.add_argument("--server-url", default="")
    r.add_argument("--api-token", default="", help="server API_TOKEN (or set HMATSU_API_TOKEN env; legacy ATHAN_API_TOKEN works)")
    r.add_argument("--no-transcribe", action="store_true")
    r.add_argument("--no-upload", action="store_true")
    r.set_defaults(func=cmd_record)

    t = sub.add_parser("transcribe", help="transcribe a WAV file or session folder")
    t.add_argument("path")
    t.add_argument("--model", default=str(DEFAULT_MODEL))
    t.add_argument("--out-dir", default="", help="output dir for a single WAV file")
    t.set_defaults(func=cmd_transcribe)

    u = sub.add_parser("upload", help="upload a session folder to the server")
    u.add_argument("path")
    u.add_argument("--server-url", default="")
    u.add_argument("--api-token", default="", help="server API_TOKEN (or set HMATSU_API_TOKEN env; legacy ATHAN_API_TOKEN works)")
    u.set_defaults(func=cmd_upload)

    args = p.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
