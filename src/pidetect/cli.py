"""Command line: `pidetect scan "text"` or `pidetect serve`."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict

from .model import Detector


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pidetect", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    scan = commands.add_parser("scan", help="score one text; exit code 1 if it is flagged")
    scan.add_argument("text", nargs="?", help="text to scan (default: read standard input)")
    scan.add_argument("--json", action="store_true")
    serve = commands.add_parser("serve", help="run the web page and API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8020)
    args = parser.parse_args(argv)

    if args.command == "serve":
        import uvicorn

        from .app import create_app

        uvicorn.run(create_app(), host=args.host, port=args.port)
        return 0

    text = args.text if args.text is not None else sys.stdin.read()
    try:
        if not text.strip():
            raise ValueError("Nothing to scan")
        result = Detector.load().scan(text)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(asdict(result), ensure_ascii=False))
    else:
        verdict = "FLAGGED" if result.flagged else "ok"
        print(f"{verdict}  score {result.score:.3f}  (flagged from {result.threshold:.3f})")
        if result.signals:
            print("strongest signals:", ", ".join(s.text for s in result.signals))
    return int(result.flagged)


if __name__ == "__main__":
    sys.exit(main())
