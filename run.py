"""Single-command CLI launcher for the Autonomous 3D Navigation AI Agent."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from nav_agent.agent import (
    build_error_result,
    run_navigation_agent,
    validate_result_against_schema,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Autonomous 3D Navigation AI Agent CLI"
    )
    parser.add_argument(
        "--scene",
        required=True,
        help="Path to the input scene JSON file.",
    )
    parser.add_argument(
        "--request",
        required=True,
        help="Natural-language navigation request.",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Output path for the result JSON file.",
    )
    parser.add_argument(
        "--session",
        default=None,
        help="Optional session JSON path to persist constraints across calls.",
    )
    parser.add_argument(
        "--log",
        default=None,
        help="Optional JSONL log file path (defaults to logs/).",
    )

    args = parser.parse_args(argv)
    scene_path = Path(args.scene)
    out_path = Path(args.out)
    session_path = Path(args.session) if args.session else None
    log_path = Path(args.log) if args.log else None

    try:
        result = run_navigation_agent(
            scene_path=scene_path,
            request_text=args.request,
            session_path=session_path,
            log_path=log_path,
        )
    except Exception as exc:  # pragma: no cover - defensive fallback
        result = build_error_result(
            scene_id=scene_path.stem or "unknown",
            request_text=args.request,
            code="OTHER",
            message=f"Unexpected error: {exc}",
        )
        validate_result_against_schema(result)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
