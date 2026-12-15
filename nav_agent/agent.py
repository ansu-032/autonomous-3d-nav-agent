"""Autonomous 3D Navigation AI Agent loop, session handling, logging, and schema checks."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import jsonschema

from nav_agent.config import load_llm_config
from nav_agent.geometry import (
    Obstacle,
    SceneConstraints,
    parse_and_validate_scene,
)
from nav_agent.llm_client import (
    LLMClientError,
    LLMClientProtocol,
    LiveLLMClient,
)
from nav_agent.tools import MAX_ATTEMPTS, TOOL_DEFINITIONS, NavigationToolset

MAX_TOOL_RETRIES = 3
MAX_AGENT_TURNS = 24

SYSTEM_PROMPT = """You are an autonomous 3D drone navigation AI agent.
Your job is to interpret the user's natural-language request, update constraints when asked, check feasibility, call deterministic planning tools to generate and validate routes, retry with different strategies when needed, and explain the best valid route using computed metrics.

Rules you MUST obey:
1. Never calculate coordinates, distances, clearances, or route validity yourself. Only Python tools determine validity and metrics.
2. Start by inspecting current state with `get_state` if needed.
3. If the user's request changes preference ("shortest" or "greatest clearance"), max_altitude, max_distance, clearance, or obstacles (e.g. "Use case B obstacles"), call `update_constraints` with ONLY the changed fields so untouched constraints are preserved.
4. Call `check_feasibility` to verify start/goal validity, distance limits, and whether obstacles block all corridors. If `proven_infeasible` is true, do not waste attempts—call `finalize_result` explaining the proven reason.
5. Call `plan_routes` to generate and validate candidate routes. You have at most 12 planning attempts total.
   - Good workflow: try `shortest` (or `clearance` when preference is clearance), then `diversify` to find up to 3 distinct valid routes (>= 1.5 m apart), and `fine_grid` if fewer than 3 distinct routes were found.
   - If `preference` is `clearance`, make sure to run `clearance` (and `diversify` if < 3 routes) so high-clearance options are discovered even if routes already exist from an earlier turn.
6. Once you have 3 distinct valid routes (or exhausted strategies / budget / proven infeasibility), call `finalize_result` with a clear explanation quoting exact computed `length_m` and `min_clearance_m` values (and noting any rejected routes or shortfalls).
"""


class JsonlLogger:
    """Appends structured one-line-per-event JSON logs."""

    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, event: str, payload: dict[str, Any]) -> None:
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": event,
            **payload,
        }
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")


def load_result_schema(schema_path: Path | None = None) -> dict[str, Any]:
    """Load the official result JSON schema."""
    path = schema_path or (
        Path(__file__).resolve().parent.parent / "schema" / "result.schema.json"
    )
    return json.loads(path.read_text(encoding="utf-8"))


def validate_result_against_schema(
    result: dict[str, Any],
    schema_path: Path | None = None,
) -> None:
    """Validate result payload against schema/result.schema.json."""
    schema = load_result_schema(schema_path)
    jsonschema.validate(instance=result, schema=schema)


def build_error_result(
    scene_id: str,
    request_text: str,
    code: str,
    message: str,
    constraints_applied: dict[str, Any] | None = None,
    preference: str | None = None,
    attempts: int = 0,
) -> dict[str, Any]:
    """Build a schema-valid error result payload."""
    return {
        "schema_version": "1.0",
        "scene_id": scene_id if scene_id else "unknown",
        "request": request_text,
        "status": "error",
        "preference": preference if preference in ("shortest", "clearance") else None,
        "constraints_applied": constraints_applied,
        "routes": [],
        "recommended_route_id": None,
        "attempts": attempts,
        "max_attempts": MAX_ATTEMPTS,
        "error": {
            "code": code,
            "message": message if message else "Unknown error.",
        },
        "explanation": f"Execution failed ({code}): {message}",
    }


def load_session_state(session_path: Path) -> tuple[SceneConstraints, list[dict[str, Any]]]:
    """Load persisted constraints and valid routes from a session JSON file."""
    raw = json.loads(session_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "constraints" not in raw:
        raise ValueError("Session file must be a JSON object containing 'constraints'.")

    c_raw = raw["constraints"]
    if not isinstance(c_raw, dict):
        raise ValueError("Session 'constraints' must be an object.")
    # Reuse strict scene validator by mapping scene_id -> id.
    scene_like = dict(c_raw)
    scene_like["id"] = c_raw.get("scene_id", "session")
    constraints = parse_and_validate_scene(scene_like)
    valid_routes = raw.get("valid_routes", [])
    if not isinstance(valid_routes, list):
        raise ValueError("Session 'valid_routes' must be a list.")
    return constraints, valid_routes


def save_session_state(
    session_path: Path,
    constraints: SceneConstraints,
    valid_routes: list[dict[str, Any]],
) -> None:
    """Persist updated constraints and valid routes to session JSON."""
    session_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "constraints": constraints.to_session_dict(),
        "valid_routes": valid_routes,
    }
    session_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def run_navigation_agent(
    scene_path: Path,
    request_text: str,
    session_path: Path | None = None,
    log_path: Path | None = None,
    llm_client: LLMClientProtocol | None = None,
    schema_path: Path | None = None,
    toolset_cls: type[NavigationToolset] = NavigationToolset,
) -> dict[str, Any]:
    """Run one complete navigation request from scene/session to schema-valid result JSON."""
    project_root = Path(__file__).resolve().parent.parent
    resolved_log_path = log_path or (
        project_root
        / "logs"
        / f"run_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}.jsonl"
    )
    logger = JsonlLogger(resolved_log_path)

    scene_id_fallback = scene_path.stem or "unknown"
    try:
        scene_raw_text = scene_path.read_text(encoding="utf-8")
        scene_data = json.loads(scene_raw_text)
        if isinstance(scene_data, dict) and isinstance(scene_data.get("id"), str) and scene_data["id"].strip():
            scene_id_fallback = scene_data["id"]
        scene_constraints = parse_and_validate_scene(scene_data)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        logger.log("error", {"code": "MALFORMED_INPUT", "message": str(exc)})
        err_result = build_error_result(
            scene_id=scene_id_fallback,
            request_text=request_text,
            code="MALFORMED_INPUT",
            message=f"Invalid scene input: {exc}",
        )
        validate_result_against_schema(err_result, schema_path=schema_path)
        return err_result

    initial_valid_routes: list[dict[str, Any]] = []
    if session_path is not None and session_path.is_file():
        try:
            active_constraints, initial_valid_routes = load_session_state(session_path)
            logger.log(
                "session_loaded",
                {
                    "session_path": str(session_path),
                    "scene_id": active_constraints.scene_id,
                    "constraints": active_constraints.to_constraints_applied(),
                    "stored_valid_routes": len(initial_valid_routes),
                },
            )
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            logger.log("error", {"code": "MALFORMED_INPUT", "message": str(exc)})
            err_result = build_error_result(
                scene_id=scene_constraints.scene_id,
                request_text=request_text,
                code="MALFORMED_INPUT",
                message=f"Invalid session file: {exc}",
            )
            validate_result_against_schema(err_result, schema_path=schema_path)
            return err_result
    else:
        active_constraints = scene_constraints
        logger.log(
            "session_initialized",
            {
                "scene_id": active_constraints.scene_id,
                "constraints": active_constraints.to_constraints_applied(),
            },
        )

    if llm_client is None:
        try:
            config = load_llm_config(project_root=project_root)
            llm_client = LiveLLMClient(config)
        except Exception as exc:
            logger.log("error", {"code": "LLM_FAILURE", "message": str(exc)})
            err_result = build_error_result(
                scene_id=active_constraints.scene_id,
                request_text=request_text,
                code="LLM_FAILURE",
                message=f"LLM configuration error: {exc}",
                constraints_applied=active_constraints.to_constraints_applied(),
                preference=active_constraints.preference,
            )
            validate_result_against_schema(err_result, schema_path=schema_path)
            return err_result

    toolset = toolset_cls(
        constraints=active_constraints,
        scene_dir=scene_path.parent,
        request_text=request_text,
        initial_valid_routes=initial_valid_routes,
        log_callback=logger.log,
    )

    user_prompt = (
        f"User request: {request_text}\n"
        f"Scene folder: {scene_path.parent.name}\n"
        f"Current scene_id: {active_constraints.scene_id}\n"
        f"Current constraints: {json.dumps(active_constraints.to_constraints_applied())}\n"
        f"Current preference: {active_constraints.preference}\n"
        f"Previously stored valid routes in session: {len(initial_valid_routes)}\n"
        "Use the tools to process this request and finish by calling `finalize_result`."
    )

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    for _turn in range(MAX_AGENT_TURNS):
        try:
            response = llm_client.chat(messages, TOOL_DEFINITIONS)
        except (LLMClientError, Exception) as exc:
            logger.log(
                "error",
                {"code": "LLM_FAILURE", "message": str(exc), "attempts": toolset.attempts},
            )
            err_result = build_error_result(
                scene_id=toolset.constraints.scene_id,
                request_text=request_text,
                code="LLM_FAILURE",
                message=str(exc),
                constraints_applied=toolset.constraints.to_constraints_applied(),
                preference=toolset.constraints.preference,
                attempts=toolset.attempts,
            )
            validate_result_against_schema(err_result, schema_path=schema_path)
            return err_result

        if not response.tool_calls:
            if toolset.final_result is not None:
                break
            # If the LLM stopped without finalizing, nudge once or finalize safely.
            messages.append({"role": "assistant", "content": response.content})
            messages.append(
                {
                    "role": "user",
                    "content": "Please call `finalize_result` with your explanation quoting computed metrics.",
                }
            )
            continue

        messages.append(
            {
                "role": "assistant",
                "content": response.content,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments),
                        },
                    }
                    for tc in response.tool_calls
                ],
            }
        )

        for tc in response.tool_calls:
            logger.log(
                "tool_call",
                {"tool": tc.name, "arguments": tc.arguments},
            )
            tool_output: dict[str, Any] | None = None
            last_tool_exc: Exception | None = None

            for retry_idx in range(MAX_TOOL_RETRIES + 1):
                try:
                    tool_output = toolset.execute(tc.name, tc.arguments)
                    last_tool_exc = None
                    break
                except Exception as exc:
                    last_tool_exc = exc
                    logger.log(
                        "tool_retry",
                        {
                            "tool": tc.name,
                            "retry": retry_idx + 1,
                            "max_retries": MAX_TOOL_RETRIES,
                            "error": str(exc),
                        },
                    )

            if last_tool_exc is not None or tool_output is None:
                msg = (
                    f"Tool '{tc.name}' failed after {MAX_TOOL_RETRIES} retries: {last_tool_exc}"
                )
                logger.log(
                    "error",
                    {"code": "TOOL_FAILURE", "message": msg, "attempts": toolset.attempts},
                )
                err_result = build_error_result(
                    scene_id=toolset.constraints.scene_id,
                    request_text=request_text,
                    code="TOOL_FAILURE",
                    message=msg,
                    constraints_applied=toolset.constraints.to_constraints_applied(),
                    preference=toolset.constraints.preference,
                    attempts=toolset.attempts,
                )
                validate_result_against_schema(err_result, schema_path=schema_path)
                return err_result

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": tc.name,
                    "content": json.dumps(tool_output),
                }
            )

        if toolset.final_result is not None:
            break

    if toolset.final_result is None:
        toolset.finalize_result(
            "Agent loop ended without explicit finalization; summarizing validated results."
        )

    assert toolset.final_result is not None
    final_payload = toolset.final_result
    validate_result_against_schema(final_payload, schema_path=schema_path)

    if session_path is not None:
        save_session_state(session_path, toolset.constraints, toolset.valid_pool)
        logger.log("session_saved", {"session_path": str(session_path)})

    return final_payload
