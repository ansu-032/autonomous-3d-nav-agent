"""Five deterministic tools exposed to the navigation LLM agent."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable

from nav_agent.geometry import (
    Obstacle,
    SceneConstraints,
    parse_and_validate_scene,
    prove_infeasibility,
    rank_routes,
    routes_distinct,
    validate_route,
)
from nav_agent.planner import generate_candidate_routes

MAX_ATTEMPTS = 12


TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_state",
            "description": (
                "Read current environment constraints, valid distinct routes found so far, "
                "rejected routes, and remaining planning attempt budget."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_constraints",
            "description": (
                "Update only the constraints explicitly changed by the user's request while "
                "preserving all unchanged constraints and revalidating any existing routes. "
                "Use obstacle_case (e.g. 'case B' or 'case_b.json') to load obstacles from a named case file."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "preference": {
                        "type": "string",
                        "enum": ["shortest", "clearance"],
                        "description": "Route ranking preference.",
                    },
                    "max_altitude": {
                        "type": "number",
                        "description": "New maximum altitude cap in metres.",
                    },
                    "max_distance": {
                        "type": "number",
                        "description": "New maximum total travel distance in metres (> 0).",
                    },
                    "clearance": {
                        "type": "number",
                        "description": "New minimum obstacle clearance in metres (>= 0).",
                    },
                    "obstacle_case": {
                        "type": "string",
                        "description": "Case reference (e.g. 'Case B', 'case_b.json') whose obstacles replace the current obstacle set.",
                    },
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_feasibility",
            "description": (
                "Run deterministic feasibility analysis (start/goal validity, straight-line distance, "
                "and conservative voxel separation proof) under current constraints."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "plan_routes",
            "description": (
                "Generate candidate routes deterministically using the chosen strategy and validate "
                "every segment against all constraints. Counts as 1 planning attempt (max 12)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "strategy": {
                        "type": "string",
                        "enum": ["direct", "shortest", "clearance", "diversify", "fine_grid"],
                        "description": "Route generation strategy to run.",
                    }
                },
                "required": ["strategy"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finalize_result",
            "description": (
                "Rank up to 3 distinct valid routes according to the active preference and build "
                "the final structured result with an explanation quoting computed metrics."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "explanation": {
                        "type": "string",
                        "description": "Short recommendation or failure explanation quoting computed metrics.",
                    }
                },
                "required": ["explanation"],
                "additionalProperties": False,
            },
        },
    },
]


def _resolve_case_file(scene_dir: Path, case_ref: str) -> Path:
    """Resolve a reference like 'Case B' or 'case_b.json' inside the scene directory."""
    raw = case_ref.strip()
    direct = scene_dir / raw
    if direct.is_file():
        return direct
    if not raw.lower().endswith(".json"):
        with_ext = scene_dir / f"{raw}.json"
        if with_ext.is_file():
            return with_ext

    match = re.search(r"case[\s_-]*([a-z0-9]+)", raw, re.IGNORECASE)
    if match:
        token = match.group(1).lower()
        for candidate_name in (f"case_{token}.json", f"case{token}.json"):
            candidate = scene_dir / candidate_name
            if candidate.is_file():
                return candidate

    raise ValueError(f"Could not resolve obstacle case '{case_ref}' in '{scene_dir}'.")


def _select_top_distinct_routes(
    valid_pool: list[dict[str, Any]],
    preference: str,
    limit: int = 3,
) -> list[dict[str, Any]]:
    """Select up to `limit` pairwise distinct (>= 1.5 m) routes ordered by preference."""
    ordered = rank_routes(valid_pool, preference)
    selected: list[dict[str, Any]] = []
    for cand in ordered:
        wp_cand = [tuple(float(v) for v in p) for p in cand["waypoints"]]
        if all(
            routes_distinct(
                wp_cand,
                [tuple(float(v) for v in p) for p in existing["waypoints"]],
            )
            for existing in selected
        ):
            selected.append(cand)
            if len(selected) == limit:
                break
    return rank_routes(selected, preference)


class NavigationToolset:
    """Stateful deterministic tool backend for a single agent request."""

    def __init__(
        self,
        constraints: SceneConstraints,
        scene_dir: Path,
        request_text: str,
        initial_valid_routes: list[dict[str, Any]] | None = None,
        log_callback: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        self.constraints = constraints
        self.scene_dir = scene_dir
        self.request_text = request_text
        self.log_callback = log_callback

        self.attempts = 0
        self.valid_pool: list[dict[str, Any]] = list(initial_valid_routes or [])
        self.rejected_routes: list[dict[str, Any]] = []
        self._rejected_seen: set[tuple[tuple[tuple[float, ...], ...], tuple[str, ...]]] = set()
        self._next_route_num = 1
        self._next_reject_num = 1
        self._proven_infeasible: tuple[str, str] | None = None
        self.final_result: dict[str, Any] | None = None

    def _log(self, event: str, payload: dict[str, Any]) -> None:
        if self.log_callback is not None:
            self.log_callback(event, payload)

    def _current_distinct_routes(self) -> list[dict[str, Any]]:
        return _select_top_distinct_routes(
            self.valid_pool, self.constraints.preference, limit=3
        )

    def _record_rejection(
        self,
        waypoints: list[list[float]],
        failed_checks: list[str],
    ) -> None:
        checks_to_record = list(failed_checks) if failed_checks else ["bounds"]
        sig = (
            tuple(tuple(round(float(v), 4) for v in p) for p in waypoints),
            tuple(sorted(checks_to_record)),
        )
        if sig in self._rejected_seen:
            return
        self._rejected_seen.add(sig)
        self.rejected_routes.append(
            {
                "id": f"X{self._next_reject_num}",
                "waypoints": waypoints,
                "failed_checks": checks_to_record,
            }
        )
        self._next_reject_num += 1

    def revalidate_existing_routes(self) -> dict[str, int]:
        """Revalidate previously stored valid routes against updated constraints."""
        kept: list[dict[str, Any]] = []
        invalidated = 0
        for route in self.valid_pool:
            wps = route["waypoints"]
            res = validate_route(wps, self.constraints)
            if res.is_valid:
                updated = dict(route)
                updated["length_m"] = res.length_m
                updated["min_clearance_m"] = res.min_clearance_m
                updated["validation"] = {"status": "valid", "checks": res.checks}
                kept.append(updated)
            else:
                invalidated += 1
                self._record_rejection(wps, res.failed_checks)
        self.valid_pool = kept
        self._log(
            "revalidation",
            {"kept": len(kept), "invalidated": invalidated},
        )
        return {"kept": len(kept), "invalidated": invalidated}

    def get_state(self) -> dict[str, Any]:
        """Tool: return active constraints, distinct routes count, and attempt budget."""
        distinct = self._current_distinct_routes()
        return {
            "scene_id": self.constraints.scene_id,
            "preference": self.constraints.preference,
            "constraints": self.constraints.to_constraints_applied(),
            "bounds": {
                "min": list(self.constraints.bounds_min),
                "max": list(self.constraints.bounds_max),
            },
            "distinct_valid_routes_count": len(distinct),
            "valid_routes": [
                {
                    "id": r["id"],
                    "rank": r["rank"],
                    "length_m": r["length_m"],
                    "min_clearance_m": r["min_clearance_m"],
                    "waypoint_count": len(r["waypoints"]),
                }
                for r in distinct
            ],
            "rejected_count": len(self.rejected_routes),
            "attempts_used": self.attempts,
            "attempts_remaining": MAX_ATTEMPTS - self.attempts,
            "proven_infeasible": (
                {
                    "code": self._proven_infeasible[0],
                    "reason": self._proven_infeasible[1],
                }
                if self._proven_infeasible
                else None
            ),
        }

    def update_constraints(
        self,
        preference: str | None = None,
        max_altitude: float | None = None,
        max_distance: float | None = None,
        clearance: float | None = None,
        obstacle_case: str | None = None,
    ) -> dict[str, Any]:
        """Tool: update only explicitly supplied constraints and revalidate existing routes."""
        changed: list[str] = []
        constraints_changed = False

        if preference is not None:
            if preference not in ("shortest", "clearance"):
                raise ValueError("preference must be 'shortest' or 'clearance'.")
            if preference != self.constraints.preference:
                self.constraints.preference = preference
                changed.append("preference")

        if max_altitude is not None:
            val = float(max_altitude)
            self.constraints.max_altitude = val
            changed.append("max_altitude")
            constraints_changed = True

        if max_distance is not None:
            val = float(max_distance)
            if val <= 0:
                raise ValueError("max_distance must be > 0.")
            self.constraints.max_distance = val
            changed.append("max_distance")
            constraints_changed = True

        if clearance is not None:
            val = float(clearance)
            if val < 0:
                raise ValueError("clearance must be >= 0.")
            self.constraints.clearance = val
            changed.append("clearance")
            constraints_changed = True

        if obstacle_case is not None:
            case_path = _resolve_case_file(self.scene_dir, obstacle_case)
            raw_case = json.loads(case_path.read_text(encoding="utf-8"))
            parsed_case = parse_and_validate_scene(raw_case)
            self.constraints.obstacles = list(parsed_case.obstacles)
            self.constraints.scene_id = parsed_case.scene_id
            changed.append(f"obstacles({case_path.name})")
            constraints_changed = True

        reval_summary = {"kept": len(self.valid_pool), "invalidated": 0}
        if constraints_changed:
            self._proven_infeasible = None
            reval_summary = self.revalidate_existing_routes()

        self._log(
            "constraints_updated",
            {
                "changed": changed,
                "constraints": self.constraints.to_constraints_applied(),
                "preference": self.constraints.preference,
                "revalidation": reval_summary,
            },
        )
        state = self.get_state()
        state["changed_fields"] = changed
        state["revalidation"] = reval_summary
        return state

    def check_feasibility(self) -> dict[str, Any]:
        """Tool: run deterministic infeasibility / feasibility check."""
        is_inf, code, reason = prove_infeasibility(self.constraints)
        if is_inf and code is not None:
            self._proven_infeasible = (code, reason)
        else:
            self._proven_infeasible = None
        self._log(
            "feasibility_check",
            {
                "feasible_corridor_exists": not is_inf,
                "shortfall_code": code,
                "reason": reason,
            },
        )
        return {
            "proven_infeasible": is_inf,
            "code": code,
            "reason": reason,
        }

    def plan_routes(self, strategy: str) -> dict[str, Any]:
        """Tool: generate and deterministically validate candidate routes (1 attempt)."""
        if self.attempts >= MAX_ATTEMPTS:
            return {
                "error": "Attempt budget exhausted (12/12).",
                "attempts_used": self.attempts,
                "attempts_remaining": 0,
                "distinct_valid_routes_count": len(self._current_distinct_routes()),
            }

        self.attempts += 1
        existing_wps = [
            [tuple(float(v) for v in p) for p in r["waypoints"]]
            for r in self._current_distinct_routes()
        ]
        raw_candidates = generate_candidate_routes(
            self.constraints,
            strategy=strategy,
            existing_routes=existing_wps,
        )

        accepted_now: list[dict[str, Any]] = []
        rejected_now: list[dict[str, Any]] = []
        non_distinct_count = 0

        for cand_wps in raw_candidates:
            res = validate_route(cand_wps, self.constraints)
            if not res.is_valid:
                self._record_rejection(cand_wps, res.failed_checks)
                rejected_now.append(
                    {
                        "failed_checks": res.failed_checks,
                        "structural_errors": res.structural_errors,
                        "length_m": res.length_m,
                        "min_clearance_m": res.min_clearance_m,
                    }
                )
                continue

            # Check whether this candidate is distinct from existing pool OR improves a corridor.
            cand_pts = [tuple(float(v) for v in p) for p in cand_wps]
            is_distinct_from_all = all(
                routes_distinct(
                    cand_pts,
                    [tuple(float(v) for v in p) for p in r["waypoints"]],
                )
                for r in self.valid_pool
            )
            # Also keep if it shares a corridor with an existing route but improves primary metric.
            improves_existing = False
            if not is_distinct_from_all:
                for idx, r in enumerate(self.valid_pool):
                    r_pts = [tuple(float(v) for v in p) for p in r["waypoints"]]
                    if not routes_distinct(cand_pts, r_pts):
                        if self.constraints.preference == "clearance":
                            if res.min_clearance_m > r["min_clearance_m"] + 0.001:
                                improves_existing = True
                                self.valid_pool[idx] = {
                                    "id": r["id"],
                                    "rank": 1,
                                    "waypoints": cand_wps,
                                    "length_m": res.length_m,
                                    "min_clearance_m": res.min_clearance_m,
                                    "validation": {"status": "valid", "checks": res.checks},
                                }
                        else:
                            if res.length_m < r["length_m"] - 0.001:
                                improves_existing = True
                                self.valid_pool[idx] = {
                                    "id": r["id"],
                                    "rank": 1,
                                    "waypoints": cand_wps,
                                    "length_m": res.length_m,
                                    "min_clearance_m": res.min_clearance_m,
                                    "validation": {"status": "valid", "checks": res.checks},
                                }

            if is_distinct_from_all:
                route_obj = {
                    "id": f"R{self._next_route_num}",
                    "rank": 1,
                    "waypoints": cand_wps,
                    "length_m": res.length_m,
                    "min_clearance_m": res.min_clearance_m,
                    "validation": {"status": "valid", "checks": res.checks},
                }
                self._next_route_num += 1
                self.valid_pool.append(route_obj)
                accepted_now.append(
                    {
                        "id": route_obj["id"],
                        "length_m": route_obj["length_m"],
                        "min_clearance_m": route_obj["min_clearance_m"],
                        "waypoint_count": len(cand_wps),
                    }
                )
            elif not improves_existing:
                non_distinct_count += 1

        distinct = self._current_distinct_routes()
        self._log(
            "validation_outcome",
            {
                "attempt": self.attempts,
                "strategy": strategy,
                "candidates_generated": len(raw_candidates),
                "accepted_new": len(accepted_now),
                "rejected_invalid": len(rejected_now),
                "rejected_non_distinct": non_distinct_count,
                "distinct_valid_total": len(distinct),
            },
        )
        return {
            "attempt": self.attempts,
            "attempts_remaining": MAX_ATTEMPTS - self.attempts,
            "strategy": strategy,
            "accepted_new": accepted_now,
            "rejected_invalid": rejected_now,
            "rejected_non_distinct": non_distinct_count,
            "distinct_valid_routes_count": len(distinct),
            "current_top_routes": [
                {
                    "id": r["id"],
                    "rank": r["rank"],
                    "length_m": r["length_m"],
                    "min_clearance_m": r["min_clearance_m"],
                }
                for r in distinct
            ],
        }

    def finalize_result(self, explanation: str) -> dict[str, Any]:
        """Tool: rank validated routes, enforce Honesty Rule, and build final JSON payload."""
        # Re-run deterministic ranking on top <= 3 distinct valid routes.
        ranked_routes = self._current_distinct_routes()
        # Re-assign clean sequential IDs R1..Rk matching final rank order only if needed?
        # Keep stable route IDs; rank 1 is recommended_route_id.
        recommended_id = ranked_routes[0]["id"] if ranked_routes else None

        # Verify infeasibility proof if no routes were found.
        if not ranked_routes and self._proven_infeasible is None:
            is_inf, code, reason = prove_infeasibility(self.constraints)
            if is_inf and code is not None:
                self._proven_infeasible = (code, reason)

        payload: dict[str, Any] = {
            "schema_version": "1.0",
            "scene_id": self.constraints.scene_id,
            "request": self.request_text,
            "status": "ok",
            "preference": self.constraints.preference,
            "constraints_applied": self.constraints.to_constraints_applied(),
            "routes": ranked_routes,
            "recommended_route_id": recommended_id,
            "attempts": self.attempts,
            "max_attempts": MAX_ATTEMPTS,
            "explanation": explanation.strip() if explanation and explanation.strip() else "Navigation completed.",
        }
        if self.rejected_routes:
            payload["rejected_routes"] = self.rejected_routes

        count = len(ranked_routes)
        if count == 3:
            payload["status"] = "ok"
        elif 1 <= count <= 2:
            payload["status"] = "partial"
            payload["shortfall"] = {
                "kind": "budget_exhausted",
                "code": "SEARCH_BUDGET_EXHAUSTED",
                "reason": (
                    f"Found {count} distinct valid route(s) within {self.attempts} planning attempt(s); "
                    "search stopped before finding 3 distinct routes."
                ),
            }
        elif self._proven_infeasible is not None:
            code, reason = self._proven_infeasible
            payload["status"] = "infeasible"
            payload["shortfall"] = {
                "kind": "proven",
                "code": code,
                "reason": reason if len(reason) >= 10 else f"Infeasible: {reason}",
            }
        else:
            payload["status"] = "not_found"
            payload["shortfall"] = {
                "kind": "budget_exhausted",
                "code": "SEARCH_BUDGET_EXHAUSTED",
                "reason": (
                    f"No valid route found after {self.attempts} planning attempt(s) "
                    "and infeasibility could not be mathematically proven."
                ),
            }

        self.final_result = payload
        self._log(
            "decision_summary",
            {
                "status": payload["status"],
                "recommended_route_id": recommended_id,
                "routes_count": count,
                "attempts": self.attempts,
                "explanation": payload["explanation"],
            },
        )
        return {
            "status": payload["status"],
            "recommended_route_id": recommended_id,
            "routes_count": count,
            "attempts": self.attempts,
        }

    def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Dispatch a tool call by name."""
        if name == "get_state":
            return self.get_state()
        if name == "update_constraints":
            return self.update_constraints(**arguments)
        if name == "check_feasibility":
            return self.check_feasibility()
        if name == "plan_routes":
            return self.plan_routes(**arguments)
        if name == "finalize_result":
            return self.finalize_result(**arguments)
        raise ValueError(f"Unknown tool '{name}'.")
