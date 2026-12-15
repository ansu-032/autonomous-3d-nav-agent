"""Offline test suite for the Autonomous 3D Navigation AI Agent."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import httpx

from nav_agent.agent import run_navigation_agent, validate_result_against_schema
from nav_agent.config import load_llm_config
from nav_agent.geometry import (
    Obstacle,
    SceneConstraints,
    parse_and_validate_scene,
    prove_infeasibility,
    rank_routes,
    routes_distinct,
    segment_to_box_distance,
    validate_route,
)
from nav_agent.llm_client import (
    LLMResponse,
    LiveLLMClient,
    StubLLMClient,
    ToolCallRequest,
)
from nav_agent.tools import NavigationToolset
from run import main as cli_main

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = PROJECT_ROOT / "datasets"
SCHEMA_PATH = PROJECT_ROOT / "schema" / "result.schema.json"
EXAMPLE_RESULT_PATH = PROJECT_ROOT / "examples" / "sample_result_case_a.json"


def _make_basic_constraints() -> SceneConstraints:
    return parse_and_validate_scene(
        json.loads((DATASETS_DIR / "case_a.json").read_text(encoding="utf-8"))
    )


class TestGeometryAndValidation(unittest.TestCase):
    """Exact geometry, validation, distinctness, ranking, and infeasibility tests."""

    def test_sample_result_validates_against_schema(self) -> None:
        sample = json.loads(EXAMPLE_RESULT_PATH.read_text(encoding="utf-8"))
        validate_result_against_schema(sample, SCHEMA_PATH)

    def test_invalid_obstacle_clearance_and_exact_tolerance(self) -> None:
        constraints = _make_basic_constraints()
        # Segment passes through y=3.0 (clearance 0.0 to O1 [4,3,0]->[6,7,5]).
        bad = validate_route(
            [[1, 5, 2], [3.5, 3.0, 2], [6.5, 3.0, 2], [9, 5, 2]],
            constraints,
        )
        self.assertFalse(bad.is_valid)
        self.assertIn("obstacle_clearance", bad.failed_checks)

        # Segment touches exact clearance boundary y=2.5 (dist 0.5 to O1 y_min=3.0)
        # without clipping the (4, 3) corner on entry/exit.
        touching = validate_route(
            [[1, 5, 2], [3.4, 2.5, 2], [6.6, 2.5, 2], [9, 5, 2]],
            constraints,
        )
        self.assertTrue(touching.is_valid)
        self.assertEqual(touching.min_clearance_m, 0.5)

    def test_diagonal_segment_collision_caught(self) -> None:
        constraints = _make_basic_constraints()
        # Both waypoints are well outside O1, but diagonal segment slices across O1 corner.
        dist = segment_to_box_distance((3.5, 5.0, 2.0), (5.0, 7.2, 2.0), (4, 3, 0), (6, 7, 5))
        self.assertLess(dist, 0.5)

        res = validate_route(
            [[1, 5, 2], [3.5, 5.0, 2], [5.0, 7.2, 2], [9, 5, 2]],
            constraints,
        )
        self.assertFalse(res.is_valid)
        self.assertIn("obstacle_clearance", res.failed_checks)

    def test_maximum_altitude_violation(self) -> None:
        constraints = _make_basic_constraints()
        res = validate_route(
            [[1, 5, 2], [3, 5, 9.01], [7, 5, 9.01], [9, 5, 2]],
            constraints,
        )
        self.assertFalse(res.is_valid)
        self.assertIn("altitude", res.failed_checks)

    def test_maximum_distance_violation(self) -> None:
        constraints = _make_basic_constraints()
        # Detour far enough to exceed max_distance = 30 m while staying inside bounds.
        res = validate_route(
            [
                [1, 5, 2],
                [1, 10, 2],
                [1, 10, 9],
                [9, 10, 9],
                [9, 10, 2],
                [9, 5, 2],
            ],
            constraints,
        )
        self.assertFalse(res.is_valid)
        self.assertGreater(res.length_m, 30.0)
        self.assertIn("distance", res.failed_checks)

    def test_incorrect_waypoint_count(self) -> None:
        constraints = _make_basic_constraints()
        too_few = validate_route([[1, 5, 2]], constraints)
        self.assertFalse(too_few.is_valid)
        self.assertTrue(any("below_min" in e for e in too_few.structural_errors))

        # 31 valid-looking points along a clear path.
        too_many_wps = [[1, 5, 2]] + [
            [1 + (i / 30.0) * 6.5, 8.5, 2] for i in range(1, 30)
        ] + [[9, 5, 2]]
        self.assertEqual(len(too_many_wps), 31)
        too_many = validate_route(too_many_wps, constraints)
        self.assertFalse(too_many.is_valid)
        self.assertTrue(any("above_max" in e for e in too_many.structural_errors))

    def test_incorrect_start_and_end_coordinates(self) -> None:
        constraints = _make_basic_constraints()
        bad_start = validate_route([[1.1, 5, 2], [5, 8, 2], [9, 5, 2]], constraints)
        self.assertFalse(bad_start.is_valid)
        self.assertIn("first_waypoint_not_start", bad_start.structural_errors)

        bad_goal = validate_route([[1, 5, 2], [5, 8, 2], [8.9, 5, 2]], constraints)
        self.assertFalse(bad_goal.is_valid)
        self.assertIn("last_waypoint_not_goal", bad_goal.structural_errors)

    def test_distinctness_0_02m_sampling_and_ranking_tiebreakers(self) -> None:
        r_a = [(1.0, 5.0, 2.0), (5.0, 8.0, 2.0), (9.0, 5.0, 2.0)]
        r_wiggle = [(1.0, 5.0, 2.0), (5.0, 8.4, 2.0), (9.0, 5.0, 2.0)]
        r_far = [(1.0, 5.0, 2.0), (5.0, 2.0, 2.0), (9.0, 5.0, 2.0)]
        self.assertFalse(routes_distinct(r_a, r_wiggle))
        self.assertTrue(routes_distinct(r_a, r_far))

        # Primary metric within 0.001 m -> tie-breaker picks higher clearance for shortest,
        # then fewer waypoints.
        candidates = [
            {
                "id": "A",
                "waypoints": [[1, 5, 2], [4, 8, 2], [6, 8, 2], [9, 5, 2]],
                "length_m": 10.000,
                "min_clearance_m": 0.6,
            },
            {
                "id": "B",
                "waypoints": [[1, 5, 2], [5, 8, 2], [9, 5, 2]],
                "length_m": 10.0005,
                "min_clearance_m": 0.9,
            },
        ]
        ranked = rank_routes(candidates, "shortest")
        self.assertEqual(ranked[0]["id"], "B")
        self.assertEqual(ranked[0]["rank"], 1)

    def test_case_c_infeasibility_proven(self) -> None:
        case_c = parse_and_validate_scene(
            json.loads((DATASETS_DIR / "case_c.json").read_text(encoding="utf-8"))
        )
        proven, code, reason = prove_infeasibility(case_c)
        self.assertTrue(proven)
        self.assertEqual(code, "WALL_SEPARATES_START_GOAL")
        self.assertIn("wall", reason.lower())


class TestAgentAndCLI(unittest.TestCase):
    """End-to-end offline tests using StubLLMClient and temporary outputs."""

    def test_successful_three_distinct_routes_case_a(self) -> None:
        stub = StubLLMClient(
            [
                LLMResponse(
                    content="Check feasibility first.",
                    tool_calls=[ToolCallRequest("1", "check_feasibility", {})],
                ),
                LLMResponse(
                    content="Plan shortest route.",
                    tool_calls=[ToolCallRequest("2", "plan_routes", {"strategy": "shortest"})],
                ),
                LLMResponse(
                    content="Diversify to get 3 distinct routes.",
                    tool_calls=[ToolCallRequest("3", "plan_routes", {"strategy": "diversify"})],
                ),
                LLMResponse(
                    content="Finalize.",
                    tool_calls=[
                        ToolCallRequest(
                            "4",
                            "finalize_result",
                            {"explanation": "Found 3 distinct valid routes; R1 is shortest."},
                        )
                    ],
                ),
            ]
        )

        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "run.jsonl"
            result = run_navigation_agent(
                scene_path=DATASETS_DIR / "case_a.json",
                request_text="Find three routes and recommend the shortest.",
                log_path=log_path,
                llm_client=stub,
                schema_path=SCHEMA_PATH,
            )
            validate_result_against_schema(result, SCHEMA_PATH)
            self.assertEqual(result["status"], "ok")
            self.assertEqual(len(result["routes"]), 3)
            self.assertEqual(result["recommended_route_id"], result["routes"][0]["id"])
            # Verify all 3 returned routes are pairwise distinct.
            wps = [[tuple(p) for p in r["waypoints"]] for r in result["routes"]]
            self.assertTrue(routes_distinct(wps[0], wps[1]))
            self.assertTrue(routes_distinct(wps[0], wps[2]))
            self.assertTrue(routes_distinct(wps[1], wps[2]))
            # Direct route went through O1 and was logged in rejected_routes.
            self.assertTrue(len(result.get("rejected_routes", [])) >= 1)
            self.assertTrue(log_path.is_file())

    def test_invalid_route_rejected_and_retried(self) -> None:
        stub = StubLLMClient(
            [
                LLMResponse(
                    content="Try direct first.",
                    tool_calls=[ToolCallRequest("1", "plan_routes", {"strategy": "direct"})],
                ),
                LLMResponse(
                    content="Direct failed; try shortest and diversify.",
                    tool_calls=[ToolCallRequest("2", "plan_routes", {"strategy": "shortest"})],
                ),
                LLMResponse(
                    content="Diversify.",
                    tool_calls=[ToolCallRequest("3", "plan_routes", {"strategy": "diversify"})],
                ),
                LLMResponse(
                    content="Finalize.",
                    tool_calls=[
                        ToolCallRequest(
                            "4",
                            "finalize_result",
                            {"explanation": "Direct route was rejected; 3 valid routes found."},
                        )
                    ],
                ),
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            result = run_navigation_agent(
                scene_path=DATASETS_DIR / "case_a.json",
                request_text="Find three routes and recommend the shortest.",
                log_path=Path(tmp) / "run.jsonl",
                llm_client=stub,
                schema_path=SCHEMA_PATH,
            )
            validate_result_against_schema(result, SCHEMA_PATH)
            self.assertEqual(result["status"], "ok")
            self.assertEqual(result["attempts"], 3)
            self.assertIn("rejected_routes", result)
            self.assertEqual(result["rejected_routes"][0]["failed_checks"], ["obstacle_clearance"])

    def test_infeasible_scene_case_c(self) -> None:
        stub = StubLLMClient(
            [
                LLMResponse(
                    content="Check feasibility.",
                    tool_calls=[ToolCallRequest("1", "check_feasibility", {})],
                ),
                LLMResponse(
                    content="Infeasible.",
                    tool_calls=[
                        ToolCallRequest(
                            "2",
                            "finalize_result",
                            {"explanation": "Wall obstacle blocks the cross-section between start and goal."},
                        )
                    ],
                ),
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            result = run_navigation_agent(
                scene_path=DATASETS_DIR / "case_c.json",
                request_text="Find three routes and recommend the shortest.",
                log_path=Path(tmp) / "run.jsonl",
                llm_client=stub,
                schema_path=SCHEMA_PATH,
            )
            validate_result_against_schema(result, SCHEMA_PATH)
            self.assertEqual(result["status"], "infeasible")
            self.assertEqual(result["shortfall"]["kind"], "proven")
            self.assertEqual(result["shortfall"]["code"], "WALL_SEPARATES_START_GOAL")
            self.assertEqual(result["routes"], [])

    def test_session_persistence_revalidation_and_preference_change(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            session_file = Path(tmp) / "session.json"
            # Turn 1: Case A
            stub_a = StubLLMClient(
                [
                    LLMResponse("", [ToolCallRequest("1", "plan_routes", {"strategy": "shortest"})]),
                    LLMResponse("", [ToolCallRequest("2", "plan_routes", {"strategy": "diversify"})]),
                    LLMResponse("", [ToolCallRequest("3", "finalize_result", {"explanation": "Case A ok."})]),
                ]
            )
            res_a = run_navigation_agent(
                scene_path=DATASETS_DIR / "case_a.json",
                request_text="Find three routes and recommend the shortest.",
                session_path=session_file,
                log_path=Path(tmp) / "a.jsonl",
                llm_client=stub_a,
                schema_path=SCHEMA_PATH,
            )
            self.assertEqual(res_a["status"], "ok")

            # Turn 2: Case B obstacles + altitude 4 m (must keep distance=30, clearance=0.5, preference=shortest,
            # replace obstacles with Case B, and revalidate previous Case A routes!)
            stub_b = StubLLMClient(
                [
                    LLMResponse(
                        "",
                        [
                            ToolCallRequest(
                                "1",
                                "update_constraints",
                                {"obstacle_case": "Case B", "max_altitude": 4},
                            )
                        ],
                    ),
                    LLMResponse("", [ToolCallRequest("2", "plan_routes", {"strategy": "shortest"})]),
                    LLMResponse("", [ToolCallRequest("3", "plan_routes", {"strategy": "diversify"})]),
                    LLMResponse("", [ToolCallRequest("4", "plan_routes", {"strategy": "fine_grid"})]),
                    LLMResponse("", [ToolCallRequest("5", "finalize_result", {"explanation": "Case B replanned."})]),
                ]
            )
            res_b = run_navigation_agent(
                scene_path=DATASETS_DIR / "case_a.json",
                request_text="Use case B obstacles and limit altitude to 4 m.",
                session_path=session_file,
                log_path=Path(tmp) / "b.jsonl",
                llm_client=stub_b,
                schema_path=SCHEMA_PATH,
            )
            validate_result_against_schema(res_b, SCHEMA_PATH)
            self.assertEqual(res_b["constraints_applied"]["obstacle_ids"], ["O1", "O2"])
            self.assertEqual(res_b["constraints_applied"]["max_altitude"], 4)
            self.assertEqual(res_b["constraints_applied"]["max_distance"], 30)
            self.assertEqual(res_b["constraints_applied"]["clearance"], 0.5)
            self.assertEqual(res_b["preference"], "shortest")
            # At least one previous route from Case A (over O1 or -y) was invalidated by revalidation.
            self.assertTrue(len(res_b.get("rejected_routes", [])) >= 1)
            self.assertEqual(res_b["status"], "ok")

            # Turn 3: Change preference ONLY -> must NOT reset max_altitude=4 or obstacles=[O1, O2]!
            stub_c = StubLLMClient(
                [
                    LLMResponse("", [ToolCallRequest("1", "update_constraints", {"preference": "clearance"})]),
                    LLMResponse("", [ToolCallRequest("2", "plan_routes", {"strategy": "clearance"})]),
                    LLMResponse("", [ToolCallRequest("3", "finalize_result", {"explanation": "Best clearance selected."})]),
                ]
            )
            res_b_clr = run_navigation_agent(
                scene_path=DATASETS_DIR / "case_a.json",
                request_text="Now find the route with the greatest clearance among the feasible routes.",
                session_path=session_file,
                log_path=Path(tmp) / "b_clr.jsonl",
                llm_client=stub_c,
                schema_path=SCHEMA_PATH,
            )
            validate_result_against_schema(res_b_clr, SCHEMA_PATH)
            self.assertEqual(res_b_clr["preference"], "clearance")
            self.assertEqual(res_b_clr["constraints_applied"]["max_altitude"], 4)
            self.assertEqual(res_b_clr["constraints_applied"]["max_distance"], 30)
            self.assertEqual(res_b_clr["constraints_applied"]["obstacle_ids"], ["O1", "O2"])
            self.assertGreaterEqual(res_b_clr["routes"][0]["min_clearance_m"], 2.0)

    def test_malformed_input_via_cli_exit_zero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_scene = Path(tmp) / "bad_scene.json"
            bad_scene.write_text('{"id": "broken", "start": [0, 0]}', encoding="utf-8")
            out_file = Path(tmp) / "out.json"
            log_file = Path(tmp) / "log.jsonl"

            exit_code = cli_main(
                [
                    "--scene",
                    str(bad_scene),
                    "--request",
                    "Find routes",
                    "--out",
                    str(out_file),
                    "--log",
                    str(log_file),
                ]
            )
            self.assertEqual(exit_code, 0)
            data = json.loads(out_file.read_text(encoding="utf-8"))
            validate_result_against_schema(data, SCHEMA_PATH)
            self.assertEqual(data["status"], "error")
            self.assertEqual(data["error"]["code"], "MALFORMED_INPUT")

    def test_llm_failure_and_bounded_retries(self) -> None:
        failing_llm = StubLLMClient([RuntimeError("Simulated LLM outage")])
        with tempfile.TemporaryDirectory() as tmp:
            result = run_navigation_agent(
                scene_path=DATASETS_DIR / "case_a.json",
                request_text="Find three routes.",
                log_path=Path(tmp) / "llm_fail.jsonl",
                llm_client=failing_llm,
                schema_path=SCHEMA_PATH,
            )
            validate_result_against_schema(result, SCHEMA_PATH)
            self.assertEqual(result["status"], "error")
            self.assertEqual(result["error"]["code"], "LLM_FAILURE")

    def test_tool_failure_recovery_and_persistent_failure(self) -> None:
        class FlakyToolset(NavigationToolset):
            calls = 0
            fail_always = False

            def plan_routes(self, strategy: str):
                type(self).calls += 1
                if type(self).fail_always or type(self).calls <= 2:
                    raise RuntimeError("Simulated tool backend timeout")
                return super().plan_routes(strategy)

        # Case 1: Transient failure (fails twice, succeeds on retry #3 <= max 3 retries).
        FlakyToolset.calls = 0
        FlakyToolset.fail_always = False
        stub_recover = StubLLMClient(
            [
                LLMResponse("", [ToolCallRequest("1", "plan_routes", {"strategy": "shortest"})]),
                LLMResponse("", [ToolCallRequest("2", "plan_routes", {"strategy": "diversify"})]),
                LLMResponse("", [ToolCallRequest("3", "finalize_result", {"explanation": "Recovered after retries."})]),
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            log_recover = Path(tmp) / "recover.jsonl"
            res_ok = run_navigation_agent(
                scene_path=DATASETS_DIR / "case_a.json",
                request_text="Find three routes.",
                log_path=log_recover,
                llm_client=stub_recover,
                schema_path=SCHEMA_PATH,
                toolset_cls=FlakyToolset,
            )
            validate_result_against_schema(res_ok, SCHEMA_PATH)
            self.assertEqual(res_ok["status"], "ok")
            self.assertIn("tool_retry", log_recover.read_text(encoding="utf-8"))

        # Case 2: Persistent failure -> stops after 3 retries and returns TOOL_FAILURE.
        FlakyToolset.calls = 0
        FlakyToolset.fail_always = True
        stub_fail = StubLLMClient(
            [LLMResponse("", [ToolCallRequest("1", "plan_routes", {"strategy": "shortest"})])]
        )
        with tempfile.TemporaryDirectory() as tmp:
            res_err = run_navigation_agent(
                scene_path=DATASETS_DIR / "case_a.json",
                request_text="Find three routes.",
                log_path=Path(tmp) / "fail.jsonl",
                llm_client=stub_fail,
                schema_path=SCHEMA_PATH,
                toolset_cls=FlakyToolset,
            )
            validate_result_against_schema(res_err, SCHEMA_PATH)
            self.assertEqual(res_err["status"], "error")
            self.assertEqual(res_err["error"]["code"], "TOOL_FAILURE")
            self.assertEqual(FlakyToolset.calls, 4)  # 1 initial + 3 retries

    def test_provider_switching_env_and_http_adapters(self) -> None:
        with mock.patch.dict(
            os.environ,
            {
                "LLM_PROVIDER": "openai_compatible",
                "LLM_BASE_URL": "https://example.invalid/v1",
                "LLM_MODEL": "test-model",
                "LLM_API_KEY": "dummy-test-key",
            },
            clear=False,
        ):
            cfg_oai = load_llm_config()
            self.assertEqual(cfg_oai.provider, "openai_compatible")

            oai_transport = httpx.MockTransport(
                lambda req: httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": "tc1",
                                            "type": "function",
                                            "function": {
                                                "name": "get_state",
                                                "arguments": "{}",
                                            },
                                        }
                                    ],
                                }
                            }
                        ]
                    },
                )
            )
            client_oai = LiveLLMClient(
                cfg_oai, http_client=httpx.Client(transport=oai_transport)
            )
            resp_oai = client_oai.chat([{"role": "user", "content": "hi"}], [])
            self.assertEqual(resp_oai.tool_calls[0].name, "get_state")

        with mock.patch.dict(
            os.environ,
            {
                "LLM_PROVIDER": "ollama",
                "OLLAMA_BASE_URL": "http://localhost:11434",
                "OLLAMA_MODEL": "llama3.1",
            },
            clear=False,
        ):
            cfg_ol = load_llm_config()
            self.assertEqual(cfg_ol.provider, "ollama")

            ol_transport = httpx.MockTransport(
                lambda req: httpx.Response(
                    200,
                    json={
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "function": {
                                        "name": "check_feasibility",
                                        "arguments": {},
                                    }
                                }
                            ],
                        }
                    },
                )
            )
            client_ol = LiveLLMClient(
                cfg_ol, http_client=httpx.Client(transport=ol_transport)
            )
            resp_ol = client_ol.chat([{"role": "user", "content": "hi"}], [])
            self.assertEqual(resp_ol.tool_calls[0].name, "check_feasibility")

        # Verify empty LLM_BASE_URL falls back to OPENAI_BASE_URL, /chat/completions suffix is not doubled,
        # and keyless local OpenAI-compatible URLs work cleanly.
        seen_urls: list[str] = []
        with mock.patch.dict(
            os.environ,
            {
                "LLM_PROVIDER": "openai-compatible",
                "LLM_BASE_URL": "",
                "OPENAI_BASE_URL": "http://127.0.0.1:8000/v1/chat/completions",
                "LLM_MODEL": "",
                "OPENAI_MODEL": "local-model",
                "LLM_API_KEY": "",
                "OPENAI_API_KEY": "",
            },
            clear=False,
        ):
            cfg_local = load_llm_config()
            self.assertEqual(cfg_local.provider, "openai_compatible")
            self.assertEqual(cfg_local.model, "local-model")

            def _capture(req: httpx.Request) -> httpx.Response:
                seen_urls.append(str(req.url))
                return httpx.Response(
                    200,
                    json={"choices": [{"message": {"content": "ok", "tool_calls": []}}]},
                )

            client_local = LiveLLMClient(
                cfg_local, http_client=httpx.Client(transport=httpx.MockTransport(_capture))
            )
            resp_local = client_local.chat([{"role": "user", "content": "hi"}], [])
            self.assertEqual(resp_local.content, "ok")
            self.assertEqual(seen_urls, ["http://127.0.0.1:8000/v1/chat/completions"])


if __name__ == "__main__":
    unittest.main()
