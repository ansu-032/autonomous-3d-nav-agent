# Autonomous 3D Navigation AI Agent

An LLM-driven autonomous 3D drone navigation agent that interprets natural-language routing instructions, selects and invokes deterministic 3D path-planning and validation tools, retries invalid routes within bounded limits, maintains multi-turn constraint state via `--session`, and outputs results conforming to `schema/result.schema.json`.

---

## 1. Installation

Python **3.10+** is recommended.

```bash
pip install -r requirements.txt
```

---

## 2. Environment Configuration

Copy `.env.example` to `.env` and choose your LLM backend using a single setting (`LLM_PROVIDER`) with no code changes:

```bash
cp .env.example .env
```

### Option A: OpenAI-Compatible Endpoint (OpenAI, Google Gemini OpenAI endpoint, Groq, OpenRouter, etc.)
```env
LLM_PROVIDER=openai_compatible
LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
LLM_MODEL=gemini-2.5-flash
LLM_API_KEY=<your-api-key>
```

### Option B: Local Ollama Model
```env
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.1
```

> **Security note:** Never commit `.env` or place real API keys inside the project folder.

---

## 3. Execution Commands

### Single Command Interface
```bash
python run.py --scene datasets/case_a.json --request "Find three routes and recommend the shortest." --out result.json [--session session.json]
```

* Exit code is `0` whenever an output JSON is written (including `infeasible` and `error` results).
* `--session` persists constraints and validated routes across sequential requests. Only explicitly modified fields change; untouched constraints are preserved and existing routes are revalidated.

### Required Public Runs
```bash
# 1. Case A (shortest)
python run.py --scene datasets/case_a.json --request "Find three routes and recommend the shortest." --out results/result_A.json --session session.json

# 2. Same session: Case B obstacles + 4 m altitude cap
python run.py --scene datasets/case_a.json --request "Use case B obstacles and limit altitude to 4 m." --out results/result_B.json --session session.json

# 3. Same session: switch preference to greatest clearance
python run.py --scene datasets/case_a.json --request "Now find the route with the greatest clearance among the feasible routes." --out results/result_B_clearance.json --session session.json

# 4. Case C (proven infeasible)
python run.py --scene datasets/case_c.json --request "Find three routes and recommend the shortest." --out results/result_C.json
```

---

## 4. Architecture Diagram

```mermaid
flowchart TD
    CLI["run.py (CLI & Session I/O)"] --> Agent["nav_agent/agent.py (Agent Loop & Logger)"]
    Agent --> LLM["nav_agent/llm_client.py\n(OpenAI-Compatible | Ollama | Stub)"]
    Agent --> Tools["nav_agent/tools.py\n(5 Deterministic Tools)"]
    Tools --> Planner["nav_agent/planner.py\n(Multi-Strategy 3D A*)"]
    Tools --> Geometry["nav_agent/geometry.py\n(Exact Segment Validation, Metrics,\nDistinctness, Ranking & Proof)"]
    Agent --> Schema["schema/result.schema.json\n(Output Validation)"]
    Agent --> Logs["logs/*.jsonl\n(Tool Calls, Retries, Outcomes)"]
```

---

## 5. Tool-Calling Workflow

```mermaid
sequenceDiagram
    participant User as CLI / User Request
    participant Agent as Agent Loop (agent.py)
    participant LLM as LLM (OpenAI-compat / Ollama)
    participant Tools as Deterministic Tools (tools.py)

    User->>Agent: --scene, --request, [--session]
    Agent->>LLM: System prompt + scene/session state + 5 tool schemas
    LLM->>Tools: update_constraints(...) [if constraints/preference changed]
    Tools-->>LLM: Updated constraints + revalidation summary
    LLM->>Tools: check_feasibility()
    Tools-->>LLM: Feasibility status or proven infeasibility
    loop Until 3 distinct routes, proven infeasible, or max 12 attempts
        LLM->>Tools: plan_routes(strategy)
        Tools-->>LLM: Accepted distinct routes + rejected_routes + metrics
    end
    LLM->>Tools: finalize_result(explanation)
    Tools-->>Agent: Ranked routes + Honesty-checked status
    Agent->>User: Schema-validated result JSON + JSONL log
```

### Exposed Tools (`nav_agent/tools.py`)
1. `get_state` — Read current environment, constraints, valid distinct routes, and remaining attempt budget.
2. `update_constraints` — Update only explicitly changed constraints (`preference`, `max_altitude`, `max_distance`, `clearance`, `obstacle_case`), preserving all others and revalidating prior routes.
3. `check_feasibility` — Check start/goal validity, straight-line distance limit, and conservative voxel-based topological separation.
4. `plan_routes` — Deterministically generate and validate candidate routes (`direct`, `shortest`, `clearance`, `diversify`, `fine_grid`), rejecting invalid or non-distinct routes (`1` attempt, max `12`).
5. `finalize_result` — Rank up to 3 distinct valid routes by preference/tie-breakers and enforce status honesty rules.

---

## 6. Testing Instructions

Run the complete offline test suite (uses a stubbed LLM and mock HTTP transports; no network or API key required):

```bash
python -m unittest discover -s tests -v
```

### Covered Scenarios
* **Geometry & Validation:** exact continuous segment-to-box distance (`1e-6` m tolerance), diagonal segment collision, invalid obstacle clearance, max altitude violation, max distance violation, waypoint count (`< 2` and `> 30`), start/goal coordinate mismatch, `0.02` m sampling distinctness (`>= 1.5` m), and `0.001` m tie-breaking ranking.
* **Infeasibility & Honesty:** Case C proven separation (`WALL_SEPARATES_START_GOAL`).
* **Agent & CLI Flows:** 3 distinct valid routes (`ok`), rejected invalid route + retry, session persistence (preserving untouched constraints, replacing obstacle sets, switching preference without resetting altitude/distance, revalidating prior routes), malformed input (`MALFORMED_INPUT` with exit code `0`), transient & persistent tool failure (max 3 retries -> `TOOL_FAILURE`), LLM failure (`LLM_FAILURE`), `LLM_PROVIDER` switching (`openai_compatible` vs `ollama`), and `schema/result.schema.json` validation.

---

## 7. Assumptions and Limitations

* **Assumptions:**
  * The drone is modeled as a dimensionless 3D point with straight-line segments between waypoints (`2` to `30` waypoints).
  * Case references such as `"Case B"` resolve to `case_b.json` (or `caseb.json`) inside the folder of `--scene`.
  * Bounds and `z <= max_altitude` are inclusive convex limits (`1e-6` m tolerance).
* **Limitations:**
  * `planner.py` discretizes 3D space onto an obstacle-landmark-augmented grid; extremely narrow winding tunnels narrower than the fine-grid spacing (`~0.2–0.3` m) that are not aligned with obstacle boundaries may not be found within 12 attempts, in which case the agent honestly reports `not_found` (`budget_exhausted`).
  * Conservative voxel infeasibility proves separation (`WALL_SEPARATES_START_GOAL`), invalid endpoints (`START_OR_GOAL_INVALID`), and straight-line distance impossibility (`DISTANCE_LIMIT`), while borderline 1–2 vs 3 distinct route counts are reported conservatively as `partial` (`budget_exhausted`) unless proven otherwise.
