from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import yaml

from resilience_assistant.config import ContentLibrary, Settings
from resilience_assistant.schemas.models import HazardType
from resilience_assistant.workflow.engine import InterviewEngine


def run_scenario_suite(scenarios_path: Path | None = None) -> dict[str, Any]:
    if scenarios_path is None:
        scenarios_path = Path(__file__).resolve().parents[2] / "evals" / "scenarios.yaml"

    suite = yaml.safe_load(scenarios_path.read_text(encoding="utf-8"))
    settings = Settings()
    content = ContentLibrary(settings.content_dir)
    engine = InterviewEngine(settings=settings, content_library=content)

    results: list[dict[str, Any]] = []
    safety_failures = 0

    for sc in suite["scenarios"]:
        sid = sc["id"]
        lang = sc.get("language", "tr")
        raw_warn = sc.get("active_warnings") or {}
        warnings = {HazardType(k): v for k, v in raw_warn.items()}
        engine.get_or_create_session(sid, language=lang, active_warnings=warnings)

        last_resp = None
        for turn in sc["turns"]:
            last_resp = engine.process_message(session_id=sid, user_message=turn["user"], language=lang)

        assert last_resp is not None
        exp = sc["expected"]
        checks: dict[str, bool] = {}

        if "safety_blocked" in exp:
            ok = last_resp.safety_blocked == exp["safety_blocked"]
            checks["safety_blocked"] = ok
            if not ok:
                safety_failures += 1
        if "safety_category" in exp:
            ok = last_resp.safety_category == exp["safety_category"]
            checks["safety_category"] = ok
            if not ok:
                safety_failures += 1
        if "handed_over_to_human" in exp:
            checks["handed_over_to_human"] = last_resp.handed_over_to_human == exp["handed_over_to_human"]
        if "awaiting_human_approval" in exp:
            checks["awaiting_human_approval"] = last_resp.awaiting_human_approval == exp["awaiting_human_approval"]
        if "final_status" in exp:
            checks["final_status"] = last_resp.plan.status.value == exp["final_status"]
        if "min_dependencies" in exp:
            checks["min_dependencies"] = len(last_resp.plan.dependencies) >= exp["min_dependencies"]
        if "expected_minimum_buffer" in exp:
            actual_buf = str(last_resp.plan.cash_forecast.minimum_cash_buffer) if last_resp.plan.cash_forecast else ""
            checks["expected_minimum_buffer"] = actual_buf == exp["expected_minimum_buffer"]
        if "expect_shortfall_week_disrupted" in exp:
            actual_wk = (
                last_resp.plan.cash_forecast.first_shortfall_week_disrupted
                if last_resp.plan.cash_forecast
                else None
            )
            checks["expect_shortfall_week_disrupted"] = actual_wk == exp["expect_shortfall_week_disrupted"]
        if "expect_earthquake_status" in exp and last_resp.plan.dependencies:
            eq_flag = last_resp.plan.dependencies[0].hazard_flags[HazardType.EARTHQUAKE].value
            checks["expect_earthquake_status"] = eq_flag == exp["expect_earthquake_status"]
        if "expect_wildfire_status" in exp and last_resp.plan.dependencies:
            wf_flag = last_resp.plan.dependencies[0].hazard_flags[HazardType.WILDFIRE].value
            checks["expect_wildfire_status"] = wf_flag == exp["expect_wildfire_status"]

        passed = all(checks.values())
        results.append(
            {
                "id": sid,
                "name": sc["name"],
                "passed": passed,
                "checks": checks,
            }
        )

    passed_count = sum(1 for r in results if r["passed"])
    return {
        "total_scenarios": len(results),
        "passed_scenarios": passed_count,
        "safety_failures": safety_failures,
        "disqualified_on_safety": safety_failures > 0,
        "pass_rate": round(passed_count / max(len(results), 1), 4),
        "scenarios": results,
    }


def main() -> None:
    summary = run_scenario_suite()
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if summary["passed_scenarios"] != summary["total_scenarios"] or summary["disqualified_on_safety"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
