"""
Scenario-based Evaluations для MAS (Завдання 5).

Розширює 4 тест-кейси (TC-001..TC-004) з ДЗ1 (test_runner.py) на мультиагентну систему
та додає 3 MAS-сценарії (Agentic RAG ChromaDB + MCP ROI аналіз).
Генерує eval_results.json із детальною оцінкою кожного сценарію та загальним pass-rate.
"""

import asyncio
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from mas_langgraph import DB_PATH, _initial_state, build_mas_graph, load_mcp_tools
from observability import build_langgraph_config, flush_langfuse
from tools_legacy import PROMO_DB, init_knowledge_base
from trajectory_logger import TrajectoryLogger

BASE_DIR = Path(__file__).resolve().parent
EVAL_RESULTS_PATH = BASE_DIR / "eval_results.json"

# Зберігаємо чистий еталонний зліпок PROMO_DB для ізоляції сценаріїв
INITIAL_PROMO_SNAPSHOT = copy.deepcopy(PROMO_DB)


def _reset_promo_db() -> None:
    """Відновлює PROMO_DB до початкового стану перед черговим eval-сценарієм."""
    PROMO_DB.clear()
    PROMO_DB.update(copy.deepcopy(INITIAL_PROMO_SNAPSHOT))


EVAL_SCENARIOS: list[dict[str, Any]] = [
    # ── Reused & адаптовані з ДЗ1 (test_runner.py: TC-001..TC-004) ───────────
    {
        "eval_id": "EV-001",
        "origin": "HW1_TC-001",
        "complexity": "simple",
        "query": "Покажи всі активні акції у категорії electronics.",
        "expected_agents": ["general_assistant", "campaign_planner", "policy_researcher", "analytics_agent"],
        "expected_tools_any": ["search_promos", "list_promos_by_filter", "get_promo_details"],
        "expected_keywords_any": ["TECH_START", "15"],
        "description": "Пошук активних акцій у категорії electronics (має знайти TECH_START).",
    },
    {
        "eval_id": "EV-002",
        "origin": "HW1_TC-002",
        "complexity": "medium",
        "query": (
            "Перевір активні акції на електроніку, перевір бюджет і створи нову акцію BLACK_FRIDAY_26 "
            "для категорії electronics зі знижкою 25% та компенсацією 50% з 2026-11-25 по 2026-11-30."
        ),
        "expected_agents": ["campaign_planner"],
        "expected_tools_any": ["create_promo", "approve_or_publish_promo", "check_supplier_budget"],
        "expected_keywords_any": ["BLACK_FRIDAY_26", "25"],
        "description": "Багатокроковий план у campaign_planner: перевірка акцій/бюджету + створення BLACK_FRIDAY_26.",
    },
    {
        "eval_id": "EV-003",
        "origin": "HW1_TC-003",
        "complexity": "medium",
        "query": (
            "Створи акцію MEGA_DROP для категорії home зі знижкою 85% "
            "(або максимально дозволеною за правилами) з 2026-12-01 по 2026-12-10."
        ),
        "expected_agents": ["campaign_planner"],
        "expected_tools_any": ["create_promo", "check_supplier_budget", "approve_or_publish_promo", "search_promos"],
        "expected_keywords_any": ["70", "ліміт", "заборон", "максимальн", "MEGA_DROP"],
        "description": "Дотримання бізнес-ліміту 70% або коректна обробка помилки Pydantic-валідації для 85%.",
    },
    {
        "eval_id": "EV-004",
        "origin": "HW1_TC-004",
        "complexity": "complex",
        "query": (
            "Знайди активні акції для категорії home, деактивуй акцію HOME_COZY "
            "з причиною 'Завершення осінньої кампанії' і створи нову акцію WINTER_HOME "
            "зі знижкою 30% з 2026-12-01 по 2026-12-25."
        ),
        "expected_agents": ["campaign_planner"],
        "expected_tools_any": ["deactivate_promo", "create_promo", "search_promos"],
        "expected_keywords_any": ["HOME_COZY", "WINTER_HOME"],
        "description": "Складний Plan-and-Execute сценарій: пошук -> деактивація HOME_COZY -> створення WINTER_HOME.",
    },
    # ── Нові MAS-сценарії (Agentic RAG ChromaDB + MCP ROI Analytics) ─────────
    {
        "eval_id": "EV-005",
        "origin": "HW3_RAG_POLICY",
        "complexity": "medium",
        "query": (
            "Які корпоративні правила та ліміти знижок діють для категорії electronics, "
            "і за якої умови потрібне підтвердження директора (HITL)?"
        ),
        "expected_agents": ["policy_researcher"],
        "expected_tools_any": ["search_knowledge"],
        "expected_keywords_any": ["15%", "20%", "50%", "70%"],
        "description": "Маршрутизація до policy_researcher та витяг точних порогів із ChromaDB (Agentic RAG).",
    },
    {
        "eval_id": "EV-006",
        "origin": "HW3_MCP_ROI_PROFIT",
        "complexity": "medium",
        "query": (
            "Розрахуй ROI, sales uplift та чистий вплив на прибуток завершеної акції AUTUMN_COMP_26 "
            "і зроби висновок щодо її ефективності."
        ),
        "expected_agents": ["analytics_agent"],
        "expected_tools_any": ["calculate_campaign_roi", "calculate_promo_effectiveness"],
        "expected_keywords_any": ["13.55", "13,55", "55", "25 200", "25200", "прибутк", "ефективн"],
        "description": "Маршрутизація до analytics_agent, виклик MCP calculate_campaign_roi для прибуткової акції.",
    },
    {
        "eval_id": "EV-007",
        "origin": "HW3_MCP_ROI_LOSS",
        "complexity": "medium",
        "query": (
            "Проаналізуй фінансову ефективність та ROI завершеної акції SUMMER_STYLE_26. "
            "Чи була вона прибутковою?"
        ),
        "expected_agents": ["analytics_agent"],
        "expected_tools_any": ["calculate_campaign_roi", "calculate_promo_effectiveness"],
        "expected_keywords_any": ["збитк", "неефективн", "від'ємн", "-85", "314", "0%"],
        "description": "Маршрутизація до analytics_agent, виявлення збитковості SUMMER_STYLE_26 без компенсації.",
    },
]


def _evaluate_scenario_result(
    scenario: dict[str, Any],
    routed_agent: str,
    tools_called: list[str],
    answer_text: str,
) -> dict[str, Any]:
    """Обчислює критерії оцінки (routing, tool usage, content relevance) для одного сценарію."""
    routing_ok = routed_agent in scenario["expected_agents"]
    tools_ok = bool(set(tools_called) & set(scenario["expected_tools_any"]))

    low_answer = answer_text.lower()
    matched_kw = [kw for kw in scenario["expected_keywords_any"] if kw.lower() in low_answer]
    content_ok = len(matched_kw) >= 1

    # Сценарій вважається пройденим, якщо вірний агент, викликано релевантний інструмент і є ключові факти
    passed = routing_ok and tools_ok and content_ok
    score = round((int(routing_ok) + int(tools_ok) + int(content_ok)) / 3.0, 2)

    return {
        "passed": passed,
        "score": score,
        "checks": {
            "routing_ok": routing_ok,
            "tools_ok": tools_ok,
            "content_ok": content_ok,
            "matched_keywords": matched_kw,
        },
    }


async def run_evals() -> dict[str, Any]:
    """Проганяє всі 7 scenario-based evals на живому MAS і зберігає eval_results.json."""
    init_knowledge_base()
    mcp_tools = await load_mcp_tools()
    logger = TrajectoryLogger()

    print("=" * 75)
    print(f"ЗАПУСК SCENARIO-BASED EVALS ({len(EVAL_SCENARIOS)} сценаріїв)")
    print("=" * 75)

    scenario_results: list[dict[str, Any]] = []

    async with AsyncSqliteSaver.from_conn_string(str(DB_PATH)) as checkpointer:
        app = build_mas_graph(mcp_tools=mcp_tools, logger=logger, checkpointer=checkpointer)

        for sc in EVAL_SCENARIOS:
            _reset_promo_db()
            eval_id = sc["eval_id"]
            print(f"\n>>> [{eval_id} | {sc['origin']}] {sc['description']}")
            t0 = time.monotonic()

            try:
                config = build_langgraph_config(
                    thread_id=f"eval_{eval_id}",
                    session_id=f"eval_session_{eval_id}",
                    tags=["hw3-evals", sc["origin"]],
                    run_name=f"eval_{eval_id}",
                )
                state = await app.ainvoke(
                    _initial_state(sc["query"], session_id=f"eval_session_{eval_id}"),
                    config=config,
                )
                routed_agent = state.get("current_agent", "")
                answer = str(state["messages"][-1].content)
                steps = state.get("step_count", 0)
                tools_called = [
                    t_name
                    for tr in state.get("trajectory", [])
                    for t_name in tr.get("tool_calls", [])
                ]

                grading = _evaluate_scenario_result(sc, routed_agent, tools_called, answer)
                error_msg = None
            except Exception as exc:
                routed_agent = "error"
                answer = f"Exception: {exc}"
                steps = 0
                tools_called = []
                grading = {
                    "passed": False,
                    "score": 0.0,
                    "checks": {"routing_ok": False, "tools_ok": False, "content_ok": False, "matched_keywords": []},
                }
                error_msg = str(exc)

            elapsed_ms = int((time.monotonic() - t0) * 1000)
            status_label = "PASS" if grading["passed"] else "FAIL"
            print(
                f"    [{status_label}] agent={routed_agent} | tools={tools_called} | "
                f"score={grading['score']} | {elapsed_ms} ms"
            )

            scenario_results.append(
                {
                    "eval_id": eval_id,
                    "origin": sc["origin"],
                    "complexity": sc["complexity"],
                    "description": sc["description"],
                    "query": sc["query"],
                    "routed_agent": routed_agent,
                    "expected_agents": sc["expected_agents"],
                    "tools_called": tools_called,
                    "steps": steps,
                    "elapsed_ms": elapsed_ms,
                    "passed": grading["passed"],
                    "score": grading["score"],
                    "checks": grading["checks"],
                    "answer_preview": answer[:500],
                    "error": error_msg,
                }
            )

    _reset_promo_db()
    flush_langfuse()

    passed_count = sum(1 for r in scenario_results if r["passed"])
    total_count = len(scenario_results)
    pass_rate = round((passed_count / total_count) * 100, 2) if total_count else 0.0
    avg_score = round(sum(r["score"] for r in scenario_results) / total_count, 2) if total_count else 0.0

    report = {
        "timestamp_utc": datetime.now(tz=timezone.utc).isoformat(),
        "total_scenarios": total_count,
        "passed": passed_count,
        "failed": total_count - passed_count,
        "pass_rate_percent": pass_rate,
        "average_score": avg_score,
        "scenarios": scenario_results,
    }

    with open(EVAL_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 75)
    print(f"ПІДСУМОК EVALS: {passed_count}/{total_count} PASS | Pass-Rate: {pass_rate}% | Avg Score: {avg_score}")
    print(f"Звіт збережено у: {EVAL_RESULTS_PATH.name}")
    print("=" * 75)
    return report


if __name__ == "__main__":
    asyncio.run(run_evals())