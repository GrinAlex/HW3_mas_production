"""
Бонусний рівень (Завдання 2): Мультиагентна система (MAS) у CrewAI
для того самого домену управління ціновими та компенсаційними акціями, що й у mas_langgraph.py.

Особливості реалізації для локальної Ollama (qwen2.5:7b):
  - Явна ініціалізація crewai.LLM з префіксом 'ollama/' та OPENAI_API_KEY='NA'.
  - Вимкнене делегування (allow_delegation=False) і ліміт ітерацій (max_iter=4)
    для запобігання нескінченним циклам на 7B-моделі.
  - Перевикористання корпоративної бази знань ChromaDB (tools_legacy.py)
    та підключення кастомного MCP-сервера (mcp_server.py) через MCPServerAdapter.
  - Прогін тих самих 3 демо-запитів, що у mas_langgraph.py, із заміром реального часу.
"""

from datetime import date
import os
from pathlib import Path
import sys
import time
from typing import Any

from dotenv import load_dotenv

load_dotenv()

# Обов'язково для повністю локального запуску CrewAI без ключа OpenAI та зайвої телеметрії
os.environ.setdefault("OPENAI_API_KEY", "NA")
os.environ.setdefault("CREWAI_TELEMETRY_OPT_OUT", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

from crewai import Agent, Crew, LLM, Process, Task
from crewai.tools import tool as crewai_tool

from tools_legacy import (
    calculate_promo_effectiveness,
    create_promo,
    init_knowledge_base,
    search_knowledge,
    search_promos,
)

BASE_DIR = Path(__file__).resolve().parent
MCP_SERVER_PATH = BASE_DIR / "mcp_server.py"
LANGGRAPH_FILE = BASE_DIR / "mas_langgraph.py"


# ── Ініціалізація локальної LLM Ollama для CrewAI ────────────────────────────

def get_crewai_ollama_llm() -> LLM:
    """Повертає конфіг CrewAI LLM для локальної моделі Ollama (qwen2.5:7b)."""
    model_name = os.getenv("OLLAMA_MODEL", "qwen2.5:7b").strip()
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip()
    if not model_name.startswith("ollama/"):
        model_name = f"ollama/{model_name}"
    return LLM(
        model=model_name,
        base_url=base_url,
        temperature=0.0,
    )


# ── CrewAI @tool обгортки над reused-інструментами з tools_legacy.py ─────────

@crewai_tool("search_knowledge_rag")
def crew_search_knowledge(query: str) -> str:
    """Шукає корпоративні правила, ліміти знижок, вимоги до компенсацій і умови HITL у ChromaDB."""
    return search_knowledge.invoke({"query": query, "top_k": 3})


@crewai_tool("search_promos_db")
def crew_search_promos(category: str = "all", only_active: bool = True) -> str:
    """Шукає активні або завершені цінові акції у базі даних за категорією ('electronics', 'clothing', 'home', 'all')."""
    return search_promos.invoke({"category": category, "only_active": only_active})


@crewai_tool("calculate_promo_roi_legacy")
def crew_calc_roi(promo_code: str) -> str:
    """Розраховує sales uplift, чисті витрати компанії, чистий прибуток і ROI завершеної акції."""
    return calculate_promo_effectiveness.invoke({"promo_code": promo_code})


@crewai_tool("create_promo_legacy")
def crew_create_promo(
    promo_code: str,
    category: str,
    discount_percent: int,
    start_date: str,
    end_date: str,
    supplier_compensation_percent: int = 0,
) -> str:
    """Створює нову цінову або компенсаційну акцію з Pydantic-валідацією (знижка 1–70%)."""
    return create_promo.invoke(
        {
            "promo_code": promo_code,
            "category": category,
            "discount_percent": int(discount_percent),
            "supplier_compensation_percent": int(supplier_compensation_percent),
            "start_date": date.fromisoformat(start_date),
            "end_date": date.fromisoformat(end_date),
        }
    )


# ── Побудова 3 профільних агентів CrewAI (аналоги вузлів LangGraph) ──────────

def build_agents(llm: LLM, mcp_tools: list[Any]) -> dict[str, Agent]:
    """
    Створює 3 спеціалізовані агенти CrewAI з вимкненим делегуванням (allow_delegation=False),
    які дзеркально відтворюють архітектуру mas_langgraph.py.
    """
    mcp_by_name = {getattr(t, "name", ""): t for t in mcp_tools}

    # 1. Policy Researcher (аналог policy_researcher у LangGraph)
    researcher_tools: list[Any] = [crew_search_knowledge, crew_search_promos]
    if "get_promo_details" in mcp_by_name:
        researcher_tools.append(mcp_by_name["get_promo_details"])

    policy_researcher = Agent(
        role="Корпоративний дослідник політик та регламентів",
        goal="Точно знаходити корпоративні ліміти знижок, правила компенсацій та умови HITL у базі знань ChromaDB.",
        backstory=(
            "Ти — досвідчений комплаєнс-аналітик ритейл-компанії. Завжди перевіряєш факти "
            "через інструмент search_knowledge_rag і даєш чіткі відповіді українською мовою без вигадок."
        ),
        tools=researcher_tools,
        llm=llm,
        allow_delegation=False,
        max_iter=4,
        verbose=True,
    )

    # 2. Analytics Agent (аналог analytics_agent у LangGraph)
    analytics_tools: list[Any] = [
        mcp_by_name["calculate_campaign_roi"] if "calculate_campaign_roi" in mcp_by_name else crew_calc_roi,
        crew_search_promos,
    ]
    if "get_promo_details" in mcp_by_name:
        analytics_tools.append(mcp_by_name["get_promo_details"])

    analytics_agent = Agent(
        role="Фінансовий аналітик промо-кампаній",
        goal="Розраховувати ROI, sales uplift, чисті витрати та давати бізнес-висновок щодо ефективності акцій.",
        backstory=(
            "Ти — фінансовий аналітик, який оцінює рентабельність цінових і компенсаційних акцій. "
            "Обов'язково викликаєш інструмент розрахунку ROI та оперуєш точними цифрами у гривнях і відсотках."
        ),
        tools=analytics_tools,
        llm=llm,
        allow_delegation=False,
        max_iter=4,
        verbose=True,
    )

    # 3. Campaign Planner (аналог campaign_planner у LangGraph)
    planner_tools: list[Any] = [crew_search_promos]
    if "check_supplier_budget" in mcp_by_name:
        planner_tools.append(mcp_by_name["check_supplier_budget"])
    if "approve_or_publish_promo" in mcp_by_name:
        planner_tools.append(mcp_by_name["approve_or_publish_promo"])
    else:
        planner_tools.append(crew_create_promo)

    campaign_planner = Agent(
        role="Менеджер планування та запуску акцій",
        goal="Перевіряти фінансове навантаження на бюджет і безпечно запускати нові цінові акції.",
        backstory=(
            "Ти — відповідальний промо-менеджер. Перед публікацією нової акції завжди перевіряєш "
            "чисте навантаження на маржу через бюджетний калькулятор і запускаєш акцію лише в межах лімітів."
        ),
        tools=planner_tools,
        llm=llm,
        allow_delegation=False,
        max_iter=5,
        verbose=True,
    )

    return {
        "policy_researcher": policy_researcher,
        "analytics_agent": analytics_agent,
        "campaign_planner": campaign_planner,
    }


def _run_crew_demos(llm: LLM, mcp_tools: list[Any], mcp_mode: str) -> None:
    """Проганяє ті самі 3 запити, що й у mas_langgraph.py, та виводить метрики для порівняння."""
    agents = build_agents(llm=llm, mcp_tools=mcp_tools)

    scenarios = [
        (
            "crew_policy_1",
            "policy_researcher",
            "Які корпоративні ліміти знижок діють для категорії electronics і коли потрібне підтвердження директора (HITL)?",
            "Чітка відповідь українською з точними відсотковими лімітами (20%, 50%, 15%, 70%) та умовою HITL.",
        ),
        (
            "crew_analytics_2",
            "analytics_agent",
            "Розрахуй ROI та фінансову ефективність завершеної акції AUTUMN_COMP_26 і поясни, чи вона успішна.",
            "Фінансовий звіт українською з точними цифрами uplift, чистих витрат, прибутку, ROI та вердиктом.",
        ),
        (
            "crew_planner_3",
            "campaign_planner",
            (
                "Перевір через бюджетний калькулятор та сплануй запуск нової акції WINTER_TECH_26 у категорії electronics "
                "зі знижкою 20%, компенсацією постачальника 50% на період з 2026-12-22 по 2026-12-31. "
                "Якщо все в ліміті — опублікуй її."
            ),
            "Підсумок перевірки бюджету (чисте навантаження <= 15%) та підтвердження публікації акції WINTER_TECH_26.",
        ),
    ]

    print("\n" + "=" * 75)
    print(f"ДЕМО CREWAI (РЕЖИМ ІНСТРУМЕНТІВ: {mcp_mode}) — 3 АНАЛОГІЧНІ ЗАПИТИ")
    print("=" * 75)

    timings: list[tuple[str, str, float]] = []

    for sc_id, agent_key, query, expected_output in scenarios:
        print(f"\n>>> [{sc_id} | {agent_key}] Запит: {query}")
        task = Task(
            description=query,
            expected_output=expected_output,
            agent=agents[agent_key],
        )
        crew = Crew(
            agents=[agents[agent_key]],
            tasks=[task],
            process=Process.sequential,
            verbose=False,
        )

        t0 = time.monotonic()
        result = crew.kickoff()
        elapsed_sec = round(time.monotonic() - t0, 2)
        timings.append((sc_id, agent_key, elapsed_sec))

        print(f"    Час виконання: {elapsed_sec} сек")
        print(f"    Відповідь CrewAI:\n{result}\n")

    # Також демонструємо багатоагентний sequential pipeline (Researcher -> Planner) в одній Crew
    print("=" * 75)
    print("ДЕМО CREWAI SEQUENTIAL PIPELINE (Policy Researcher -> Campaign Planner)")
    print("=" * 75)
    t_pipe_start = time.monotonic()
    t1 = Task(
        description="Знайди в базі знань корпоративні ліміти знижок для категорії home та умову HITL.",
        expected_output="Короткий витяг лімітів для категорії home.",
        agent=agents["policy_researcher"],
    )
    t2 = Task(
        description=(
            "Спираючись на знайдені правила, перевір бюджет для акції CREW_HOME_26 "
            "(категорія home, знижка 25%, компенсація постачальника 40%, 2026-12-25 — 2027-01-10) "
            "і надай рекомендацію щодо запуску українською."
        ),
        expected_output="Перевірка відповідності лімітам і рекомендація щодо запуску CREW_HOME_26.",
        agent=agents["campaign_planner"],
        context=[t1],
    )
    multi_crew = Crew(
        agents=[agents["policy_researcher"], agents["campaign_planner"]],
        tasks=[t1, t2],
        process=Process.sequential,
        verbose=False,
    )
    pipe_res = multi_crew.kickoff()
    pipe_sec = round(time.monotonic() - t_pipe_start, 2)
    print(f"    Час pipeline (2 агенти): {pipe_sec} сек")
    print(f"    Результат pipeline:\n{pipe_res}\n")

    # Підсумкова статистика для порівняльної таблиці у README.md
    lg_loc = len(LANGGRAPH_FILE.read_text(encoding="utf-8").splitlines()) if LANGGRAPH_FILE.exists() else 0
    cr_loc = len(Path(__file__).read_text(encoding="utf-8").splitlines())

    print("=" * 75)
    print("МЕТРИКИ ДЛЯ ПОРІВНЯЛЬНОЇ ТАБЛИЦІ (README.md)")
    print("=" * 75)
    print(f"  LOC mas_langgraph.py : {lg_loc} рядків")
    print(f"  LOC mas_crewai.py    : {cr_loc} рядків")
    print(f"  MCP-інтеграція       : {mcp_mode} ({len(mcp_tools)} MCP-tools)")
    for sc_id, agent_key, sec in timings:
        print(f"  {sc_id:<18} ({agent_key:<17}) : {sec} сек")
    print(f"  {'sequential_2_agents':<38} : {pipe_sec} сек")


def run_crewai_demo() -> None:
    """Точка входу: ініціалізує ChromaDB, підключає MCPServerAdapter (або fallback) і запускає демо."""
    init_knowledge_base()
    llm = get_crewai_ollama_llm()

    try:
        from crewai_tools import MCPServerAdapter
        from mcp import StdioServerParameters

        server_params = StdioServerParameters(
            command=sys.executable,
            args=[str(MCP_SERVER_PATH)],
        )
        print(f"[MCP] Підключення mcp_server.py до CrewAI через MCPServerAdapter (stdio)...")
        with MCPServerAdapter(server_params) as mcp_tools:
            print(f"[MCP] Завантажено {len(mcp_tools)} MCP-інструментів: {[t.name for t in mcp_tools]}")
            _run_crew_demos(llm=llm, mcp_tools=list(mcp_tools), mcp_mode="MCPServerAdapter (stdio)")
    except Exception as exc:
        print(f"[WARN] Не вдалося підключити MCPServerAdapter ({exc}). Перехід на @tool-обгортки tools_legacy.py.")
        _run_crew_demos(llm=llm, mcp_tools=[], mcp_mode="Fallback (@tool tools_legacy.py)")


if __name__ == "__main__":
    run_crewai_demo()