"""
Human-in-the-Loop (HITL) для ризикового MCP-інструменту approve_or_publish_promo (Завдання 4).

Перевикористовує з ДЗ2 (hitl.py):
  - _parse_human_decision() — підтримка рішень 'approve' | 'edit' (з edited_args) | 'reject' (з reason)
  - RISKY_TOOLS — перелік небезпечних інструментів, розширений MCP-інструментом approve_or_publish_promo
  - interrupt() + Command(resume=...) + AsyncSqliteSaver (agent_state.db)
"""

import asyncio
import json
import operator
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from guardrails import output_guardrail, tool_guardrail
from mas_langgraph import DB_PATH, _invoke_tool_safely, load_mcp_tools
from trajectory_logger import TrajectoryLogger

# Набір ризикових інструментів (Reused з ДЗ2 + MCP-інструмент із Завдання 3)
RISKY_TOOLS = {
    "approve_or_publish_promo",
    "create_promo",
    "update_promo",
    "deactivate_promo",
}


class HITLState(TypedDict):
    """Стан HITL-графа для безпечного погодження ризикового MCP-інструменту."""

    messages: Annotated[list[BaseMessage], operator.add]
    agent_name: str
    tool_name: str
    proposed_args: dict[str, Any]
    budget_assessment: dict[str, Any]
    human_decision: str
    execution_result: str
    completed: bool


def _parse_human_decision(approval: object) -> tuple[str, dict[str, Any], str]:
    """
    Нормалізує відповідь оператора для форматів decision ('approve'|'edit'|'reject') і approved (bool).
    (Перевикористано без змін із ДЗ2 hitl.py)
    """
    if not isinstance(approval, dict):
        return "reject", {}, "Некоректний формат рішення оператора."

    if "decision" in approval:
        decision = str(approval["decision"]).lower().strip()
        return decision, approval.get("edited_args", {}) or {}, str(approval.get("reason", ""))

    if approval.get("approved") is True:
        return "approve", {}, ""

    return "reject", {}, str(approval.get("reason", "Відхилено оператором без зазначення причини."))


def build_hitl_mcp_graph(
    mcp_tools: list[BaseTool],
    logger: TrajectoryLogger,
    checkpointer: Any,
):
    """
    Компілює HITL-граф для ризикового MCP-інструменту approve_or_publish_promo:
        START -> assess_risk_budget -> hitl_approval_gate (interrupt) -> finalize_node -> END

    Винесення interrupt() у вузол без попереднього LLM-виклику гарантує детерміноване
    відновлення через Command(resume=...) без повторних викликів моделі.
    """
    if checkpointer is None:
        raise ValueError("Для HITL (interrupt/Command) обов'язково потрібно передати checkpointer!")

    mcp_by_name = {t.name: t for t in mcp_tools}
    budget_tool = mcp_by_name["check_supplier_budget"]
    publish_tool = mcp_by_name["approve_or_publish_promo"]

    async def assess_risk_budget_node(state: HITLState) -> dict[str, Any]:
        """Крок 1: Попередня оцінка фінансового ризику через безпечний MCP-tool check_supplier_budget."""
        args = state["proposed_args"]
        budget_args = {
            "category": args["category"],
            "planned_discount_percent": args["discount_percent"],
            "supplier_compensation_percent": args["supplier_compensation_percent"],
        }
        raw_budget = await _invoke_tool_safely(state["agent_name"], budget_tool, budget_args)
        try:
            parsed_budget = json.loads(raw_budget)
        except json.JSONDecodeError:
            parsed_budget = {"raw": raw_budget}

        logger.log_step(
            step_num=len(logger.steps) + 1,
            agent_name=state["agent_name"],
            node="hitl_assess_budget",
            input_data=str(budget_args),
            output_data=raw_budget,
            tool_calls=["check_supplier_budget"],
        )

        return {
            "budget_assessment": parsed_budget,
            "messages": [AIMessage(content=f"[Budget Check] {raw_budget}")],
        }

    async def hitl_approval_gate_node(state: HITLState) -> dict[str, Any]:
        """
        Крок 2: Шлюз HITL. Перевіряє tool_guardrail, зупиняє виконання через interrupt()
        і після Command(resume=...) виконує approve / edit / reject.
        """
        agent_name = state["agent_name"]
        tool_name = state["tool_name"]
        proposed_args = dict(state["proposed_args"])
        budget_info = state.get("budget_assessment", {})

        # Перевірка прав агента через tool_guardrail перед показом запиту оператору
        guard = tool_guardrail(agent_name=agent_name, tool_name=tool_name, tool_args=proposed_args)
        if not guard.allowed:
            return {
                "human_decision": "blocked",
                "execution_result": f"[BLOCKED BY TOOL GUARDRAIL] {guard.reason}",
                "completed": True,
                "messages": [AIMessage(content=f"[BLOCKED BY TOOL GUARDRAIL] {guard.reason}")],
            }

        if tool_name in RISKY_TOOLS:
            # Зупиняємо граф і передаємо контекст оператору (checkpoint зберігається в SQLite)
            approval = interrupt(
                {
                    "action": tool_name,
                    "agent": agent_name,
                    "args": proposed_args,
                    "budget_assessment": budget_info,
                    "message": (
                        f"Потрібне підтвердження ризикового MCP-інструменту '{tool_name}'!\n"
                        f"Пропоновані параметри: {proposed_args}\n"
                        f"Чисте навантаження компанії: {budget_info.get('net_company_discount_percent')}% "
                        f"(ліміт: {budget_info.get('auto_approval_limit_percent')}%)\n"
                        f"Доступні рішення: approve / edit (з edited_args) / reject (з reason)."
                    ),
                }
            )
            decision, edited_args, reason = _parse_human_decision(approval)
        else:
            decision, edited_args, reason = "approve", {}, ""

        if decision == "approve":
            tool_res = await _invoke_tool_safely(agent_name, publish_tool, proposed_args)
            exec_msg = f"[APPROVED] {tool_name}({proposed_args}) -> {tool_res}"
            called = [tool_name]

        elif decision == "edit":
            merged_args = {**proposed_args, **edited_args}
            # Повторна перевірка бюджету для відредагованих оператором параметрів
            recheck_raw = await _invoke_tool_safely(
                agent_name,
                budget_tool,
                {
                    "category": merged_args["category"],
                    "planned_discount_percent": merged_args["discount_percent"],
                    "supplier_compensation_percent": merged_args["supplier_compensation_percent"],
                },
            )
            tool_res = await _invoke_tool_safely(agent_name, publish_tool, merged_args)
            exec_msg = (
                f"[EDITED & EXECUTED] Нові параметри: {merged_args} | "
                f"Перевірка бюджету: {recheck_raw} | Результат публікації: {tool_res}"
            )
            proposed_args = merged_args
            called = ["check_supplier_budget", tool_name]

        else:
            exec_msg = (
                f"[REJECTED BY OPERATOR] Ризиковий MCP-інструмент '{tool_name}' НЕ виконано. "
                f"Причина: {reason or 'не вказано'}."
            )
            called = []

        logger.log_step(
            step_num=len(logger.steps) + 1,
            agent_name=agent_name,
            node="hitl_approval_gate",
            input_data=f"decision={decision}, edited_args={edited_args}, reason={reason}",
            output_data=exec_msg,
            tool_calls=called,
        )

        return {
            "proposed_args": proposed_args,
            "human_decision": decision,
            "execution_result": exec_msg,
            "messages": [AIMessage(content=exec_msg)],
        }

    async def finalize_node(state: HITLState) -> dict[str, Any]:
        """Крок 3: Формує фінальний безпечний підсумок через output_guardrail."""
        raw_summary = (
            f"Підсумок HITL-операції ({state['tool_name']}): "
            f"рішення оператора = '{state['human_decision']}'.\n"
            f"Деталі: {state['execution_result']}"
        )
        safe = output_guardrail(raw_summary)
        return {
            "completed": True,
            "messages": [AIMessage(content=safe.sanitized_text)],
        }

    graph = StateGraph(HITLState)
    graph.add_node("assess_risk_budget", assess_risk_budget_node)
    graph.add_node("hitl_approval_gate", hitl_approval_gate_node)
    graph.add_node("finalize", finalize_node)

    graph.add_edge(START, "assess_risk_budget")
    graph.add_edge("assess_risk_budget", "hitl_approval_gate")
    graph.add_edge("hitl_approval_gate", "finalize")
    graph.add_edge("finalize", END)

    return graph.compile(checkpointer=checkpointer)


async def _run_single_hitl_scenario(
    app: Any,
    thread_id: str,
    title: str,
    proposed_args: dict[str, Any],
    human_payload: dict[str, Any],
) -> None:
    """Виконує один повний цикл HITL: запуск -> interrupt -> перевірка state -> Command(resume=...)."""
    print("\n" + "-" * 75)
    print(f"СЦЕНАРІЙ: {title}")
    print("-" * 75)

    config = {"configurable": {"thread_id": thread_id}}
    init_state: HITLState = {
        "messages": [HumanMessage(content=f"Опублікувати акцію {proposed_args['promo_code']}")],
        "agent_name": "campaign_planner",
        "tool_name": "approve_or_publish_promo",
        "proposed_args": proposed_args,
        "budget_assessment": {},
        "human_decision": "",
        "execution_result": "",
        "completed": False,
    }

    # 1. Запуск до точки interrupt()
    first_pass = await app.ainvoke(init_state, config=config)
    interrupts = first_pass.get("__interrupt__", [])
    snapshot = await app.aget_state(config)

    print(f"[1/3] Граф зупинено на interrupt(). Наступний вузол у SQLite: {snapshot.next}")
    if interrupts:
        payload_val = interrupts[0].value if hasattr(interrupts[0], "value") else interrupts[0]
        print(f"      Запит до оператора:\n{payload_val.get('message', payload_val)}")

    # 2. Передача рішення людини через Command(resume=...)
    print(f"[2/3] Рішення оператора: {human_payload}")
    resumed = await app.ainvoke(Command(resume=human_payload), config=config)

    # 3. Фінальний результат
    print(f"[3/3] Завершено: {resumed['completed']} | Рішення: {resumed['human_decision']}")
    print(f"      Результат:\n{resumed['messages'][-1].content}")


async def run_hitl_demo() -> None:
    """
    Демонструє 3 обов'язкові сценарії HITL (approve / reject / edit)
    для ризикового MCP-інструменту approve_or_publish_promo.
    """
    mcp_tools = await load_mcp_tools()
    logger = TrajectoryLogger()

    print("=" * 75)
    print("ДЕМО ЗАВДАННЯ 4: HITL (interrupt + Command) ДЛЯ MCP approve_or_publish_promo")
    print("=" * 75)

    async with AsyncSqliteSaver.from_conn_string(str(DB_PATH)) as checkpointer:
        app = build_hitl_mcp_graph(mcp_tools=mcp_tools, logger=logger, checkpointer=checkpointer)

        # Сценарій 1: APPROVE (акція в межах ліміту -> оператор підтверджує)
        await _run_single_hitl_scenario(
            app=app,
            thread_id="hitl_scenario_approve",
            title="1/3 APPROVE — підтвердження публікації акції HITL_HOME_OK",
            proposed_args={
                "promo_code": "HITL_HOME_OK",
                "category": "home",
                "discount_percent": 20,
                "supplier_compensation_percent": 40,
                "start_date": "2026-12-22",
                "end_date": "2026-12-31",
            },
            human_payload={"decision": "approve"},
        )

        # Сценарій 2: REJECT (завелике чисте навантаження 45% > 15% для electronics -> оператор відхиляє)
        await _run_single_hitl_scenario(
            app=app,
            thread_id="hitl_scenario_reject",
            title="2/3 REJECT — відхилення збиткової акції HITL_RISKY_45",
            proposed_args={
                "promo_code": "HITL_RISKY_45",
                "category": "electronics",
                "discount_percent": 45,
                "supplier_compensation_percent": 0,
                "start_date": "2026-12-22",
                "end_date": "2026-12-31",
            },
            human_payload={
                "decision": "reject",
                "reason": "Чисте навантаження 45% критично перевищує ліміт 15% для electronics; потрібна компенсація постачальника.",
            },
        )

        # Сценарій 3: EDIT (оператор знижує знижку та додає компенсацію постачальника, після чого акція публікується)
        await _run_single_hitl_scenario(
            app=app,
            thread_id="hitl_scenario_edit",
            title="3/3 EDIT — редагування умов HITL_EDIT_TECH оператором перед публікацією",
            proposed_args={
                "promo_code": "HITL_EDIT_TECH",
                "category": "electronics",
                "discount_percent": 40,
                "supplier_compensation_percent": 0,
                "start_date": "2026-12-22",
                "end_date": "2026-12-31",
            },
            human_payload={
                "decision": "edit",
                "edited_args": {
                    "discount_percent": 20,
                    "supplier_compensation_percent": 50,
                },
                "reason": "Знижено знижку до 20% і погоджено 50% компенсації постачальника (net = 10% <= 15%).",
            },
        )

    print("\n[OK] Усі 3 сценарії HITL (approve / reject / edit) успішно виконано.")


if __name__ == "__main__":
    asyncio.run(run_hitl_demo())