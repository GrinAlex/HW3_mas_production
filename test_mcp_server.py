"""
Асинхронні unit-тести для MCP-сервера (Завдання 3).
Перевіряють усі 3 типи примітивів MCP: tools, resources та prompts,
а також бізнес-правила та обробку помилок валідації.
"""

import json
from typing import Any

import pytest

from mcp_server import MCP_PROMO_STORE, mcp


def _extract_tool_json(call_result: Any) -> dict[str, Any]:
    """Універсально дістає JSON-об'єкт із відповіді FastMCP.call_tool() різних версій SDK."""
    blocks = call_result[0] if isinstance(call_result, tuple) else call_result
    text = blocks[0].text if hasattr(blocks[0], "text") else str(blocks[0])
    return json.loads(text)


def _extract_resource_text(read_result: Any) -> str:
    """Універсально дістає текст із відповіді FastMCP.read_resource()."""
    items = list(read_result)
    first = items[0]
    if hasattr(first, "content"):
        return str(first.content)
    if hasattr(first, "text"):
        return str(first.text)
    return str(first)


@pytest.mark.asyncio
async def test_list_tools_has_all_five_tools_and_docstrings():
    """Перевіряє, що сервер експонує 5 tools і кожен має непорожній опис (docstring)."""
    tools = await mcp.list_tools()
    tool_names = {t.name for t in tools}

    expected = {
        "get_promo_details",
        "list_promos_by_filter",
        "check_supplier_budget",
        "calculate_campaign_roi",
        "approve_or_publish_promo",
    }
    assert expected.issubset(tool_names)
    for t in tools:
        assert t.description and len(t.description.strip()) > 20


@pytest.mark.asyncio
async def test_call_get_promo_details_success_and_not_found():
    """Перевіряє читання існуючої акції та коректну помилку для неіснуючої."""
    res_ok = _extract_tool_json(await mcp.call_tool("get_promo_details", {"promo_code": "TECH_START"}))
    assert res_ok["status"] == "success"
    assert res_ok["promo"]["category"] == "electronics"
    assert res_ok["promo"]["discount_percent"] == 15

    res_missing = _extract_tool_json(await mcp.call_tool("get_promo_details", {"promo_code": "NO_SUCH_PROMO"}))
    assert res_missing["status"] == "error"
    assert res_missing["error_type"] == "not_found"


@pytest.mark.asyncio
async def test_call_list_promos_by_filter():
    """Перевіряє фільтрацію акцій за категорією та статусом активності."""
    active_res = _extract_tool_json(
        await mcp.call_tool("list_promos_by_filter", {"category": "electronics", "only_active": True})
    )
    assert active_res["status"] == "success"
    assert active_res["count"] >= 1
    assert all(p["active"] and p["category"] == "electronics" for p in active_res["promos"])

    all_res = _extract_tool_json(
        await mcp.call_tool("list_promos_by_filter", {"category": "all", "only_active": False})
    )
    assert all_res["count"] >= 4


@pytest.mark.asyncio
async def test_call_check_supplier_budget_auto_vs_hitl():
    """Перевіряє розрахунок чистого навантаження та прапорець requires_director_approval."""
    # 20% знижка з 50% компенсацією => чисте навантаження 10% (<= 15% для electronics)
    low_risk = _extract_tool_json(
        await mcp.call_tool(
            "check_supplier_budget",
            {
                "category": "electronics",
                "planned_discount_percent": 20,
                "supplier_compensation_percent": 50,
            },
        )
    )
    assert low_risk["status"] == "success"
    assert low_risk["net_company_discount_percent"] == 10.0
    assert low_risk["requires_director_approval"] is False

    # 40% знижка без компенсації => чисте навантаження 40% (> 15% для electronics)
    high_risk = _extract_tool_json(
        await mcp.call_tool(
            "check_supplier_budget",
            {
                "category": "electronics",
                "planned_discount_percent": 40,
                "supplier_compensation_percent": 0,
            },
        )
    )
    assert high_risk["status"] == "success"
    assert high_risk["net_company_discount_percent"] == 40.0
    assert high_risk["requires_director_approval"] is True


@pytest.mark.asyncio
async def test_call_calculate_campaign_roi_profitable_and_unprofitable():
    """Перевіряє розрахунок ROI для прибуткової (AUTUMN_COMP_26) та збиткової (SUMMER_STYLE_26) акцій."""
    good = _extract_tool_json(await mcp.call_tool("calculate_campaign_roi", {"promo_code": "AUTUMN_COMP_26"}))
    assert good["status"] == "success"
    assert good["net_profit_impact_uah"] > 0
    assert good["roi_percent"] > 0

    bad = _extract_tool_json(await mcp.call_tool("calculate_campaign_roi", {"promo_code": "SUMMER_STYLE_26"}))
    assert bad["status"] == "success"
    assert bad["net_profit_impact_uah"] < 0
    assert bad["roi_percent"] < 0


@pytest.mark.asyncio
async def test_call_approve_or_publish_promo_validation_and_creation():
    """Перевіряє валідацію граничних значень (знижка > 70%) та успішну публікацію нової акції."""
    invalid = _extract_tool_json(
        await mcp.call_tool(
            "approve_or_publish_promo",
            {
                "promo_code": "BAD_DISC_99",
                "category": "electronics",
                "discount_percent": 85,
                "supplier_compensation_percent": 20,
                "start_date": "2026-12-21",
                "end_date": "2026-12-31",
            },
        )
    )
    assert invalid["status"] == "error"
    assert invalid["error_type"] == "validation"

    test_code = "UNIT_TEST_PROMO_26"
    MCP_PROMO_STORE.pop(test_code, None)
    try:
        created = _extract_tool_json(
            await mcp.call_tool(
                "approve_or_publish_promo",
                {
                    "promo_code": test_code,
                    "category": "home",
                    "discount_percent": 15,
                    "supplier_compensation_percent": 40,
                    "start_date": "2026-12-21",
                    "end_date": "2026-12-31",
                },
            )
        )
        assert created["status"] == "success"
        assert created["published"] is True
        assert test_code in MCP_PROMO_STORE
    finally:
        MCP_PROMO_STORE.pop(test_code, None)


@pytest.mark.asyncio
async def test_list_and_read_resources():
    """Перевіряє MCP Resources: перелік ресурсів і читання політики та картки акції."""
    resources = await mcp.list_resources()
    uris = {str(r.uri) for r in resources}
    assert "promo://policies/limits" in uris

    policy_text = _extract_resource_text(await mcp.read_resource("promo://policies/limits"))
    policy_data = json.loads(policy_text)
    assert policy_data["max_discount_percent"] == 70
    assert "electronics" in policy_data["auto_approval_net_discount_limits"]

    promo_text = _extract_resource_text(await mcp.read_resource("promo://catalog/TECH_START"))
    promo_data = json.loads(promo_text)
    assert promo_data["promo_code"] == "TECH_START"


@pytest.mark.asyncio
async def test_list_and_get_prompts():
    """Перевіряє MCP Prompts: наявність шаблону promo_executive_brief та підстановку параметрів."""
    prompts = await mcp.list_prompts()
    prompt_names = {p.name for p in prompts}
    assert "promo_executive_brief" in prompt_names

    rendered = await mcp.get_prompt(
        "promo_executive_brief",
        arguments={"promo_code": "AUTUMN_COMP_26", "audience": "CFO", "tone": "стислий"},
    )
    assert rendered.messages
    content = rendered.messages[0].content
    text = content.text if hasattr(content, "text") else str(content)
    assert "AUTUMN_COMP_26" in text
    assert "CFO" in text
    