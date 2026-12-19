"""
Кастомний MCP-сервер (Завдання 3) для домену управління ціновими та компенсаційними акціями.
Реалізує всі три примітиви Model Context Protocol:
  - 5 Tools (з детальними docstrings, type hints, валідацією та обробкою помилок)
  - 2 Resources (read-only корпоративний довідник і динамічна картка акції)
  - 1 Prompt (стандартизований шаблон звіту для менеджменту)
"""

from datetime import date
import json
import re
from typing import Any

from mcp.server.fastmcp import FastMCP

# Ініціалізація MCP-сервера
mcp = FastMCP(
    name="PromoManagementMCP",
    instructions=(
        "MCP-сервер управління ціновими та компенсаційними акціями. "
        "Надає інструменти перевірки бюджету, розрахунку ROI, перегляду та публікації акцій, "
        "а також read-only довідники політик і шаблони звітів."
    ),
)

# Ізольоване сховище MCP-сервера (відповідає структурі ДЗ1/ДЗ2)
MCP_PROMO_STORE: dict[str, dict[str, Any]] = {
    "TECH_START": {
        "promo_code": "TECH_START",
        "category": "electronics",
        "discount_percent": 15,
        "supplier_compensation_percent": 50,
        "start_date": "2026-11-01",
        "end_date": "2026-12-31",
        "active": True,
    },
    "HOME_COZY": {
        "promo_code": "HOME_COZY",
        "category": "home",
        "discount_percent": 20,
        "supplier_compensation_percent": 30,
        "start_date": "2026-11-10",
        "end_date": "2026-12-20",
        "active": True,
    },
    "AUTUMN_COMP_26": {
        "promo_code": "AUTUMN_COMP_26",
        "category": "electronics",
        "discount_percent": 25,
        "supplier_compensation_percent": 60,
        "start_date": "2026-09-01",
        "end_date": "2026-09-30",
        "active": False,
    },
    "SUMMER_STYLE_26": {
        "promo_code": "SUMMER_STYLE_26",
        "category": "clothing",
        "discount_percent": 40,
        "supplier_compensation_percent": 0,
        "start_date": "2026-07-01",
        "end_date": "2026-07-31",
        "active": False,
    },
}

MCP_RESULTS_STORE: dict[str, dict[str, float]] = {
    "AUTUMN_COMP_26": {
        "baseline_revenue": 1_200_000.0,
        "actual_revenue": 1_860_000.0,
        "gross_margin_before_discount_pct": 32.0,
        "total_discount_given": 465_000.0,
    },
    "SUMMER_STYLE_26": {
        "baseline_revenue": 800_000.0,
        "actual_revenue": 920_000.0,
        "gross_margin_before_discount_pct": 45.0,
        "total_discount_given": 368_000.0,
    },
}

ALLOWED_CATEGORIES = {"electronics", "clothing", "home", "all"}
CATEGORY_NET_DISCOUNT_LIMITS = {
    "electronics": 15.0,
    "home": 20.0,
    "clothing": 20.0,
    "all": 15.0,
}


def _validate_promo_code(code: str) -> str:
    """Перевіряє формат промокоду (4–20 символів, A-Z, 0-9, _)."""
    cleaned = code.strip().upper()
    if not (4 <= len(cleaned) <= 20) or not re.match(r"^[A-Z0-9_]+$", cleaned):
        raise ValueError(
            "Промокод має містити 4–20 символів у верхньому регістрі (лише A-Z, 0-9 та _)."
        )
    return cleaned


# ── MCP TOOLS (5 інструментів) ───────────────────────────────────────────────

@mcp.tool()
def get_promo_details(promo_code: str) -> str:
    """Повертає детальну картку цінової або компенсаційної акції за її промокодом.

    Використовуйте цей інструмент для перевірки параметрів конкретної акції
    (знижка, частка компенсації постачальника, дати дії, статус активності).

    Args:
        promo_code: Унікальний код акції (наприклад, TECH_START або AUTUMN_COMP_26).

    Returns:
        JSON-рядок із даними акції або структурованим описом помилки.
    """
    try:
        code = _validate_promo_code(promo_code)
        promo = MCP_PROMO_STORE.get(code)
        if not promo:
            return json.dumps(
                {"status": "error", "error_type": "not_found", "message": f"Акцію '{code}' не знайдено."},
                ensure_ascii=False,
            )
        return json.dumps({"status": "success", "promo": promo}, ensure_ascii=False)
    except Exception as exc:
        return json.dumps(
            {"status": "error", "error_type": "validation", "message": str(exc)},
            ensure_ascii=False,
        )


@mcp.tool()
def list_promos_by_filter(category: str = "all", only_active: bool = True) -> str:
    """Повертає перелік акцій із MCP-реєстру з фільтрацією за категорією та статусом.

    Використовуйте цей інструмент, коли потрібно отримати список доступних або
    історичних акцій для категорії товарів ('electronics', 'clothing', 'home' або 'all').

    Args:
        category: Категорія товарів ('electronics', 'clothing', 'home' або 'all').
        only_active: True — лише діючі акції; False — усі акції разом із завершеними.

    Returns:
        JSON-рядок зі списком знайдених акцій та їхньою кількістю.
    """
    try:
        cat = category.strip().lower()
        if cat not in ALLOWED_CATEGORIES:
            raise ValueError(f"Непідтримувана категорія '{category}'. Доступні: {sorted(ALLOWED_CATEGORIES)}")

        items = [
            promo
            for promo in MCP_PROMO_STORE.values()
            if (cat == "all" or promo["category"] == cat)
            and (not only_active or promo["active"])
        ]
        return json.dumps(
            {"status": "success", "category": cat, "only_active": only_active, "count": len(items), "promos": items},
            ensure_ascii=False,
        )
    except Exception as exc:
        return json.dumps(
            {"status": "error", "error_type": "validation", "message": str(exc)},
            ensure_ascii=False,
        )


@mcp.tool()
def check_supplier_budget(
    category: str,
    planned_discount_percent: int,
    supplier_compensation_percent: int,
) -> str:
    """Перевіряє фінансове навантаження планованої акції на компанію та відповідність лімітам.

    Розраховує чисту частку знижки компанії після компенсації постачальника та визначає,
    чи потрібне додаткове підтвердження комерційного директора (HITL).

    Args:
        category: Категорія товарів ('electronics', 'clothing', 'home' або 'all').
        planned_discount_percent: Планова знижка у відсотках (1–70).
        supplier_compensation_percent: Частка компенсації постачальника у відсотках (0–100).

    Returns:
        JSON-рядок із чистим навантаженням компанії, лімітом категорії та статусом ризику.
    """
    try:
        cat = category.strip().lower()
        if cat not in ALLOWED_CATEGORIES:
            raise ValueError(f"Непідтримувана категорія '{category}'.")
        if not 1 <= planned_discount_percent <= 70:
            raise ValueError("Знижка має бути в діапазоні від 1 до 70%.")
        if not 0 <= supplier_compensation_percent <= 100:
            raise ValueError("Компенсація постачальника має бути в межах 0–100%.")

        net_company_discount_pct = round(
            planned_discount_percent * (1.0 - supplier_compensation_percent / 100.0), 2
        )
        max_auto_limit = CATEGORY_NET_DISCOUNT_LIMITS[cat]
        requires_approval = net_company_discount_pct > max_auto_limit

        return json.dumps(
            {
                "status": "success",
                "category": cat,
                "planned_discount_percent": planned_discount_percent,
                "supplier_compensation_percent": supplier_compensation_percent,
                "net_company_discount_percent": net_company_discount_pct,
                "auto_approval_limit_percent": max_auto_limit,
                "requires_director_approval": requires_approval,
                "recommendation": (
                    "Потрібне підтвердження комерційного директора (HITL) або збільшення компенсації постачальника."
                    if requires_approval
                    else "У межах корпоративного ліміту, дозволено стандартний запуск."
                ),
            },
            ensure_ascii=False,
        )
    except Exception as exc:
        return json.dumps(
            {"status": "error", "error_type": "validation", "message": str(exc)},
            ensure_ascii=False,
        )


@mcp.tool()
def calculate_campaign_roi(promo_code: str) -> str:
    """Розраховує повну фінансову ефективність завершеної акції (uplift, чисті витрати, ROI).

    Використовуйте цей MCP-інструмент для аналізу завершених акцій на основі
    історичних даних виручки та маржі.

    Args:
        promo_code: Промокод завершеної акції (наприклад, AUTUMN_COMP_26 або SUMMER_STYLE_26).

    Returns:
        JSON-рядок із детальними фінансовими метриками та вердиктом ефективності.
    """
    try:
        code = _validate_promo_code(promo_code)
        promo = MCP_PROMO_STORE.get(code)
        if not promo:
            return json.dumps(
                {"status": "error", "error_type": "not_found", "message": f"Промокод '{code}' не знайдено."},
                ensure_ascii=False,
            )
        if promo["active"]:
            return json.dumps(
                {
                    "status": "error",
                    "error_type": "business_rule",
                    "message": f"Акція '{code}' ще активна; розрахунок ROI виконується після завершення.",
                },
                ensure_ascii=False,
            )
        metrics = MCP_RESULTS_STORE.get(code)
        if not metrics:
            return json.dumps(
                {"status": "error", "error_type": "not_found", "message": f"Немає історичних даних для '{code}'."},
                ensure_ascii=False,
            )

        baseline = metrics["baseline_revenue"]
        actual = metrics["actual_revenue"]
        margin_rate = metrics["gross_margin_before_discount_pct"] / 100.0
        total_discount = metrics["total_discount_given"]
        comp_rate = promo["supplier_compensation_percent"] / 100.0

        incremental_revenue = actual - baseline
        uplift_pct = round((incremental_revenue / baseline) * 100, 2)
        supplier_comp_uah = round(total_discount * comp_rate, 2)
        net_company_cost = round(total_discount - supplier_comp_uah, 2)
        incremental_profit = round(incremental_revenue * margin_rate, 2)
        net_profit_impact = round(incremental_profit - net_company_cost, 2)
        roi_pct = round((net_profit_impact / net_company_cost) * 100, 2) if net_company_cost > 0 else 100.0

        return json.dumps(
            {
                "status": "success",
                "promo_code": code,
                "sales_uplift_percent": uplift_pct,
                "supplier_compensation_uah": supplier_comp_uah,
                "net_company_cost_uah": net_company_cost,
                "incremental_gross_profit_uah": incremental_profit,
                "net_profit_impact_uah": net_profit_impact,
                "roi_percent": roi_pct,
                "verdict": "Ефективна (прибуткова)" if net_profit_impact > 0 else "Неефективна (збиткова)",
            },
            ensure_ascii=False,
        )
    except Exception as exc:
        return json.dumps(
            {"status": "error", "error_type": "validation", "message": str(exc)},
            ensure_ascii=False,
        )


@mcp.tool()
def approve_or_publish_promo(
    promo_code: str,
    category: str,
    discount_percent: int,
    supplier_compensation_percent: int,
    start_date: str,
    end_date: str,
) -> str:
    """РИЗИКОВА ДІЯ: Публікує нову цінову або компенсаційну акцію у виробничому реєстрі MCP.

    Має прямий фінансовий вплив на ціни в каталозі (кандидат для HITL у Завданні 4).
    Перед викликом рекомендується перевірити бюджет через check_supplier_budget.

    Args:
        promo_code: Унікальний код акції (4–20 символів, A-Z, 0-9, _).
        category: Категорія товарів ('electronics', 'clothing', 'home' або 'all').
        discount_percent: Розмір знижки у відсотках (1–70).
        supplier_compensation_percent: Частка компенсації постачальника у відсотках (0–100).
        start_date: Дата початку акції у форматі YYYY-MM-DD.
        end_date: Дата завершення акції у форматі YYYY-MM-DD (пізніша за start_date).

    Returns:
        JSON-рядок із підтвердженням публікації або описом помилки валідації.
    """
    try:
        code = _validate_promo_code(promo_code)
        cat = category.strip().lower()
        if cat not in ALLOWED_CATEGORIES:
            raise ValueError(f"Непідтримувана категорія '{category}'.")
        if not 1 <= discount_percent <= 70:
            raise ValueError("Знижка має бути в діапазоні від 1 до 70%.")
        if not 0 <= supplier_compensation_percent <= 100:
            raise ValueError("Компенсація постачальника має бути в межах 0–100%.")

        d_start = date.fromisoformat(start_date.strip())
        d_end = date.fromisoformat(end_date.strip())
        if d_end <= d_start:
            raise ValueError("Дата завершення (end_date) має бути пізнішою за дату початку (start_date).")

        if code in MCP_PROMO_STORE:
            return json.dumps(
                {"status": "error", "error_type": "business_rule", "message": f"Промокод '{code}' вже існує."},
                ensure_ascii=False,
            )

        record = {
            "promo_code": code,
            "category": cat,
            "discount_percent": discount_percent,
            "supplier_compensation_percent": supplier_compensation_percent,
            "start_date": d_start.isoformat(),
            "end_date": d_end.isoformat(),
            "active": True,
        }
        MCP_PROMO_STORE[code] = record
        return json.dumps(
            {"status": "success", "published": True, "promo": record},
            ensure_ascii=False,
        )
    except Exception as exc:
        return json.dumps(
            {"status": "error", "error_type": "validation", "message": str(exc)},
            ensure_ascii=False,
        )


# ── MCP RESOURCES (2 read-only ресурси) ──────────────────────────────────────

@mcp.resource("promo://policies/limits")
def get_promo_limits_policy() -> str:
    """Корпоративний read-only довідник лімітів знижок та порогів компенсацій."""
    policy = {
        "max_discount_percent": 70,
        "auto_approval_net_discount_limits": CATEGORY_NET_DISCOUNT_LIMITS,
        "min_target_roi_percent": 15.0,
        "min_target_uplift_percent": 20.0,
        "hitl_required_when": "Чисте навантаження компанії перевищує ліміт категорії або публікується нова акція.",
    }
    return json.dumps(policy, ensure_ascii=False, indent=2)


@mcp.resource("promo://catalog/{promo_code}")
def get_promo_catalog_resource(promo_code: str) -> str:
    """Read-only картка конкретної акції за URI promo://catalog/{promo_code}."""
    code = promo_code.strip().upper()
    promo = MCP_PROMO_STORE.get(code)
    if not promo:
        return json.dumps({"error": f"Акцію '{code}' не знайдено у каталозі."}, ensure_ascii=False)
    return json.dumps(promo, ensure_ascii=False, indent=2)


# ── MCP PROMPT (1+ шаблон) ───────────────────────────────────────────────────

@mcp.prompt()
def promo_executive_brief(
    promo_code: str,
    audience: str = "комерційний директор",
    tone: str = "аналітичний",
) -> str:
    """Генерує стандартизований шаблон запиту для підготовки управлінського звіту щодо акції."""
    return (
        f"Підготуй короткий управлінський звіт щодо акції '{promo_code.strip().upper()}' "
        f"для аудиторії: {audience}. Тон викладу: {tone}.\n"
        f"Структура звіту:\n"
        f"1. Параметри акції (категорія, знижка, компенсація постачальника, період).\n"
        f"2. Фінансовий ефект або оцінка ризиків (net discount / ROI / uplift).\n"
        f"3. Відповідність корпоративній політиці (promo://policies/limits).\n"
        f"4. Конкретна рекомендація щодо подальших дій."
    )


if __name__ == "__main__":
    # Запуск MCP-сервера через стандартний транспорт stdio
    mcp.run(transport="stdio")