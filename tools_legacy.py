"""
Reused-компоненти з ДЗ1 та ДЗ2:
1. Фабрика LLM (локальна Ollama qwen2.5:7b та OpenRouter).
2. In-memory бази акцій PROMO_DB, PROMO_RESULTS_DB та 5 Pydantic v2 інструментів.
3. Persistent ChromaDB RAG-сховище (chroma_db/) та інструмент search_knowledge.
"""

import hashlib
import math
from datetime import date
import json
import os
from pathlib import Path
import re
from typing import Literal, Optional

import chromadb
from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
CHROMA_DIR = BASE_DIR / "chroma_db"
CHROMA_COLLECTION_NAME = "promo_policies_kb"


# ── Фабрика LLM (Ollama / OpenRouter) ────────────────────────────────────────

def get_llm(temperature: float = 0.0, provider: Optional[str] = None) -> BaseChatModel:
    """
    Повертає налаштовану чат-модель залежно від LLM_PROVIDER у .env.
    Підтримує:
      - 'ollama': локальна модель (за замовчуванням qwen2.5:7b)
      - 'openrouter': хмарні дешеві моделі через OpenAI-сумісний API OpenRouter
    """
    selected = (provider or os.getenv("LLM_PROVIDER", "ollama")).strip().lower()

    if selected == "openrouter":
        api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        if not api_key or api_key.startswith("sk-or-v1-your-key"):
            raise ValueError(
                "Для LLM_PROVIDER=openrouter потрібно вказати валідний OPENROUTER_API_KEY у файлі .env."
            )
        model_name = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini").strip()
        base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").strip()
        return ChatOpenAI(
            model=model_name,
            api_key=api_key,
            base_url=base_url,
            temperature=temperature,
            timeout=60,
        )

    # За замовчуванням — локальна Ollama (qwen2.5:7b)
    ollama_model = os.getenv("OLLAMA_MODEL", "qwen2.5:7b").strip()
    ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip()
    return ChatOllama(
        model=ollama_model,
        base_url=ollama_url,
        temperature=temperature,
    )


# ── Початкові бази даних акцій (Reused з ДЗ1/ДЗ2) ───────────────────────────

PROMO_DB: dict[str, dict] = {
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

PROMO_RESULTS_DB: dict[str, dict] = {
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


# ── Pydantic v2 схеми параметрів (Reused з ДЗ1/ДЗ2) ─────────────────────────

class SearchPromosInput(BaseModel):
    """Параметри пошуку цінових акцій."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    category: Literal["electronics", "clothing", "home", "all"] = Field(
        default="all",
        description="Категорія товарів для фільтрації: 'electronics', 'clothing', 'home' або 'all'.",
    )
    only_active: bool = Field(
        default=True,
        description="Якщо True — повертає лише активні акції, якщо False — усі (включно із завершеними).",
    )


class CreatePromoInput(BaseModel):
    """Параметри створення нової цінової або компенсаційної акції."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    promo_code: str = Field(
        description="Унікальний промокод у верхньому регістрі (4–20 символів, лише A-Z, 0-9 та _)."
    )
    category: Literal["electronics", "clothing", "home", "all"] = Field(
        description="Категорія товарів: 'electronics', 'clothing', 'home' або 'all'."
    )
    discount_percent: int = Field(
        description="Розмір знижки у відсотках (від 1 до 70%)."
    )
    supplier_compensation_percent: int = Field(
        default=0,
        description="Частка компенсації знижки від постачальника у відсотках (0–100%).",
    )
    start_date: date = Field(description="Дата початку акції у форматі YYYY-MM-DD.")
    end_date: date = Field(description="Дата завершення акції у форматі YYYY-MM-DD.")

    @field_validator("promo_code")
    @classmethod
    def validate_promo_code(cls, v: str) -> str:
        if not (4 <= len(v) <= 20) or not re.match(r"^[A-Z0-9_]+$", v):
            raise ValueError(
                "Промокод має містити 4–20 символів у верхньому регістрі (лише A-Z, 0-9 та _)."
            )
        return v

    @field_validator("discount_percent")
    @classmethod
    def validate_discount(cls, v: int) -> int:
        if not 1 <= v <= 70:
            raise ValueError("Знижка має бути в діапазоні від 1 до 70%.")
        return v

    @field_validator("supplier_compensation_percent")
    @classmethod
    def validate_compensation(cls, v: int) -> int:
        if not 0 <= v <= 100:
            raise ValueError("Компенсація постачальника має бути в межах від 0 до 100%.")
        return v

    @model_validator(mode="after")
    def validate_dates_order(self) -> "CreatePromoInput":
        if self.end_date <= self.start_date:
            raise ValueError("Дата завершення (end_date) має бути пізнішою за дату початку (start_date).")
        return self


class UpdatePromoInput(BaseModel):
    """Параметри оновлення умов існуючої акції."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    promo_code: str = Field(description="Промокод акції, яку потрібно змінити.")
    discount_percent: Optional[int] = Field(
        default=None,
        description="Новий розмір знижки (1–70%). Якщо не змінюється — None.",
    )
    supplier_compensation_percent: Optional[int] = Field(
        default=None,
        description="Нова частка компенсації постачальника (0–100%). Якщо не змінюється — None.",
    )
    end_date: Optional[date] = Field(
        default=None,
        description="Нова дата завершення акції (YYYY-MM-DD). Якщо не змінюється — None.",
    )

    @field_validator("promo_code")
    @classmethod
    def validate_promo_code(cls, v: str) -> str:
        if not (4 <= len(v) <= 20) or not re.match(r"^[A-Z0-9_]+$", v):
            raise ValueError("Некоректний формат промокоду (очікуються A-Z, 0-9, _).")
        return v

    @field_validator("discount_percent")
    @classmethod
    def validate_discount(cls, v: Optional[int]) -> Optional[int]:
        if v is not None and not 1 <= v <= 70:
            raise ValueError("Знижка має бути в діапазоні від 1 до 70%.")
        return v

    @field_validator("supplier_compensation_percent")
    @classmethod
    def validate_compensation(cls, v: Optional[int]) -> Optional[int]:
        if v is not None and not 0 <= v <= 100:
            raise ValueError("Компенсація постачальника має бути в межах від 0 до 100%.")
        return v

    @model_validator(mode="after")
    def validate_at_least_one_field(self) -> "UpdatePromoInput":
        if (
            self.discount_percent is None
            and self.supplier_compensation_percent is None
            and self.end_date is None
        ):
            raise ValueError("Потрібно вказати хоча б один параметр для оновлення акції.")
        return self


class DeactivatePromoInput(BaseModel):
    """Параметри дострокової деактивації акції."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    promo_code: str = Field(description="Промокод діючої акції для деактивації.")
    reason: str = Field(description="Причина зупинки акції (мінімум 5 символів).")

    @field_validator("promo_code")
    @classmethod
    def validate_promo_code(cls, v: str) -> str:
        if not (4 <= len(v) <= 20) or not re.match(r"^[A-Z0-9_]+$", v):
            raise ValueError("Некоректний формат промокоду (очікуються A-Z, 0-9, _).")
        return v

    @field_validator("reason")
    @classmethod
    def validate_reason(cls, v: str) -> str:
        if len(v.strip()) < 5:
            raise ValueError("Причина деактивації має містити мінімум 5 символів.")
        return v.strip()


class PromoEffectivenessInput(BaseModel):
    """Параметри розрахунку ефективності завершеної акції."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    promo_code: str = Field(description="Промокод завершеної акції для розрахунку ROI та uplift.")

    @field_validator("promo_code")
    @classmethod
    def validate_promo_code(cls, v: str) -> str:
        if not (4 <= len(v) <= 20) or not re.match(r"^[A-Z0-9_]+$", v):
            raise ValueError("Некоректний формат промокоду (очікуються A-Z, 0-9, _).")
        return v


class SearchKnowledgeInput(BaseModel):
    """Параметри пошуку у векторній базі корпоративних регламентів ChromaDB."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str = Field(
        description="Пошуковий запит щодо правил, лімітів знижок, компенсацій постачальників або регламентів."
    )
    top_k: int = Field(
        default=3,
        ge=1,
        le=5,
        description="Кількість найбільш релевантних фрагментів бази знань (1–5).",
    )


# ── Інструменти БД акцій (Reused з ДЗ1/ДЗ2) ─────────────────────────────────

@tool(args_schema=SearchPromosInput)
def search_promos(category: str = "all", only_active: bool = True) -> str:
    """Шукає наявні цінові та компенсаційні акції в базі даних за категорією та статусом.

    Використовуйте цей інструмент, коли потрібно отримати перелік активних або завершених акцій
    із бази даних перед створенням, редагуванням чи аналізом.
    """
    results = []
    for promo in PROMO_DB.values():
        if category != "all" and promo["category"] != category:
            continue
        if only_active and not promo["active"]:
            continue
        results.append(promo)
    return json.dumps({"status": "success", "count": len(results), "promos": results}, ensure_ascii=False)


@tool(args_schema=CreatePromoInput)
def create_promo(
    promo_code: str,
    category: str,
    discount_percent: int,
    start_date: date,
    end_date: date,
    supplier_compensation_percent: int = 0,
) -> str:
    """Створює нову цінову або компенсаційну акцію в системі (РИЗИКОВА ДІЯ — потребує контролю).

    Знижка не може перевищувати 70%, а промокод має бути унікальним.
    """
    if promo_code in PROMO_DB:
        return json.dumps(
            {"status": "error", "error_type": "business_rule", "message": f"Промокод '{promo_code}' вже існує."},
            ensure_ascii=False,
        )

    new_promo = {
        "promo_code": promo_code,
        "category": category,
        "discount_percent": discount_percent,
        "supplier_compensation_percent": supplier_compensation_percent,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "active": True,
    }
    PROMO_DB[promo_code] = new_promo
    return json.dumps({"status": "success", "promo": new_promo}, ensure_ascii=False)


@tool(args_schema=UpdatePromoInput)
def update_promo(
    promo_code: str,
    discount_percent: Optional[int] = None,
    supplier_compensation_percent: Optional[int] = None,
    end_date: Optional[date] = None,
) -> str:
    """Вносить зміни в параметри існуючої активної акції (РИЗИКОВА ДІЯ)."""
    promo = PROMO_DB.get(promo_code)
    if not promo:
        return json.dumps(
            {"status": "error", "error_type": "not_found", "message": f"Промокод '{promo_code}' не знайдено."},
            ensure_ascii=False,
        )
    if not promo["active"]:
        return json.dumps(
            {"status": "error", "error_type": "business_rule", "message": f"Акція '{promo_code}' неактивна."},
            ensure_ascii=False,
        )
    if end_date is not None and end_date.isoformat() <= promo["start_date"]:
        return json.dumps(
            {"status": "error", "error_type": "validation", "message": "Нова дата завершення має бути пізнішою за дату початку."},
            ensure_ascii=False,
        )

    if discount_percent is not None:
        promo["discount_percent"] = discount_percent
    if supplier_compensation_percent is not None:
        promo["supplier_compensation_percent"] = supplier_compensation_percent
    if end_date is not None:
        promo["end_date"] = end_date.isoformat()

    return json.dumps({"status": "success", "promo": promo}, ensure_ascii=False)


@tool(args_schema=DeactivatePromoInput)
def deactivate_promo(promo_code: str, reason: str) -> str:
    """Достроково деактивує діючу акцію за промокодом із зазначенням причини (РИЗИКОВА ДІЯ)."""
    promo = PROMO_DB.get(promo_code)
    if not promo:
        return json.dumps(
            {"status": "error", "error_type": "not_found", "message": f"Промокод '{promo_code}' не знайдено."},
            ensure_ascii=False,
        )
    if not promo["active"]:
        return json.dumps(
            {"status": "error", "error_type": "business_rule", "message": f"Акція '{promo_code}' вже неактивна."},
            ensure_ascii=False,
        )

    promo["active"] = False
    promo["deactivation_reason"] = reason
    return json.dumps({"status": "success", "promo": promo}, ensure_ascii=False)


@tool(args_schema=PromoEffectivenessInput)
def calculate_promo_effectiveness(promo_code: str) -> str:
    """Розраховує фінансову ефективність (uplift, чисті витрати, ROI) завершеної акції."""
    promo = PROMO_DB.get(promo_code)
    if not promo:
        return json.dumps(
            {"status": "error", "error_type": "not_found", "message": f"Промокод '{promo_code}' не знайдено."},
            ensure_ascii=False,
        )
    if promo["active"]:
        return json.dumps(
            {
                "status": "error",
                "error_type": "business_rule",
                "message": f"Акція '{promo_code}' ще активна. Повний розрахунок доступний після завершення.",
            },
            ensure_ascii=False,
        )

    metrics = PROMO_RESULTS_DB.get(promo_code)
    if not metrics:
        return json.dumps(
            {"status": "error", "error_type": "not_found", "message": f"Немає даних продажів для '{promo_code}'."},
            ensure_ascii=False,
        )

    baseline = metrics["baseline_revenue"]
    actual = metrics["actual_revenue"]
    margin_rate = metrics["gross_margin_before_discount_pct"] / 100.0
    total_discount = metrics["total_discount_given"]
    comp_rate = promo.get("supplier_compensation_percent", 0) / 100.0

    incremental_revenue = actual - baseline
    sales_uplift_pct = round((incremental_revenue / baseline) * 100, 2)
    supplier_compensation = round(total_discount * comp_rate, 2)
    net_company_cost = round(total_discount - supplier_compensation, 2)
    incremental_gross_profit = round(incremental_revenue * margin_rate, 2)
    net_profit_impact = round(incremental_gross_profit - net_company_cost, 2)
    roi_pct = round((net_profit_impact / net_company_cost) * 100, 2) if net_company_cost > 0 else 100.0

    result = {
        "status": "success",
        "promo_code": promo_code,
        "category": promo["category"],
        "discount_percent": promo["discount_percent"],
        "supplier_compensation_percent": promo["supplier_compensation_percent"],
        "sales_uplift_percent": sales_uplift_pct,
        "total_discount_given_uah": total_discount,
        "supplier_compensation_uah": supplier_compensation,
        "net_company_cost_uah": net_company_cost,
        "incremental_gross_profit_uah": incremental_gross_profit,
        "net_profit_impact_uah": net_profit_impact,
        "roi_percent": roi_pct,
        "verdict": "Ефективна (прибуткова)" if net_profit_impact > 0 else "Неефективна (збиткова)",
    }
    return json.dumps(result, ensure_ascii=False)


# ── Persistent ChromaDB Knowledge Base (Agentic RAG з ДЗ2) ───────────────────

KNOWLEDGE_DOCS: list[dict[str, str]] = [
    {
        "id": "policy_discount_limits",
        "category": "limits",
        "text": (
            "Політика лімітів знижок: максимальний розмір будь-якої цінової знижки в системі становить 70%. "
            "Для категорії 'electronics' стандартна знижка без додаткового погодження фінансового директора "
            "не може перевищувати 20%, якщо компенсація постачальника менша за 50%. "
            "Для 'home' ліміт без погодження — 25%, для 'clothing' — 35%."
        ),
    },
    {
        "id": "policy_supplier_compensation",
        "category": "compensation",
        "text": (
            "Регламент компенсаційних акцій: постачальник може компенсувати від 0% до 100% суми наданої знижки. "
            "Якщо чисте навантаження на маржу компанії (discount_percent * (1 - supplier_compensation_percent/100)) "
            "перевищує 15% для electronics або 20% для home/clothing, акція класифікується як високоризикова "
            "і потребує обов'язкового ручного підтвердження (HITL) комерційного директора."
        ),
    },
    {
        "id": "policy_roi_benchmarks",
        "category": "analytics",
        "text": (
            "Критерії оцінки ефективності акцій: акція вважається успішною, якщо чистий вплив на прибуток "
            "(net_profit_impact_uah) додатний, ROI >= 15%, а sales uplift становить не менше 20%. "
            "Якщо ROI від'ємний (як у випадку глибоких знижок без компенсації постачальника), "
            "повторний запуск без компенсації щонайменше 40% заборонений."
        ),
    },
    {
        "id": "policy_deactivation_rules",
        "category": "operations",
        "text": (
            "Регламент дострокової деактивації акцій: активну акцію можна зупинити достроково у разі "
            "вичерпання акційного стоку, помилки ціноутворення, відмови постачальника від компенсації "
            "або падіння маржі нижче критичного порогу. Обов'язково фіксується письмова причина (від 5 символів) "
            "та запис у журналі аудиту."
        ),
    },
    {
        "id": "policy_promo_naming",
        "category": "standards",
        "text": (
            "Стандарт іменування промокодів: промокод має довжину 4–20 символів, складається виключно "
            "з великих латинських літер, цифр та підкреслення (A-Z, 0-9, _). Рекомендований формат: "
            "СЕЗОН_КАТЕГОРІЯ_РІК (наприклад, WINTER_TECH_26). Дублювання кодів заборонене."
        ),
    },
]

_chroma_collection = None


def _embed_text(text: str, dim: int = 384) -> list[float]:
    """
    Детермінований локальний ембедінг (слова + символьні 3/4-грами з L2-нормалізацією).
    Усуває залежність від ONNX/tokenizers і коректно індексує українські словоформи.
    """
    vec = [0.0] * dim
    tokens = re.findall(r"[a-zа-яіїєґ0-9_]+", text.lower())
    features: list[str] = []
    for tok in tokens:
        features.append(f"w:{tok}")
        if len(tok) >= 3:
            for n in (3, 4):
                for i in range(len(tok) - n + 1):
                    features.append(f"g{n}:{tok[i : i + n]}")

    for feat in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        idx = val % dim
        sign = 1.0 if (val >> 63) == 0 else -1.0
        vec[idx] += sign

    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def init_knowledge_base() -> chromadb.Collection:
    """Ініціалізує persistent ChromaDB у папці chroma_db/ та наповнює корпоративними правилами."""
    global _chroma_collection
    if _chroma_collection is not None:
        return _chroma_collection

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(
        name=CHROMA_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    if collection.count() == 0:
        collection.add(
            ids=[d["id"] for d in KNOWLEDGE_DOCS],
            documents=[d["text"] for d in KNOWLEDGE_DOCS],
            embeddings=[_embed_text(d["text"]) for d in KNOWLEDGE_DOCS],
            metadatas=[{"category": d["category"]} for d in KNOWLEDGE_DOCS],
        )

    _chroma_collection = collection
    return collection


@tool(args_schema=SearchKnowledgeInput)
def search_knowledge(query: str, top_k: int = 3) -> str:
    """Шукає корпоративні правила, ліміти знижок, вимоги до компенсацій і регламенти у ChromaDB."""
    collection = init_knowledge_base()
    result = collection.query(
        query_embeddings=[_embed_text(query)],
        n_results=min(top_k, len(KNOWLEDGE_DOCS)),
    )
    docs = result.get("documents", [[]])[0]
    ids = result.get("ids", [[]])[0]
    distances = result.get("distances", [[]])[0]

    matches = [
        {"doc_id": doc_id, "distance": round(float(dist), 4), "content": doc}
        for doc_id, dist, doc in zip(ids, distances, docs)
    ]
    return json.dumps({"status": "success", "query": query, "matches": matches}, ensure_ascii=False)


DOMAIN_TOOLS = [
    search_promos,
    create_promo,
    update_promo,
    deactivate_promo,
    calculate_promo_effectiveness,
]

ALL_LEGACY_TOOLS = [*DOMAIN_TOOLS, search_knowledge]