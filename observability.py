"""
Модуль Observability на базі Langfuse (Завдання 5).

Забезпечує:
  - Автоматичне підключення Langfuse CallbackHandler (сумісність із SDK v3/v4 та v2).
  - Формування конфігурації LangGraph із thread_id, callbacks та Langfuse-метаданими
    (langfuse_session_id, langfuse_user_id, langfuse_tags).
  - Безпечну деградацію (graceful degradation), якщо ключі LANGFUSE_* ще не налаштовано.
  - Коректне відправлення буферизованих трейсів через flush_langfuse().
"""

import os
from typing import Any

from dotenv import load_dotenv

load_dotenv()

_PLACEHOLDER_PREFIXES = ("pk-lf-your", "sk-lf-your", "")


def is_langfuse_configured() -> bool:
    """Перевіряє, чи задані реальні ключі Langfuse у змінних середовища."""
    pub = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
    sec = os.getenv("LANGFUSE_SECRET_KEY", "").strip()
    if not pub or not sec:
        return False
    if pub.startswith("pk-lf-your") or sec.startswith("sk-lf-your"):
        return False
    return True


def create_langfuse_handler(
    session_id: str | None = None,
    user_id: str = "hw3_promo_operator",
    tags: list[str] | None = None,
) -> Any | None:
    """
    Створює Langfuse CallbackHandler для LangChain/LangGraph.
    Підтримує SDK v3/v4 (langfuse.langchain.CallbackHandler) та fallback на v2.
    Повертає None, якщо ключі Langfuse не налаштовані.
    """
    if not is_langfuse_configured():
        return None

    # Уніфікація host для різних версій SDK (LANGFUSE_HOST / LANGFUSE_BASE_URL)
    host = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com").strip()
    os.environ.setdefault("LANGFUSE_BASE_URL", host)

    # SDK v3 / v4: конструктор без параметрів, атрибути передаються через config["metadata"]
    try:
        from langfuse.langchain import CallbackHandler  # type: ignore[import-not-found]

        return CallbackHandler()
    except ImportError:
        pass

    # Fallback для SDK v2.x
    try:
        from langfuse.callback import CallbackHandler as CallbackHandlerV2  # type: ignore[import-not-found]

        return CallbackHandlerV2(
            public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
            secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
            host=host,
            session_id=session_id,
            user_id=user_id,
            tags=tags or ["hw3-mas"],
        )
    except Exception as exc:
        print(f"[Observability] Не вдалося ініціалізувати Langfuse CallbackHandler: {exc}")
        return None


def build_langgraph_config(
    thread_id: str,
    session_id: str | None = None,
    user_id: str = "hw3_promo_operator",
    tags: list[str] | None = None,
    run_name: str | None = None,
) -> dict[str, Any]:
    """
    Формує повний config для LangGraph ainvoke/invoke з інтегрованим Langfuse-трейсингом.
    """
    effective_session = session_id or thread_id
    effective_tags = tags or ["hw3-mas", "langgraph"]

    config: dict[str, Any] = {
        "configurable": {"thread_id": thread_id},
        "metadata": {
            "langfuse_session_id": effective_session,
            "langfuse_user_id": user_id,
            "langfuse_tags": effective_tags,
        },
    }
    if run_name:
        config["run_name"] = run_name

    handler = create_langfuse_handler(
        session_id=effective_session,
        user_id=user_id,
        tags=effective_tags,
    )
    if handler is not None:
        config["callbacks"] = [handler]

    return config


def flush_langfuse() -> None:
    """Примусово відправляє всі накопичені spans/traces у Langfuse перед завершенням скрипта."""
    if not is_langfuse_configured():
        return
    try:
        from langfuse import get_client  # type: ignore[import-not-found]

        client = get_client()
        client.flush()
    except Exception:
        # Для SDK v2 окремий get_client() відсутній — callback скидає дані сам
        pass


def check_langfuse_connection() -> dict[str, Any]:
    """Перевіряє підключення до Langfuse API та повертає діагностичний статус."""
    if not is_langfuse_configured():
        return {
            "configured": False,
            "authenticated": False,
            "host": os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com"),
            "message": "Задайте LANGFUSE_PUBLIC_KEY та LANGFUSE_SECRET_KEY у файлі .env.",
        }

    host = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com").strip()
    os.environ.setdefault("LANGFUSE_BASE_URL", host)
    try:
        from langfuse import get_client  # type: ignore[import-not-found]

        client = get_client()
        auth_ok = bool(client.auth_check())
        return {
            "configured": True,
            "authenticated": auth_ok,
            "host": host,
            "message": "Підключення до Langfuse успішне!" if auth_ok else "Помилка автентифікації ключів Langfuse.",
        }
    except Exception as exc:
        return {
            "configured": True,
            "authenticated": False,
            "host": host,
            "message": f"Помилка перевірки Langfuse: {exc}",
        }


if __name__ == "__main__":
    status = check_langfuse_connection()
    print("=== Діагностика Langfuse Observability ===")
    for k, v in status.items():
        print(f"  {k}: {v}")