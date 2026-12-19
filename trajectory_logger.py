"""
Логер траєкторій MAS та механізми обмеження виконання (Reused з ДЗ1).
Розширено полем agent_name для відстеження роботи кожного агента в мультиагентній системі.
"""

from datetime import datetime, timezone
import json
import time
from typing import Any

# Глобальні ліміти безпеки виконання (Reused з ДЗ1)
MAX_STEPS: int = 12
STEP_TIMEOUT_SEC: float = 45.0
MAX_REPEATED_TOOL_CALLS: int = 3


class LoopDetector:
    """Детектор зациклення однакових викликів інструментів у межах одного запуску агента."""

    def __init__(self, max_repeats: int = MAX_REPEATED_TOOL_CALLS) -> None:
        self.max_repeats = max_repeats
        self._history: list[str] = []

    def reset(self) -> None:
        """Скидає історію викликів перед новим запитом."""
        self._history.clear()

    def register_and_check(self, agent_name: str, tool_name: str, tool_args: dict[str, Any]) -> bool:
        """
        Реєструє виклик інструменту та повертає True, якщо виявлено зациклення.
        """
        signature = f"{agent_name}:{tool_name}:{json.dumps(tool_args, sort_keys=True, ensure_ascii=False)}"
        self._history.append(signature)
        return self._history.count(signature) >= self.max_repeats


class TrajectoryLogger:
    """Логер траєкторії виконання MAS у форматі JSON з підтримкою поля agent_name."""

    def __init__(self) -> None:
        self.steps: list[dict[str, Any]] = []
        self.start_time: float = time.monotonic()

    def reset(self) -> None:
        """Очищає накопичені кроки та перезапускає таймер."""
        self.steps = []
        self.start_time = time.monotonic()

    def log_step(
        self,
        step_num: int,
        agent_name: str,
        node: str,
        input_data: str,
        output_data: str,
        tool_calls: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Додає запис про крок виконання агента/вузла графа та повертає цей запис."""
        entry: dict[str, Any] = {
            "step": step_num,
            "agent_name": agent_name,
            "node": node,
            "input": str(input_data)[:600],
            "output": str(output_data)[:600],
            "tool_calls": tool_calls or [],
            "timestamp": datetime.now(tz=timezone.utc).isoformat(),
            "elapsed_ms": int((time.monotonic() - self.start_time) * 1000),
        }
        if metadata:
            entry["metadata"] = metadata
        self.steps.append(entry)
        return entry

    def save(self, filepath: str = "trajectory.json") -> None:
        """Зберігає повну траєкторію MAS у JSON-файл."""
        agents_involved = sorted({s["agent_name"] for s in self.steps})
        payload = {
            "total_steps": len(self.steps),
            "agents_involved": agents_involved,
            "total_time_ms": int((time.monotonic() - self.start_time) * 1000),
            "trajectory": self.steps,
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)