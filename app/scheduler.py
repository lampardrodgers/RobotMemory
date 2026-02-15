from __future__ import annotations

import threading
from datetime import datetime, timedelta, timezone

from app.agent_service import AgentService
from app.store import SQLiteStore


class CompressionScheduler:
    def __init__(self, store: SQLiteStore, agent: AgentService) -> None:
        self._store = store
        self._agent = agent
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._loop, name="compression-scheduler", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)

    def run_due_cycles(self) -> dict[str, int]:
        now = datetime.now(timezone.utc)
        cycles = ["daily", "weekly", "monthly", "yearly"]
        run_count: dict[str, int] = {cycle: 0 for cycle in cycles}
        households = self._store.list_households()
        for cycle in cycles:
            state = self._store.get_scheduler_state(cycle)
            next_run = self._parse_time(state["next_run_at"]) if state and state.get("next_run_at") else None
            if next_run is None:
                next_run = self._default_next_run(now, cycle)
                self._store.set_scheduler_state(cycle, state["last_run_at"] if state else None, next_run.isoformat())
                continue
            if now < next_run:
                continue
            for household_id in households:
                self._agent.compress(household_id=household_id, cycle=cycle)
                run_count[cycle] += 1
            next_slot = self._default_next_run(now + timedelta(minutes=1), cycle)
            self._store.set_scheduler_state(cycle, now.isoformat(), next_slot.isoformat())
        return run_count

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.run_due_cycles()
            self._stop.wait(timeout=60.0)

    def _parse_time(self, raw: str | None) -> datetime | None:
        if not raw:
            return None
        try:
            return datetime.fromisoformat(raw)
        except ValueError:
            return None

    def _default_next_run(self, now: datetime, cycle: str) -> datetime:
        base = now.astimezone(timezone.utc)
        if cycle == "daily":
            slot = base.replace(hour=2, minute=0, second=0, microsecond=0)
            return slot if slot > base else slot + timedelta(days=1)
        if cycle == "weekly":
            slot = base.replace(hour=3, minute=0, second=0, microsecond=0)
            days_until_sunday = (6 - slot.weekday()) % 7
            slot = slot + timedelta(days=days_until_sunday)
            if slot <= base:
                slot += timedelta(days=7)
            return slot
        if cycle == "monthly":
            slot = base.replace(day=1, hour=4, minute=0, second=0, microsecond=0)
            if slot <= base:
                month = 1 if slot.month == 12 else slot.month + 1
                year = slot.year + 1 if slot.month == 12 else slot.year
                slot = slot.replace(year=year, month=month, day=1)
            return slot
        if cycle == "yearly":
            slot = base.replace(month=1, day=1, hour=5, minute=0, second=0, microsecond=0)
            if slot <= base:
                slot = slot.replace(year=slot.year + 1)
            return slot
        return base + timedelta(days=1)
