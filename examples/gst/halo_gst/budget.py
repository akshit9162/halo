"""Zero out-of-pocket spend: every GPU run reserves its worst case (GPUs x rate x hard timeout) against the platform's
credit before it starts, and is refused if that would cross the credit less a 5% margin. The ledger is an append-only
JSONL; a reservation never settled (a crashed launcher) keeps counting at its worst case.
"""

import json
import time
import uuid
from pathlib import Path
from typing import Any

import yaml

MARGIN = 0.05


class BudgetExceeded(RuntimeError):
    pass


class Budget:
    def __init__(self, config_path: str | Path, ledger_path: str | Path):
        self.config_path, self.ledger_path = Path(config_path), Path(ledger_path)
        self.platforms: dict[str, dict[str, Any]] = yaml.safe_load(self.config_path.read_text())["platforms"]

    def _entries(self) -> list[dict[str, Any]]:
        if not self.ledger_path.exists():
            return []
        return [json.loads(line) for line in self.ledger_path.read_text().splitlines() if line.strip()]

    def spent(self, platform: str) -> float:
        """Settled runs at their cost, open reservations at their worst case."""
        latest: dict[str, dict[str, Any]] = {}
        for entry in self._entries():
            if entry["platform"] == platform:
                latest[entry.get("id", entry["name"])] = entry
        return sum(float(e["usd"]) for e in latest.values())

    def remaining(self, platform: str) -> float:
        return float(self.platforms[platform]["credit_usd"]) - self.spent(platform)

    def worst_case(self, platform: str, gpu: str, *, gpus: int, timeout_hours: float) -> float:
        cfg = self.platforms.get(platform)
        if cfg is None:
            raise BudgetExceeded(f"{platform}: no credit recorded in {self.config_path.name}; nothing may run there")
        rate = (cfg.get("rates_usd_per_hour") or {}).get(gpu)
        if rate is None:
            raise BudgetExceeded(f"{platform}: no rate for {gpu} in {self.config_path.name}; add it before running")
        return float(rate) * gpus * timeout_hours

    def reserve(self, platform: str, name: str, gpu: str, *, gpus: int, timeout_hours: float) -> dict[str, Any]:
        cost = self.worst_case(platform, gpu, gpus=gpus, timeout_hours=timeout_hours)
        usable = self.remaining(platform) - MARGIN * float(self.platforms[platform]["credit_usd"])
        if cost > usable + 1e-9:
            raise BudgetExceeded(
                f"{platform}: {name} could cost up to ${cost:.2f} ({gpus}x {gpu} for {timeout_hours} h) but only "
                f"${max(usable, 0):.2f} is usable (credit ${self.platforms[platform]['credit_usd']}, "
                f"spent ${self.spent(platform):.2f}, {MARGIN:.0%} margin kept)"
            )
        run = {
            "id": uuid.uuid4().hex[:12],
            "platform": platform,
            "name": name,
            "gpu": gpu,
            "gpus": gpus,
            "timeout_hours": timeout_hours,
            "usd": round(cost, 2),
            "status": "reserved",
            "at": time.time(),
        }
        self._append(run)
        return run

    def settle(self, run: dict[str, Any], *, actual_hours: float) -> None:
        rate = self.worst_case(run["platform"], run["gpu"], gpus=run["gpus"], timeout_hours=1.0)
        cost = round(rate * min(actual_hours, run["timeout_hours"]), 2)
        self._append({**run, "usd": cost, "status": "done", "actual_hours": actual_hours, "at": time.time()})

    def _append(self, entry: dict[str, Any]) -> None:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with self.ledger_path.open("a") as fh:
            fh.write(json.dumps(entry) + "\n")
