from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
from threading import Lock
from typing import Any


class InferenceTelemetry:
    """Thread-safe in-memory inference telemetry and simple data-drift monitor."""

    def __init__(self, maxlen: int = 200):
        self._lock = Lock()
        self._events: deque[dict[str, Any]] = deque(maxlen=maxlen)
        self._counts: dict[str, int] = {"insurance": 0, "student": 0, "phishing": 0}
        self._latencies: dict[str, list[float]] = {"insurance": [], "student": [], "phishing": []}
        self._alerts: int = 0

    def record(self, domain: str, latency_ms: float, verdict: str, flagged: bool = False) -> None:
        with self._lock:
            self._counts[domain] = self._counts.get(domain, 0) + 1
            lat_list = self._latencies.setdefault(domain, [])
            lat_list.append(round(latency_ms, 2))
            if len(lat_list) > 100:
                del lat_list[0]
            if flagged:
                self._alerts += 1
            self._events.appendleft({
                "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "domain": domain,
                "latency_ms": round(latency_ms, 2),
                "verdict": verdict,
                "flagged": flagged,
            })

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            avg_lat = {
                k: round(sum(v) / len(v), 2) if v else 0.0
                for k, v in self._latencies.items()
            }
            return {
                "total_requests": sum(self._counts.values()),
                "requests_by_domain": dict(self._counts),
                "avg_latency_ms": avg_lat,
                "high_risk_alerts": self._alerts,
                "recent_events": list(self._events)[:20],
            }


telemetry = InferenceTelemetry()
