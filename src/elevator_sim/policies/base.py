from __future__ import annotations

from typing import Protocol

from elevator_sim.models import Scenario, Schedule


class SchedulePolicy(Protocol):
    name: str

    def plan(self, scenario: Scenario) -> Schedule:
        """Return complete per-car trips for the snapshot."""


class AssignmentPolicy(Protocol):
    name: str

    def assign(self, scenario: Scenario) -> tuple[int, ...]:
        """Return one car id per passenger, ordered like scenario.passengers."""
