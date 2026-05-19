from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

from elevator_sim.models import Scenario, Schedule
from elevator_sim.policies.dispatch import BatchByDirectionDispatcher, Dispatcher
from elevator_sim.policies.two_level import build_two_level_schedule
from elevator_sim.simulation import SimulationConfig, simulate_schedule


DEFAULT_EXACT_MAX_ASSIGNMENTS = 65_536


@dataclass(frozen=True)
class ExhaustiveAssignmentPolicy:
    """Exact high-level search for small snapshots with a fixed low-level dispatcher."""

    max_assignments: int = DEFAULT_EXACT_MAX_ASSIGNMENTS
    dispatcher: Dispatcher = field(default_factory=BatchByDirectionDispatcher)
    config: SimulationConfig = field(default_factory=SimulationConfig)

    @property
    def name(self) -> str:
        return f"exhaustive-assignment+{self.dispatcher.name}"

    def plan(self, scenario: Scenario) -> Schedule:
        passenger_count = len(scenario.passengers)
        car_ids = tuple(car.id for car in scenario.initial_cars)
        assignment_count = len(car_ids) ** passenger_count
        if assignment_count > self.max_assignments:
            raise ValueError(
                f"{self.name} would evaluate {assignment_count} assignments; "
                f"limit is {self.max_assignments}"
            )

        best_schedule: Schedule | None = None
        best_objective = float("inf")
        for assignment in product(car_ids, repeat=passenger_count):
            schedule = build_two_level_schedule(scenario, tuple(assignment), self.dispatcher)
            result = simulate_schedule(
                scenario,
                schedule,
                config=self.config,
                policy_name=self.name,
            )
            if result.metrics.objective < best_objective:
                best_objective = result.metrics.objective
                best_schedule = schedule
        if best_schedule is None:
            return build_two_level_schedule(scenario, (), self.dispatcher)
        return best_schedule
