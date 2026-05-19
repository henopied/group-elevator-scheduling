from __future__ import annotations

from dataclasses import dataclass, field

from elevator_sim.models import Scenario, Schedule
from elevator_sim.policies.dispatch import BatchByDirectionDispatcher, Dispatcher
from elevator_sim.policies.two_level import build_two_level_schedule
from elevator_sim.simulation import SimulationConfig, simulate_schedule


@dataclass(frozen=True)
class GreedySimulatedAssignmentPolicy:
    """Assign each passenger by simulating candidate partial schedules."""

    dispatcher: Dispatcher = field(default_factory=BatchByDirectionDispatcher)
    config: SimulationConfig = field(default_factory=SimulationConfig)

    @property
    def name(self) -> str:
        return f"greedy-simulated-assignment+{self.dispatcher.name}"

    def plan(self, scenario: Scenario) -> Schedule:
        ordered = sorted(
            enumerate(scenario.passengers),
            key=lambda item: (item[1].arrival_time, item[1].id),
        )
        assignments = [0 for _ in scenario.passengers]
        assigned_indices: list[int] = []

        for index, _ in ordered:
            best_car_id: int | None = None
            best_objective = float("inf")
            for car in scenario.initial_cars:
                candidate_indices = assigned_indices + [index]
                partial_scenario = _partial_scenario(scenario, candidate_indices)
                partial_assignments = tuple(
                    assignments[passenger_index] if passenger_index != index else car.id
                    for passenger_index in candidate_indices
                )
                schedule = build_two_level_schedule(
                    partial_scenario,
                    partial_assignments,
                    self.dispatcher,
                )
                result = simulate_schedule(
                    partial_scenario,
                    schedule,
                    config=self.config,
                    policy_name=self.name,
                )
                if result.metrics.objective < best_objective:
                    best_objective = result.metrics.objective
                    best_car_id = car.id

            if best_car_id is None:
                raise RuntimeError("failed to assign passenger")
            assignments[index] = best_car_id
            assigned_indices.append(index)

        return build_two_level_schedule(scenario, tuple(assignments), self.dispatcher)


def _partial_scenario(scenario: Scenario, passenger_indices: list[int]) -> Scenario:
    return Scenario(
        building=scenario.building,
        passengers=tuple(scenario.passengers[index] for index in passenger_indices),
        initial_cars=scenario.initial_cars,
        name=f"{scenario.name}-partial-{len(passenger_indices)}",
    )
