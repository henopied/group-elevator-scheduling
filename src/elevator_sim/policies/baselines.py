from __future__ import annotations

from dataclasses import dataclass

from elevator_sim.models import Passenger, Scenario


@dataclass(frozen=True)
class RoundRobinPolicy:
    name: str = "round-robin"

    def assign(self, scenario: Scenario) -> tuple[int, ...]:
        car_count = scenario.building.elevator_count
        assignments = [0 for _ in scenario.passengers]
        for order, (index, _) in enumerate(_arrival_ordered_passengers(scenario)):
            assignments[index] = order % car_count
        return tuple(assignments)


@dataclass(frozen=True)
class StaticZoningPolicy:
    name: str = "static-zoning"

    def assign(self, scenario: Scenario) -> tuple[int, ...]:
        floors = scenario.building.spec.floors
        car_count = scenario.building.elevator_count
        zone_size = max(1, (floors + car_count - 1) // car_count)
        assignments: list[int] = []
        for passenger in scenario.passengers:
            target_floor = max(passenger.origin, passenger.destination)
            assignments.append(min(car_count - 1, target_floor // zone_size))
        return tuple(assignments)


def _arrival_ordered_passengers(scenario: Scenario) -> list[tuple[int, Passenger]]:
    return sorted(
        enumerate(scenario.passengers),
        key=lambda item: (item[1].arrival_time, item[1].id),
    )
