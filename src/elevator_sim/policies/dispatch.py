from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from elevator_sim.models import Direction, Passenger, SingleCarDispatchProblem, Trip


class Dispatcher(Protocol):
    name: str

    def plan(self, problem: SingleCarDispatchProblem) -> tuple[Trip, ...]:
        """Return nonempty same-direction trips for passengers assigned to one car."""


@dataclass(frozen=True)
class OnePassengerPerTripDispatcher:
    name: str = "one-passenger-trips"

    def plan(self, problem: SingleCarDispatchProblem) -> tuple[Trip, ...]:
        return tuple(
            Trip(p.direction, (p,)) for p in sorted(problem.passengers, key=_passenger_order)
        )


@dataclass(frozen=True)
class BatchByDirectionDispatcher:
    """Small trip heuristic: group near-arrival passengers moving in the same direction."""

    grouping_window_s: float = 25.0
    name: str = "batch-by-direction"

    def plan(self, problem: SingleCarDispatchProblem) -> tuple[Trip, ...]:
        remaining = list(sorted(problem.passengers, key=_passenger_order))
        capacity = problem.building.spec.capacity
        trips: list[Trip] = []
        while remaining:
            seed = remaining[0]
            latest = seed.arrival_time + self.grouping_window_s
            batch: list[Passenger] = []
            for passenger in (
                p
                for p in remaining
                if p.direction is seed.direction and p.arrival_time <= latest
            ):
                candidate = Trip(
                    seed.direction,
                    tuple(sorted((*batch, passenger), key=_trip_order(seed.direction))),
                )
                if is_capacity_feasible(candidate, capacity):
                    batch.append(passenger)
            batch_ids = {p.id for p in batch}
            remaining = [p for p in remaining if p.id not in batch_ids]
            trips.append(Trip(seed.direction, tuple(sorted(batch, key=_trip_order(seed.direction)))))
        return tuple(trips)


def _passenger_order(passenger: Passenger) -> tuple[float, int]:
    return (passenger.arrival_time, passenger.id)


def _trip_order(direction: Direction):
    if direction is Direction.UP:
        return lambda passenger: (passenger.origin, passenger.arrival_time, passenger.id)
    return lambda passenger: (-passenger.origin, passenger.arrival_time, passenger.id)


def is_capacity_feasible(trip: Trip, capacity: int) -> bool:
    onboard: set[int] = set()
    reverse = trip.direction is Direction.DOWN
    stops = sorted(
        {p.origin for p in trip.passengers} | {p.destination for p in trip.passengers},
        reverse=reverse,
    )
    passengers_by_id = {passenger.id: passenger for passenger in trip.passengers}
    for stop in stops:
        for passenger_id in tuple(onboard):
            if passengers_by_id[passenger_id].destination == stop:
                onboard.remove(passenger_id)
        for passenger in trip.passengers:
            if passenger.origin == stop:
                onboard.add(passenger.id)
        if len(onboard) > capacity:
            return False
    return True
