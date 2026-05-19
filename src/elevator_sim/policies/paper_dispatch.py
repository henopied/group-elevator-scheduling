from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

from elevator_sim.kinematics import TravelTimeTable
from elevator_sim.models import (
    CarState,
    Direction,
    ElevatorSpec,
    Passenger,
    SingleCarDispatchProblem,
    Trip,
)
from elevator_sim.policies.dispatch import is_capacity_feasible


@dataclass(frozen=True)
class PaperTripHeuristicDispatcher:
    """Paper-style low-level passenger-to-trip heuristic.

    The paper's exact low-level scoring rule points to an unpublished internal
    report, so this is a pragmatic approximation of the described tradeoff:
    serve a useful next trip without imposing too much extra waiting on the
    passengers left behind.
    """

    max_candidate_size: int | None = None
    max_candidates: int = 64
    name: str = "paper-style-trip-heuristic"

    def plan(self, problem: SingleCarDispatchProblem) -> tuple[Trip, ...]:
        remaining = list(sorted(problem.passengers, key=_passenger_order))
        trips: list[Trip] = []
        table = TravelTimeTable.from_spec(problem.building.spec)
        floor = problem.car.floor
        now = problem.car.available_at

        while remaining:
            remaining_tuple = tuple(remaining)
            best_trip: Trip | None = None
            best_estimate: _TripEstimate | None = None
            best_key: tuple[float, int] | None = None

            for trip in self._candidate_trips(remaining_tuple, problem.building.spec):
                estimate = _estimate_trip(trip, floor, now, table)
                key = (
                    self._score_candidate(
                        trip=trip,
                        estimate=estimate,
                        remaining=remaining_tuple,
                    ),
                    -len(trip.passengers),
                )
                if best_key is None or key < best_key:
                    best_key = key
                    best_trip = trip
                    best_estimate = estimate

            if best_trip is None or best_estimate is None:
                raise RuntimeError("paper dispatcher failed to generate a candidate trip")

            best_ids = {passenger.id for passenger in best_trip.passengers}
            trips.append(best_trip)
            floor = best_estimate.end_floor
            now = best_estimate.end_time
            remaining = [passenger for passenger in remaining if passenger.id not in best_ids]
        return tuple(trips)

    def _candidate_trips(
        self,
        remaining: tuple[Passenger, ...],
        spec: ElevatorSpec,
    ) -> tuple[Trip, ...]:
        if not remaining:
            return ()

        candidates: list[Trip] = []
        seen: set[tuple[int, ...]] = set()
        seed = remaining[0]
        same_direction = tuple(
            passenger for passenger in remaining[1:] if passenger.direction is seed.direction
        )
        candidate_size_limit = (
            spec.capacity if self.max_candidate_size is None else self.max_candidate_size
        )
        max_extras = min(max(0, candidate_size_limit - 1), len(same_direction))

        for size in range(1, max_extras + 2):
            self._append_candidate(candidates, seen, seed, same_direction[: size - 1], spec)
            if len(candidates) >= self.max_candidates:
                return tuple(candidates)

        for extras in _origin_band_groups(seed, same_direction):
            self._append_candidate(candidates, seen, seed, extras, spec)
            if len(candidates) >= self.max_candidates:
                return tuple(candidates)

        for extra_count in range(max_extras + 1):
            for extras in combinations(same_direction, extra_count):
                self._append_candidate(candidates, seen, seed, extras, spec)
                if len(candidates) >= self.max_candidates:
                    return tuple(candidates)
        return tuple(candidates)

    def _append_candidate(
        self,
        candidates: list[Trip],
        seen: set[tuple[int, ...]],
        seed: Passenger,
        extras: tuple[Passenger, ...],
        spec: ElevatorSpec,
    ) -> None:
        trip = Trip(seed.direction, tuple(sorted((seed, *extras), key=_trip_order(seed.direction))))
        key = tuple(passenger.id for passenger in trip.passengers)
        if key not in seen and is_capacity_feasible(trip, spec.capacity):
            seen.add(key)
            candidates.append(trip)

    def _score_candidate(
        self,
        *,
        trip: Trip,
        estimate: _TripEstimate,
        remaining: tuple[Passenger, ...],
    ) -> float:
        candidate_ids = {passenger.id for passenger in trip.passengers}
        deferred_delay = sum(
            max(0.0, estimate.end_time - passenger.arrival_time)
            for passenger in remaining
            if passenger.id not in candidate_ids
        )
        return (estimate.service_sum + deferred_delay) / len(trip.passengers)


def _passenger_order(passenger: Passenger) -> tuple[float, int]:
    return (passenger.arrival_time, passenger.id)


def _trip_order(direction: Direction):
    if direction is Direction.UP:
        return lambda passenger: (passenger.origin, passenger.arrival_time, passenger.id)
    return lambda passenger: (-passenger.origin, passenger.arrival_time, passenger.id)


def _origin_band_groups(
    seed: Passenger,
    same_direction: tuple[Passenger, ...],
) -> tuple[tuple[Passenger, ...], ...]:
    floors = sorted(
        {passenger.origin for passenger in (seed, *same_direction)},
        reverse=seed.direction is Direction.DOWN,
    )
    groups: list[tuple[Passenger, ...]] = []

    for floor in floors:
        if seed.direction is Direction.DOWN:
            groups.append(tuple(p for p in same_direction if p.origin >= floor))
        else:
            groups.append(tuple(p for p in same_direction if p.origin <= floor))

    for first in floors:
        for second in floors:
            low = min(first, second)
            high = max(first, second)
            groups.append(tuple(p for p in same_direction if low <= p.origin <= high))
    return tuple(groups)


def estimate_trip_sequence_service(
    car: CarState,
    trips: tuple[Trip, ...],
    table: TravelTimeTable,
) -> float:
    """Return total passenger service time for one planned car trip sequence."""

    floor = car.floor
    now = car.available_at
    service_sum = 0.0

    for trip in trips:
        estimate = _estimate_trip(trip, floor, now, table)
        floor = estimate.end_floor
        now = estimate.end_time
        service_sum += estimate.service_sum
    return service_sum


@dataclass(frozen=True)
class _TripEstimate:
    end_floor: int
    end_time: float
    service_sum: float


def _estimate_trip(
    trip: Trip,
    start_floor: int,
    start_time: float,
    table: TravelTimeTable,
) -> _TripEstimate:
    spec = table.spec
    now = start_time
    floor = start_floor
    onboard: list[Passenger] = []
    service_sum = 0.0

    for stop_floor in _trip_stops(trip):
        now += table.between(floor, stop_floor)
        floor = stop_floor

        dropoffs = [p for p in onboard if p.destination == stop_floor]
        pickups = sorted(
            (p for p in trip.passengers if p.origin == stop_floor),
            key=lambda passenger: (passenger.arrival_time, passenger.id),
        )
        if not dropoffs and not pickups:
            continue

        now += spec.door_open_s

        unload_clock = now
        for passenger in dropoffs:
            unload_clock += spec.unload_s
            service_sum += unload_clock - passenger.arrival_time
            onboard.remove(passenger)

        load_clock = unload_clock
        for passenger in pickups:
            load_clock = max(load_clock, passenger.arrival_time)
            load_clock += spec.load_s
            onboard.append(passenger)
        if len(onboard) > spec.capacity:
            raise RuntimeError(
                f"trip estimate exceeds capacity {spec.capacity} at floor {stop_floor}"
            )

        now = load_clock + spec.door_close_s

    if onboard:
        raise RuntimeError("trip estimate ended with passengers still onboard")
    return _TripEstimate(end_floor=floor, end_time=now, service_sum=service_sum)


def _trip_stops(trip: Trip) -> tuple[int, ...]:
    floors = {p.origin for p in trip.passengers} | {p.destination for p in trip.passengers}
    reverse = trip.direction is Direction.DOWN
    return tuple(sorted(floors, reverse=reverse))
