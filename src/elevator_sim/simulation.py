from __future__ import annotations

import time
from dataclasses import dataclass

from elevator_sim.kinematics import TravelTimeTable
from elevator_sim.models import (
    CarState,
    Direction,
    Metrics,
    Passenger,
    PassengerRecord,
    Schedule,
    Scenario,
    SimulationResult,
    Trip,
)


@dataclass(frozen=True)
class SimulationConfig:
    wait_weight: float = 1.0
    transit_weight: float = 1.0


def simulate_schedule(
    scenario: Scenario,
    schedule: Schedule,
    *,
    config: SimulationConfig | None = None,
    policy_name: str = "schedule",
) -> SimulationResult:
    started = time.perf_counter()
    config = config or SimulationConfig()
    passengers = scenario.passengers
    _validate_schedule(scenario, schedule)

    table = TravelTimeTable.from_spec(scenario.building.spec)
    records = {
        passenger.id: PassengerRecord(
            passenger=passenger,
            car_id=schedule.assignments[index],
        )
        for index, passenger in enumerate(passengers)
    }
    plans_by_car = {plan.car_id: plan for plan in schedule.car_plans}
    for car in scenario.initial_cars:
        plan = plans_by_car.get(car.id)
        simulate_car(car, () if plan is None else plan.trips, records, table)

    ordered_records = tuple(records[p.id] for p in passengers)
    metrics = _metrics(ordered_records, config)
    return SimulationResult(
        policy_name=policy_name,
        metrics=metrics,
        records=ordered_records,
        assignments=schedule.assignments,
        elapsed_s=time.perf_counter() - started,
    )


def simulate_car(
    car: CarState,
    trips: tuple[Trip, ...],
    records: dict[int, PassengerRecord],
    table: TravelTimeTable,
) -> None:
    """Populate passenger records by replaying one car's trips from its initial state."""

    spec = table.spec
    now = car.available_at
    floor = car.floor
    onboard: list[Passenger] = []

    for trip in trips:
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
                records[passenger.id].dropoff_time = unload_clock
                onboard.remove(passenger)

            load_clock = unload_clock
            for passenger in pickups:
                load_clock = max(load_clock, passenger.arrival_time)
                load_clock += spec.load_s
                records[passenger.id].pickup_time = load_clock
                onboard.append(passenger)
            if len(onboard) > spec.capacity:
                raise RuntimeError(
                    f"car {car.id} exceeds capacity {spec.capacity} at floor {stop_floor}"
                )

            now = load_clock + spec.door_close_s

        if onboard:
            raise RuntimeError("trip ended with passengers still onboard")


def evaluate_car_trips(
    car: CarState,
    trips: tuple[Trip, ...],
    table: TravelTimeTable,
    *,
    car_id: int | None = None,
    config: SimulationConfig | None = None,
) -> Metrics:
    """Simulate one car plan and return metrics for passengers in those trips."""

    config = config or SimulationConfig()
    record_car_id = car.id if car_id is None else car_id
    passengers = tuple(passenger for trip in trips for passenger in trip.passengers)
    records = {
        passenger.id: PassengerRecord(passenger=passenger, car_id=record_car_id)
        for passenger in passengers
    }
    simulate_car(car, trips, records, table)
    return _metrics(tuple(records[passenger.id] for passenger in passengers), config)


def _validate_schedule(scenario: Scenario, schedule: Schedule) -> None:
    passengers = scenario.passengers
    if len(schedule.assignments) != len(passengers):
        raise ValueError("schedule assignments must have one car id per passenger")

    car_ids = {car.id for car in scenario.initial_cars}
    assignment_by_passenger = {
        passenger.id: schedule.assignments[index] for index, passenger in enumerate(passengers)
    }
    unknown_car_ids = set(schedule.assignments) - car_ids
    if unknown_car_ids:
        raise ValueError(f"schedule assigns passengers to unknown cars: {sorted(unknown_car_ids)}")

    planned_by_passenger: dict[int, int] = {}
    planned_cars: set[int] = set()
    for plan in schedule.car_plans:
        if plan.car_id not in car_ids:
            raise ValueError(f"schedule contains unknown car plan: {plan.car_id}")
        if plan.car_id in planned_cars:
            raise ValueError(f"schedule contains duplicate car plan: {plan.car_id}")
        planned_cars.add(plan.car_id)
        for trip in plan.trips:
            if not trip.passengers:
                raise ValueError("schedule contains an empty trip")
            for passenger in trip.passengers:
                if passenger.id not in assignment_by_passenger:
                    raise ValueError(f"schedule includes unknown passenger: {passenger.id}")
                if passenger.direction is not trip.direction:
                    raise ValueError(
                        f"passenger {passenger.id} direction does not match trip direction"
                    )
                if assignment_by_passenger[passenger.id] != plan.car_id:
                    raise ValueError(
                        f"passenger {passenger.id} appears in car {plan.car_id}, "
                        f"but assignment says car {assignment_by_passenger[passenger.id]}"
                    )
                if passenger.id in planned_by_passenger:
                    raise ValueError(f"passenger {passenger.id} appears in multiple trips")
                planned_by_passenger[passenger.id] = plan.car_id

    missing = set(assignment_by_passenger) - set(planned_by_passenger)
    if missing:
        raise ValueError(f"schedule omits passengers: {sorted(missing)}")


def _trip_stops(trip: Trip) -> tuple[int, ...]:
    floors = {p.origin for p in trip.passengers} | {p.destination for p in trip.passengers}
    reverse = trip.direction is Direction.DOWN
    return tuple(sorted(floors, reverse=reverse))


def _metrics(records: tuple[PassengerRecord, ...], config: SimulationConfig) -> Metrics:
    if not records:
        return Metrics(0, 0.0, 0.0, 0.0, 0.0, 0.0)
    wait = sum(record.wait_time for record in records)
    transit = sum(record.transit_time for record in records)
    service = sum(record.service_time for record in records)
    makespan = max(record.dropoff_time or 0.0 for record in records)
    count = len(records)
    objective = (config.wait_weight * wait + config.transit_weight * transit) / count
    return Metrics(
        passenger_count=count,
        average_wait_s=wait / count,
        average_transit_s=transit / count,
        average_service_s=service / count,
        makespan_s=makespan,
        objective=objective,
    )
