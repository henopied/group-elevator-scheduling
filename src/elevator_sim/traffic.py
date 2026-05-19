from __future__ import annotations

import random
from enum import Enum

from elevator_sim.models import Building, CarState, Passenger, Scenario


class TrafficPattern(Enum):
    UP_PEAK = "up-peak"
    DOWN_PEAK = "down-peak"
    INTERFLOOR = "interfloor"
    DECOY_BURST = "decoy-burst"


def generate_passengers(
    *,
    pattern: TrafficPattern,
    count: int,
    time_window_s: float,
    floors: int,
    seed: int,
    lobby_floor: int = 0,
    elevator_count: int = 2,
) -> tuple[Passenger, ...]:
    """Generate fixed-size single-window benchmark traffic."""
    if count < 0:
        raise ValueError("count must be nonnegative")
    if time_window_s < 0.0:
        raise ValueError("time_window_s must be nonnegative")
    if floors < 10:
        raise ValueError("paper benchmark generators expect at least ten floors")
    if pattern is TrafficPattern.DECOY_BURST:
        return _generate_decoy_burst_passengers(
            count=count,
            time_window_s=time_window_s,
            floors=floors,
            seed=seed,
            lobby_floor=lobby_floor,
            elevator_count=elevator_count,
        )

    rng = random.Random(seed)
    arrivals = sorted(rng.uniform(0.0, time_window_s) for _ in range(count))

    passengers: list[Passenger] = []
    for passenger_id, arrival_time in enumerate(arrivals):
        if pattern is TrafficPattern.UP_PEAK:
            origin = lobby_floor
            destination = rng.randrange(4, 10)
        elif pattern is TrafficPattern.DOWN_PEAK:
            origin = rng.randrange(4, 10)
            destination = lobby_floor
        elif pattern is TrafficPattern.INTERFLOOR:
            origin = rng.randrange(1, 7)
            destination = rng.randrange(4, 10)
            while destination == origin:
                destination = rng.randrange(4, 10)
        else:
            raise ValueError(f"unsupported pattern: {pattern}")
        passengers.append(Passenger(passenger_id, arrival_time, origin, destination))
    return tuple(passengers)


def _generate_decoy_burst_passengers(
    *,
    count: int,
    time_window_s: float,
    floors: int,
    seed: int,
    lobby_floor: int,
    elevator_count: int,
) -> tuple[Passenger, ...]:
    """Generate a synthetic full-information stress case for greedy assignment.

    A few early upper-floor down passengers tempt arrival-order greedy policies
    to occupy every car. A dense lobby-up burst arrives shortly after; policies
    using future information can keep more capacity available for that burst.
    """

    if elevator_count <= 0:
        raise ValueError("elevator_count must be positive")

    decoy_count = min(elevator_count, max(1, count // 6))
    burst_count = count - decoy_count
    if burst_count <= 0:
        decoy_count = count

    passengers: list[Passenger] = []
    upper_floors = tuple(range(floors - 1, max(lobby_floor, floors - 7), -1))
    burst_destinations = tuple(range(max(lobby_floor + 1, floors // 2), floors))

    for passenger_id in range(decoy_count):
        origin = upper_floors[passenger_id % len(upper_floors)]
        passengers.append(
            Passenger(
                id=passenger_id,
                arrival_time=0.2 * passenger_id,
                origin=origin,
                destination=lobby_floor,
            )
        )

    burst_start = min(5.0, 0.15 * time_window_s)
    destination_offset = seed % len(burst_destinations)
    for burst_index in range(burst_count):
        destination = burst_destinations[
            (burst_index + destination_offset) % len(burst_destinations)
        ]
        passengers.append(
            Passenger(
                id=decoy_count + burst_index,
                arrival_time=burst_start + 0.05 * burst_index,
                origin=lobby_floor,
                destination=destination,
            )
        )

    return tuple(passengers)


def generated_scenario(
    *,
    pattern: TrafficPattern,
    passenger_count: int,
    time_window_s: float,
    elevator_count: int,
    seed: int,
    floors: int = 10,
) -> Scenario:
    building = Building(elevator_count=elevator_count)
    passengers = generate_passengers(
        pattern=pattern,
        time_window_s=time_window_s,
        floors=floors,
        seed=seed,
        count=passenger_count,
        lobby_floor=building.lobby_floor,
        elevator_count=elevator_count,
    )
    cars = tuple(CarState(id=i, floor=building.lobby_floor) for i in range(elevator_count))
    return Scenario(
        building=building,
        passengers=passengers,
        initial_cars=cars,
        name=f"{pattern.value}-{passenger_count}-pax-{time_window_s:g}s-seed-{seed}",
    )
