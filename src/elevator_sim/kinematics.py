from __future__ import annotations

from dataclasses import dataclass

from elevator_sim.models import ElevatorSpec


def trapezoidal_travel_time(distance_m: float, speed_mps: float, acceleration_mps2: float) -> float:
    """Return point-to-point travel time for a symmetric trapezoidal velocity profile."""
    if distance_m < 0:
        raise ValueError("distance must be nonnegative")
    if speed_mps <= 0 or acceleration_mps2 <= 0:
        raise ValueError("speed and acceleration must be positive")
    if distance_m == 0:
        return 0.0

    accel_time = speed_mps / acceleration_mps2
    accel_distance = 0.5 * acceleration_mps2 * accel_time * accel_time
    if 2.0 * accel_distance >= distance_m:
        return 2.0 * (distance_m / acceleration_mps2) ** 0.5

    cruise_distance = distance_m - 2.0 * accel_distance
    return 2.0 * accel_time + cruise_distance / speed_mps


@dataclass(frozen=True)
class TravelTimeTable:
    spec: ElevatorSpec
    seconds: tuple[tuple[float, ...], ...]

    @classmethod
    def from_spec(cls, spec: ElevatorSpec) -> "TravelTimeTable":
        rows: list[tuple[float, ...]] = []
        for origin in range(spec.floors):
            row: list[float] = []
            for destination in range(spec.floors):
                floors = abs(destination - origin)
                distance = floors * spec.floor_height_m
                row.append(
                    trapezoidal_travel_time(
                        distance,
                        speed_mps=spec.rated_speed_mps,
                        acceleration_mps2=spec.acceleration_mps2,
                    )
                )
            rows.append(tuple(row))
        return cls(spec=spec, seconds=tuple(rows))

    def between(self, origin: int, destination: int) -> float:
        return self.seconds[origin][destination]
