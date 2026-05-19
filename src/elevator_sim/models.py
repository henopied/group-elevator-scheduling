from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Direction(Enum):
    DOWN = -1
    UP = 1

    @classmethod
    def from_floors(cls, origin: int, destination: int) -> "Direction":
        if destination == origin:
            raise ValueError("origin and destination must differ")
        return cls.UP if destination > origin else cls.DOWN


@dataclass(frozen=True)
class Passenger:
    id: int
    arrival_time: float
    origin: int
    destination: int

    @property
    def direction(self) -> Direction:
        return Direction.from_floors(self.origin, self.destination)


@dataclass(frozen=True)
class ElevatorSpec:
    floors: int = 10
    floor_height_m: float = 3.5
    rated_speed_mps: float = 2.5
    acceleration_mps2: float = 0.7
    capacity: int = 16
    door_open_s: float = 1.5
    door_close_s: float = 2.5
    dwell_s: float = 3.0
    load_s: float = 2.0
    unload_s: float = 1.5


@dataclass(frozen=True)
class Building:
    spec: ElevatorSpec = field(default_factory=ElevatorSpec)
    elevator_count: int = 2
    lobby_floor: int = 0


@dataclass(frozen=True)
class CarState:
    id: int
    floor: int = 0
    available_at: float = 0.0


@dataclass(frozen=True)
class Scenario:
    building: Building
    passengers: tuple[Passenger, ...]
    initial_cars: tuple[CarState, ...]
    name: str = "scenario"


@dataclass(frozen=True)
class Trip:
    direction: Direction
    passengers: tuple[Passenger, ...]


@dataclass(frozen=True)
class CarPlan:
    car_id: int
    trips: tuple[Trip, ...]


@dataclass(frozen=True)
class Schedule:
    assignments: tuple[int, ...]
    car_plans: tuple[CarPlan, ...]


@dataclass(frozen=True)
class SingleCarDispatchProblem:
    car: CarState
    building: Building
    passengers: tuple[Passenger, ...]


@dataclass
class PassengerRecord:
    passenger: Passenger
    car_id: int
    pickup_time: float | None = None
    dropoff_time: float | None = None

    @property
    def wait_time(self) -> float:
        if self.pickup_time is None:
            raise ValueError("passenger was not picked up")
        return self.pickup_time - self.passenger.arrival_time

    @property
    def transit_time(self) -> float:
        if self.pickup_time is None or self.dropoff_time is None:
            raise ValueError("passenger was not completed")
        return self.dropoff_time - self.pickup_time

    @property
    def service_time(self) -> float:
        if self.dropoff_time is None:
            raise ValueError("passenger was not completed")
        return self.dropoff_time - self.passenger.arrival_time


@dataclass(frozen=True)
class Metrics:
    passenger_count: int
    average_wait_s: float
    average_transit_s: float
    average_service_s: float
    makespan_s: float
    objective: float


@dataclass(frozen=True)
class SimulationResult:
    policy_name: str
    metrics: Metrics
    records: tuple[PassengerRecord, ...]
    assignments: tuple[int, ...]
    elapsed_s: float
