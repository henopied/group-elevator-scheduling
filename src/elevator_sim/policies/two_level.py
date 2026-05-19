from __future__ import annotations

from dataclasses import dataclass, field

from elevator_sim.models import CarPlan, Scenario, Schedule, SingleCarDispatchProblem
from elevator_sim.policies.base import AssignmentPolicy
from elevator_sim.policies.dispatch import BatchByDirectionDispatcher, Dispatcher


def build_two_level_schedule(
    scenario: Scenario,
    assignments: tuple[int, ...],
    dispatcher: Dispatcher | None = None,
) -> Schedule:
    dispatcher = dispatcher or BatchByDirectionDispatcher()
    if len(assignments) != len(scenario.passengers):
        raise ValueError("assignments must have one car id per passenger")

    car_plans: list[CarPlan] = []
    for car in scenario.initial_cars:
        assigned = tuple(
            p for index, p in enumerate(scenario.passengers) if assignments[index] == car.id
        )
        problem = SingleCarDispatchProblem(
            car=car,
            building=scenario.building,
            passengers=assigned,
        )
        car_plans.append(CarPlan(car_id=car.id, trips=dispatcher.plan(problem)))
    return Schedule(assignments=assignments, car_plans=tuple(car_plans))


@dataclass(frozen=True)
class TwoLevelPolicy:
    assignment_policy: AssignmentPolicy
    dispatcher: Dispatcher = field(default_factory=BatchByDirectionDispatcher)

    @property
    def name(self) -> str:
        return f"{self.assignment_policy.name}+{self.dispatcher.name}"

    def plan(self, scenario: Scenario) -> Schedule:
        assignments = self.assignment_policy.assign(scenario)
        return build_two_level_schedule(scenario, assignments, self.dispatcher)
