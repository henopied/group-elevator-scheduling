from __future__ import annotations

from dataclasses import dataclass, field
from random import Random

from elevator_sim.kinematics import TravelTimeTable
from elevator_sim.models import CarPlan, Scenario, Schedule, SingleCarDispatchProblem, Trip
from elevator_sim.policies.dispatch import Dispatcher
from elevator_sim.policies.paper_dispatch import (
    PaperTripHeuristicDispatcher,
    estimate_trip_sequence_service,
)


Assignment = tuple[int, ...]
CarSubsetKey = tuple[int, tuple[int, ...]]
Fitness = float


@dataclass(frozen=True)
class CarDispatchEstimate:
    service_sum: float
    trips: tuple[Trip, ...]


@dataclass(frozen=True)
class ScoredAssignment:
    assignment: Assignment
    fitness: Fitness


@dataclass
class AssignmentFitnessEvaluator:
    """Scenario-scoped helper for cheap high-level assignment fitness calls.

    A chromosome assigns each passenger index to a car id. The expensive part of
    scoring that chromosome is low-level dispatching for each car's assigned
    passenger subset, so those per-car subset costs are cached across calls.
    """

    scenario: Scenario
    dispatcher: Dispatcher = field(default_factory=PaperTripHeuristicDispatcher)

    def __post_init__(self) -> None:
        self._cars_by_id = {car.id: car for car in self.scenario.initial_cars}
        if len(self._cars_by_id) != len(self.scenario.initial_cars):
            raise ValueError("scenario contains duplicate car ids")
        self._car_ids = tuple(self._cars_by_id)
        self._table = TravelTimeTable.from_spec(self.scenario.building.spec)
        self._assignment_cache: dict[Assignment, float] = {}
        self._car_cache: dict[CarSubsetKey, CarDispatchEstimate] = {}

    def evaluate(self, assignment: Assignment) -> float:
        """Return estimated average service time for an assignment."""

        if assignment in self._assignment_cache:
            return self._assignment_cache[assignment]

        groups = self._groups_for_assignment(assignment)
        if not self.scenario.passengers:
            objective = 0.0
        else:
            service_sum = sum(
                self.car_estimate(car_id, groups[car_id]).service_sum
                for car_id in self._car_ids
            )
            objective = service_sum / len(self.scenario.passengers)

        self._assignment_cache[assignment] = objective
        return objective

    def build_schedule(self, assignment: Assignment) -> Schedule:
        """Materialize a schedule for a previously or newly evaluated assignment."""

        groups = self._groups_for_assignment(assignment)
        car_plans = tuple(
            CarPlan(
                car_id=car_id,
                trips=self.car_estimate(car_id, groups[car_id]).trips,
            )
            for car_id in self._car_ids
        )
        return Schedule(assignments=assignment, car_plans=car_plans)

    def car_estimate(
        self,
        car_id: int,
        passenger_indices: tuple[int, ...],
    ) -> CarDispatchEstimate:
        if car_id not in self._cars_by_id:
            raise ValueError(f"unknown car id: {car_id}")

        key = (car_id, passenger_indices)
        if key not in self._car_cache:
            car = self._cars_by_id[car_id]
            passengers = tuple(
                self.scenario.passengers[index] for index in passenger_indices
            )
            if passengers:
                problem = SingleCarDispatchProblem(
                    car=car,
                    building=self.scenario.building,
                    passengers=passengers,
                )
                trips = self.dispatcher.plan(problem)
                service_sum = estimate_trip_sequence_service(car, trips, self._table)
            else:
                trips = ()
                service_sum = 0.0
            self._car_cache[key] = CarDispatchEstimate(service_sum=service_sum, trips=trips)
        return self._car_cache[key]

    def _groups_for_assignment(self, assignment: Assignment) -> dict[int, tuple[int, ...]]:
        if len(assignment) != len(self.scenario.passengers):
            raise ValueError("assignment must have one car id per passenger")

        groups = {car_id: [] for car_id in self._car_ids}
        for passenger_index, car_id in enumerate(assignment):
            if car_id not in groups:
                raise ValueError(f"assignment contains unknown car id: {car_id}")
            groups[car_id].append(passenger_index)
        return {car_id: tuple(indices) for car_id, indices in groups.items()}


@dataclass(frozen=True)
class PaperHighLevelAssignmentPolicy:
    """Paper-style GA module for high-level passenger-to-car assignment.

    This is the genetic algorithm component described in Section IV-C.2.2.1,
    not the full nested-partitions outer loop. The paper does not specify the
    exact selection rule, so parent selection uses a small tournament.
    """

    fitness_dispatcher: Dispatcher = field(default_factory=PaperTripHeuristicDispatcher)
    population_size: int = 5
    generations: int = 10
    crossover_rate: float = 0.6
    mutation_rate: float = 0.7
    tournament_size: int = 3
    include_greedy_seed: bool = True
    seed: int = 0
    name: str = "paper-ga-assignment"

    def assign(self, scenario: Scenario) -> Assignment:
        if not scenario.passengers:
            return ()
        self._validate_parameters(scenario)

        rng = Random(self.seed)
        evaluator = AssignmentFitnessEvaluator(
            scenario,
            dispatcher=self.fitness_dispatcher,
        )
        population = self._initial_population(scenario, rng)
        best = self._best_assignment(population, evaluator)

        for _generation in range(self.generations):
            scored = self._score_population(population, evaluator)
            children = self._make_children(
                scored_population=scored,
                scenario=scenario,
                rng=rng,
            )
            population = _select_best_assignments(
                (*population, *children),
                evaluator,
                self.population_size,
            )
            best = min(
                best,
                self._best_assignment(population, evaluator),
                key=lambda item: item.fitness,
            )

        return best.assignment

    def _initial_population(
        self,
        scenario: Scenario,
        rng: Random,
    ) -> tuple[Assignment, ...]:
        """Create deterministic seeds and random feasible assignments."""

        population = list(
            _seed_assignments(
                scenario,
                dispatcher=self.fitness_dispatcher,
                include_greedy=self.include_greedy_seed,
            )
        )
        while len(population) < self.population_size:
            population.append(_random_balanced_assignment(scenario, rng))
        return tuple(population[: self.population_size])

    def _score_population(
        self,
        population: tuple[Assignment, ...],
        evaluator: AssignmentFitnessEvaluator,
    ) -> tuple[ScoredAssignment, ...]:
        return tuple(
            ScoredAssignment(
                assignment=assignment,
                fitness=evaluator.evaluate(assignment),
            )
            for assignment in population
        )

    def _best_assignment(
        self,
        population: tuple[Assignment, ...],
        evaluator: AssignmentFitnessEvaluator,
    ) -> ScoredAssignment:
        scored = self._score_population(population, evaluator)
        if not scored:
            raise ValueError("population must not be empty")
        return min(scored, key=lambda item: item.fitness)

    def _select_parents(
        self,
        scored_population: tuple[ScoredAssignment, ...],
        rng: Random,
    ) -> tuple[Assignment, Assignment]:
        """Pick parents with tournament selection.

        The paper says only to select based on fitness; tournament selection is
        the local implementation choice for that underspecified step.
        """

        return (
            self._tournament_winner(scored_population, rng),
            self._tournament_winner(scored_population, rng),
        )

    def _crossover(
        self,
        parent_a: Assignment,
        parent_b: Assignment,
        rng: Random,
    ) -> Assignment:
        """Apply the paper's standard single-point crossover operator."""

        if len(parent_a) != len(parent_b):
            raise ValueError("parents must have the same length")
        if len(parent_a) <= 1 or rng.random() >= self.crossover_rate:
            return parent_a if rng.random() < 0.5 else parent_b

        split = rng.randrange(1, len(parent_a))
        return parent_a[:split] + parent_b[split:]

    def _mutate(
        self,
        assignment: Assignment,
        scenario: Scenario,
        rng: Random,
    ) -> Assignment:
        """Apply one of the paper's two mutation operators."""

        if rng.random() >= self.mutation_rate:
            return assignment

        if rng.random() < 0.5:
            return _change_one_passenger_car(assignment, scenario, rng)
        return _swap_two_passenger_cars(assignment, rng)

    def _make_children(
        self,
        *,
        scored_population: tuple[ScoredAssignment, ...],
        scenario: Scenario,
        rng: Random,
    ) -> tuple[Assignment, ...]:
        """Produce candidate assignments for the paper's expand/select step."""

        children: list[Assignment] = []

        while len(children) < self.population_size:
            parent_a, parent_b = self._select_parents(scored_population, rng)
            child = self._crossover(parent_a, parent_b, rng)
            children.append(self._mutate(child, scenario, rng))
        return tuple(children)

    def _tournament_winner(
        self,
        scored_population: tuple[ScoredAssignment, ...],
        rng: Random,
    ) -> Assignment:
        if not scored_population:
            raise ValueError("population must not be empty")

        tournament = tuple(
            rng.choice(scored_population)
            for _ in range(self.tournament_size)
        )
        return min(tournament, key=lambda item: item.fitness).assignment

    def _validate_parameters(self, scenario: Scenario) -> None:
        if not scenario.initial_cars:
            raise ValueError("scenario must contain at least one car")
        if self.population_size <= 0:
            raise ValueError("population_size must be positive")
        if self.generations < 0:
            raise ValueError("generations must be nonnegative")
        if not 0.0 <= self.crossover_rate <= 1.0:
            raise ValueError("crossover_rate must be between 0 and 1")
        if not 0.0 <= self.mutation_rate <= 1.0:
            raise ValueError("mutation_rate must be between 0 and 1")
        if self.tournament_size <= 0:
            raise ValueError("tournament_size must be positive")


@dataclass(frozen=True)
class PaperHNPGAHighLevelAssignmentPolicy:
    """Hybrid nested-partitions GA from the paper's high-level method.

    The paper-specified defaults are N=3 passengers per partition decision,
    N_t=6 local look-ahead passengers, N_p=5 population members, and N_g=10 GA
    generations. The paper specifies only that the population is expanded by
    mutation/crossover and the next population is selected based on fitness, so
    this implementation keeps parent choice uniform and uses fitness truncation
    for survival selection.
    """

    fitness_dispatcher: Dispatcher = field(default_factory=PaperTripHeuristicDispatcher)
    partition_size: int = 3
    partial_window: int = 6
    population_size: int = 5
    generations: int = 10
    crossover_rate: float = 0.6
    mutation_rate: float = 0.7
    seed: int = 0
    name: str = "paper-hnpga-assignment"

    def assign(self, scenario: Scenario) -> Assignment:
        if not scenario.passengers:
            return ()
        self._validate_parameters(scenario)

        rng = Random(self.seed)
        full_evaluator = AssignmentFitnessEvaluator(
            scenario,
            dispatcher=self.fitness_dispatcher,
        )
        prefix: Assignment = ()
        inherited: tuple[ScoredAssignment, ...] = ()

        while len(prefix) < len(scenario.passengers):
            local_best = self._select_best_subregion(
                scenario=scenario,
                prefix=prefix,
                inherited=inherited,
                rng=rng,
            )
            best, inherited = self._verify_and_correct(
                scenario=scenario,
                evaluator=full_evaluator,
                prefix=prefix,
                local_best=local_best.assignment,
                inherited=inherited,
                rng=rng,
            )
            prefix = self._next_promising_prefix(prefix, best.assignment)

        return prefix

    def _select_best_subregion(
        self,
        *,
        scenario: Scenario,
        prefix: Assignment,
        inherited: tuple[ScoredAssignment, ...],
        rng: Random,
    ) -> ScoredAssignment:
        search_count = min(self.partial_window, len(scenario.passengers) - len(prefix))
        partial_len = len(prefix) + search_count
        partial_scenario = _scenario_with_first_passengers(scenario, partial_len)
        evaluator = AssignmentFitnessEvaluator(
            partial_scenario,
            dispatcher=self.fitness_dispatcher,
        )
        population = self._local_population(
            scenario=partial_scenario,
            prefix=prefix,
            inherited=inherited,
            rng=rng,
        )
        best, _scored = _run_assignment_ga(
            population=population,
            evaluator=evaluator,
            car_ids=_car_ids(scenario),
            rng=rng,
            population_size=self.population_size,
            generations=self.generations,
            crossover_rate=self.crossover_rate,
            mutation_rate=self.mutation_rate,
            mutable_start=len(prefix),
        )
        return best

    def _verify_and_correct(
        self,
        *,
        scenario: Scenario,
        evaluator: AssignmentFitnessEvaluator,
        prefix: Assignment,
        local_best: Assignment,
        inherited: tuple[ScoredAssignment, ...],
        rng: Random,
    ) -> tuple[ScoredAssignment, tuple[ScoredAssignment, ...]]:
        population = self._verification_population(
            scenario=scenario,
            prefix=prefix,
            local_best=local_best,
            inherited=inherited,
            rng=rng,
        )
        return _run_assignment_ga(
            population=population,
            evaluator=evaluator,
            car_ids=_car_ids(scenario),
            rng=rng,
            population_size=self.population_size,
            generations=self.generations,
            crossover_rate=self.crossover_rate,
            mutation_rate=self.mutation_rate,
            mutable_start=0,
        )

    def _local_population(
        self,
        *,
        scenario: Scenario,
        prefix: Assignment,
        inherited: tuple[ScoredAssignment, ...],
        rng: Random,
    ) -> tuple[Assignment, ...]:
        car_ids = _car_ids(scenario)
        length = len(scenario.passengers)
        population: list[Assignment] = []
        for item in inherited:
            candidate = item.assignment[:length]
            if len(candidate) == length and _starts_with(candidate, prefix):
                population.append(candidate)
                if len(population) >= self.population_size:
                    return tuple(population)

        while len(population) < self.population_size:
            population.append(_random_with_prefix(prefix, length, car_ids, rng))
        return tuple(population)

    def _verification_population(
        self,
        *,
        scenario: Scenario,
        prefix: Assignment,
        local_best: Assignment,
        inherited: tuple[ScoredAssignment, ...],
        rng: Random,
    ) -> tuple[Assignment, ...]:
        car_ids = _car_ids(scenario)
        total_passengers = len(scenario.passengers)
        choose_count = min(self.partition_size, total_passengers - len(prefix))
        selected_region_prefix = local_best[: len(prefix) + choose_count]
        selected_partial_prefix = local_best[: min(len(local_best), total_passengers)]

        population: list[Assignment] = []
        if inherited:
            population.append(inherited[0].assignment)

        generators = (
            lambda: _random_with_prefix(
                selected_partial_prefix,
                total_passengers,
                car_ids,
                rng,
            ),
            lambda: _random_in_current_but_not_selected(
                current_prefix=prefix,
                selected_prefix=selected_region_prefix,
                length=total_passengers,
                car_ids=car_ids,
                rng=rng,
            ),
            lambda: _random_outside_prefix(
                prefix=prefix,
                length=total_passengers,
                car_ids=car_ids,
                rng=rng,
            ),
        )
        generator_index = 0
        while len(population) < self.population_size:
            population.append(generators[generator_index % len(generators)]())
            generator_index += 1
        return tuple(population[: self.population_size])

    def _next_promising_prefix(
        self,
        current_prefix: Assignment,
        best_assignment: Assignment,
    ) -> Assignment:
        if _starts_with(best_assignment, current_prefix):
            next_len = min(
                len(best_assignment),
                len(current_prefix) + self.partition_size,
            )
            return best_assignment[:next_len]

        current_depth = len(current_prefix) // self.partition_size
        backtrack_depth = max(0, current_depth - 1)
        backtrack_len = self.partition_size * backtrack_depth
        return best_assignment[:backtrack_len]

    def _validate_parameters(self, scenario: Scenario) -> None:
        if not scenario.initial_cars:
            raise ValueError("scenario must contain at least one car")
        if self.partition_size <= 0:
            raise ValueError("partition_size must be positive")
        if self.partial_window < self.partition_size:
            raise ValueError("partial_window must be at least partition_size")
        if self.population_size <= 0:
            raise ValueError("population_size must be positive")
        if self.generations < 0:
            raise ValueError("generations must be nonnegative")
        if not 0.0 <= self.crossover_rate <= 1.0:
            raise ValueError("crossover_rate must be between 0 and 1")
        if not 0.0 <= self.mutation_rate <= 1.0:
            raise ValueError("mutation_rate must be between 0 and 1")
        if not _passengers_are_arrival_ordered(scenario):
            raise ValueError("HNPGA requires passengers sorted by arrival time")


def _car_ids(scenario: Scenario) -> tuple[int, ...]:
    return tuple(car.id for car in scenario.initial_cars)


def _round_robin_assignment(scenario: Scenario) -> Assignment:
    car_ids = _car_ids(scenario)
    assignment = [car_ids[0] for _ in scenario.passengers]
    ordered = sorted(
        enumerate(scenario.passengers),
        key=lambda item: (item[1].arrival_time, item[1].id),
    )
    for order, (passenger_index, _) in enumerate(ordered):
        assignment[passenger_index] = car_ids[order % len(car_ids)]
    return tuple(assignment)


def _seed_assignments(
    scenario: Scenario,
    *,
    dispatcher: Dispatcher,
    include_greedy: bool = True,
) -> tuple[Assignment, ...]:
    """Return deterministic GA seed chromosomes ordered by expected usefulness."""

    assignments = (
        (
            (_greedy_incremental_assignment(scenario, dispatcher=dispatcher),)
            if include_greedy
            else ()
        )
        + (
            _round_robin_assignment(scenario),
            _origin_zone_assignment(scenario),
            _destination_zone_assignment(scenario),
        )
    )
    return _unique_assignments(assignments)


def _unique_assignments(assignments: tuple[Assignment, ...]) -> tuple[Assignment, ...]:
    seen: set[Assignment] = set()
    unique: list[Assignment] = []
    for assignment in assignments:
        if assignment not in seen:
            seen.add(assignment)
            unique.append(assignment)
    return tuple(unique)


def _origin_zone_assignment(scenario: Scenario) -> Assignment:
    return _zone_assignment(scenario, by="origin")


def _destination_zone_assignment(scenario: Scenario) -> Assignment:
    return _zone_assignment(scenario, by="destination")


def _zone_assignment(scenario: Scenario, *, by: str) -> Assignment:
    car_ids = _car_ids(scenario)
    floors = scenario.building.spec.floors
    zone_size = max(1, (floors + len(car_ids) - 1) // len(car_ids))
    assignment: list[int] = []

    for passenger in scenario.passengers:
        if by == "origin":
            target_floor = passenger.origin
        elif by == "destination":
            target_floor = passenger.destination
        else:
            raise ValueError(f"unknown zone assignment mode: {by}")
        car_index = min(len(car_ids) - 1, target_floor // zone_size)
        assignment.append(car_ids[car_index])
    return tuple(assignment)


def _random_balanced_assignment(scenario: Scenario, rng: Random) -> Assignment:
    car_ids = _car_ids(scenario)
    assignment = [
        car_ids[passenger_index % len(car_ids)]
        for passenger_index, _ in enumerate(scenario.passengers)
    ]
    rng.shuffle(assignment)
    return tuple(assignment)


def _greedy_incremental_assignment(
    scenario: Scenario,
    *,
    dispatcher: Dispatcher,
) -> Assignment:
    """Build one seed by greedily extending the same fitness objective as GA."""

    car_ids = _car_ids(scenario)
    assignment: list[int] = []
    for passenger_count in range(1, len(scenario.passengers) + 1):
        partial_scenario = _scenario_with_first_passengers(scenario, passenger_count)
        evaluator = AssignmentFitnessEvaluator(partial_scenario, dispatcher=dispatcher)
        best_car = min(
            car_ids,
            key=lambda car_id: evaluator.evaluate(tuple((*assignment, car_id))),
        )
        assignment.append(best_car)
    return tuple(assignment)


def _change_one_passenger_car(
    assignment: Assignment,
    scenario: Scenario,
    rng: Random,
) -> Assignment:
    car_ids = _car_ids(scenario)
    if len(car_ids) <= 1 or not assignment:
        return assignment

    passenger_index = rng.randrange(len(assignment))
    current_car = assignment[passenger_index]
    alternatives = tuple(car_id for car_id in car_ids if car_id != current_car)
    if not alternatives:
        return assignment

    mutated = list(assignment)
    mutated[passenger_index] = rng.choice(alternatives)
    return tuple(mutated)


def _swap_two_passenger_cars(assignment: Assignment, rng: Random) -> Assignment:
    if len(assignment) <= 1:
        return assignment

    first = rng.randrange(len(assignment))
    second = rng.randrange(len(assignment) - 1)
    if second >= first:
        second += 1

    mutated = list(assignment)
    mutated[first], mutated[second] = mutated[second], mutated[first]
    return tuple(mutated)


def _scenario_with_first_passengers(scenario: Scenario, count: int) -> Scenario:
    return Scenario(
        building=scenario.building,
        passengers=scenario.passengers[:count],
        initial_cars=scenario.initial_cars,
        name=f"{scenario.name}-first-{count}",
    )


def _run_assignment_ga(
    *,
    population: tuple[Assignment, ...],
    evaluator: AssignmentFitnessEvaluator,
    car_ids: tuple[int, ...],
    rng: Random,
    population_size: int,
    generations: int,
    crossover_rate: float,
    mutation_rate: float,
    mutable_start: int,
) -> tuple[ScoredAssignment, tuple[ScoredAssignment, ...]]:
    if not population:
        raise ValueError("population must not be empty")

    assignment_len = len(population[0])
    fixed_prefix = population[0][:mutable_start]
    normalized = [
        _repair_assignment(
            assignment,
            fixed_prefix=fixed_prefix,
            length=assignment_len,
            car_ids=car_ids,
            rng=rng,
        )
        for assignment in population[:population_size]
    ]
    while len(normalized) < population_size:
        normalized.append(
            _random_with_prefix(fixed_prefix, assignment_len, car_ids, rng)
        )

    current = tuple(normalized)
    scored = _score_assignments(current, evaluator)
    best = min(scored, key=lambda item: item.fitness)

    for _generation in range(generations):
        scored = _score_assignments(current, evaluator)
        best = min(best, min(scored, key=lambda item: item.fitness), key=lambda item: item.fitness)
        children = []
        while len(children) < population_size:
            parent_a = rng.choice(current)
            parent_b = rng.choice(current)
            child = _crossover_assignment(
                parent_a,
                parent_b,
                crossover_rate=crossover_rate,
                mutable_start=mutable_start,
                rng=rng,
            )
            children.append(
                _mutate_assignment(
                    child,
                    car_ids=car_ids,
                    mutation_rate=mutation_rate,
                    mutable_start=mutable_start,
                    rng=rng,
                )
            )
        expanded = (*current, *children)
        current = _select_best_assignments(expanded, evaluator, population_size)

    scored = tuple(sorted(_score_assignments(current, evaluator), key=lambda item: item.fitness))
    best = min(best, scored[0], key=lambda item: item.fitness)
    return best, scored


def _score_assignments(
    population: tuple[Assignment, ...],
    evaluator: AssignmentFitnessEvaluator,
) -> tuple[ScoredAssignment, ...]:
    return tuple(
        ScoredAssignment(assignment=assignment, fitness=evaluator.evaluate(assignment))
        for assignment in population
    )


def _select_best_assignments(
    population: tuple[Assignment, ...],
    evaluator: AssignmentFitnessEvaluator,
    population_size: int,
) -> tuple[Assignment, ...]:
    return tuple(
        item.assignment
        for item in sorted(
            _score_assignments(population, evaluator),
            key=lambda item: item.fitness,
        )[:population_size]
    )


def _crossover_assignment(
    parent_a: Assignment,
    parent_b: Assignment,
    *,
    crossover_rate: float,
    mutable_start: int,
    rng: Random,
) -> Assignment:
    if len(parent_a) != len(parent_b):
        raise ValueError("parents must have the same length")
    if len(parent_a) - mutable_start <= 1 or rng.random() >= crossover_rate:
        return parent_a if rng.random() < 0.5 else parent_b

    split = rng.randrange(mutable_start + 1, len(parent_a))
    return parent_a[:split] + parent_b[split:]


def _mutate_assignment(
    assignment: Assignment,
    *,
    car_ids: tuple[int, ...],
    mutation_rate: float,
    mutable_start: int,
    rng: Random,
) -> Assignment:
    if rng.random() >= mutation_rate or len(assignment) <= mutable_start:
        return assignment
    if rng.random() < 0.5:
        return _change_one_gene(assignment, car_ids, mutable_start, rng)
    return _swap_two_genes(assignment, mutable_start, rng)


def _change_one_gene(
    assignment: Assignment,
    car_ids: tuple[int, ...],
    mutable_start: int,
    rng: Random,
) -> Assignment:
    if len(car_ids) <= 1:
        return assignment

    index = rng.randrange(mutable_start, len(assignment))
    alternatives = tuple(car_id for car_id in car_ids if car_id != assignment[index])
    if not alternatives:
        return assignment

    mutated = list(assignment)
    mutated[index] = rng.choice(alternatives)
    return tuple(mutated)


def _swap_two_genes(
    assignment: Assignment,
    mutable_start: int,
    rng: Random,
) -> Assignment:
    mutable_count = len(assignment) - mutable_start
    if mutable_count <= 1:
        return assignment

    first = rng.randrange(mutable_start, len(assignment))
    second = rng.randrange(mutable_start, len(assignment) - 1)
    if second >= first:
        second += 1

    mutated = list(assignment)
    mutated[first], mutated[second] = mutated[second], mutated[first]
    return tuple(mutated)


def _random_with_prefix(
    prefix: Assignment,
    length: int,
    car_ids: tuple[int, ...],
    rng: Random,
) -> Assignment:
    if len(prefix) > length:
        raise ValueError("prefix cannot be longer than assignment length")
    return prefix + tuple(rng.choice(car_ids) for _ in range(length - len(prefix)))


def _random_in_current_but_not_selected(
    *,
    current_prefix: Assignment,
    selected_prefix: Assignment,
    length: int,
    car_ids: tuple[int, ...],
    rng: Random,
) -> Assignment:
    if len(car_ids) <= 1 or len(selected_prefix) <= len(current_prefix):
        return _random_with_prefix(current_prefix, length, car_ids, rng)

    for _attempt in range(20):
        candidate = _random_with_prefix(current_prefix, length, car_ids, rng)
        if not _starts_with(candidate, selected_prefix):
            return candidate

    candidate = list(_random_with_prefix(current_prefix, length, car_ids, rng))
    index = rng.randrange(len(current_prefix), len(selected_prefix))
    alternatives = tuple(car_id for car_id in car_ids if car_id != selected_prefix[index])
    if alternatives:
        candidate[index] = rng.choice(alternatives)
    return tuple(candidate)


def _random_outside_prefix(
    *,
    prefix: Assignment,
    length: int,
    car_ids: tuple[int, ...],
    rng: Random,
) -> Assignment:
    if not prefix or len(car_ids) <= 1:
        return _random_with_prefix((), length, car_ids, rng)

    for _attempt in range(20):
        candidate = _random_with_prefix((), length, car_ids, rng)
        if not _starts_with(candidate, prefix):
            return candidate

    candidate = list(_random_with_prefix((), length, car_ids, rng))
    index = rng.randrange(len(prefix))
    alternatives = tuple(car_id for car_id in car_ids if car_id != prefix[index])
    if alternatives:
        candidate[index] = rng.choice(alternatives)
    return tuple(candidate)


def _repair_assignment(
    assignment: Assignment,
    *,
    fixed_prefix: Assignment,
    length: int,
    car_ids: tuple[int, ...],
    rng: Random,
) -> Assignment:
    repaired = list(assignment[:length])
    while len(repaired) < length:
        repaired.append(rng.choice(car_ids))
    for index, car_id in enumerate(repaired):
        if car_id not in car_ids:
            repaired[index] = rng.choice(car_ids)
    repaired[: len(fixed_prefix)] = fixed_prefix
    return tuple(repaired)


def _passengers_are_arrival_ordered(scenario: Scenario) -> bool:
    ordered = tuple(sorted(scenario.passengers, key=lambda p: (p.arrival_time, p.id)))
    return scenario.passengers == ordered


def _starts_with(assignment: Assignment, prefix: Assignment) -> bool:
    return len(prefix) <= len(assignment) and assignment[: len(prefix)] == prefix
