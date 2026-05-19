import unittest
from random import Random

from elevator_sim.models import Building, CarState, Passenger, Scenario
from elevator_sim.policies.paper import (
    PaperHNPGAHighLevelAssignmentPolicy,
    PaperHighLevelAssignmentPolicy,
    ScoredAssignment,
    _destination_zone_assignment,
    _greedy_incremental_assignment,
    _origin_zone_assignment,
    _repair_assignment,
    _round_robin_assignment,
    _seed_assignments,
    _select_best_assignments,
)
from elevator_sim.policies.paper_dispatch import PaperTripHeuristicDispatcher


class FakeEvaluator:
    def __init__(self, scores: dict[tuple[int, ...], float]) -> None:
        self.scores = scores

    def evaluate(self, assignment: tuple[int, ...]) -> float:
        return self.scores[assignment]


class HNPGAFidelityTest(unittest.TestCase):
    def test_backtracking_uses_one_shallower_region_from_best_assignment(self) -> None:
        policy = PaperHNPGAHighLevelAssignmentPolicy(partition_size=3)

        next_prefix = policy._next_promising_prefix(
            current_prefix=(0, 0, 0, 0, 0, 0, 0, 0, 0),
            best_assignment=(1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
        )

        self.assertEqual(next_prefix, (1, 1, 1, 1, 1, 1))

    def test_inside_current_region_advances_one_partition(self) -> None:
        policy = PaperHNPGAHighLevelAssignmentPolicy(partition_size=3)

        next_prefix = policy._next_promising_prefix(
            current_prefix=(0, 1, 0, 1, 0, 1),
            best_assignment=(0, 1, 0, 1, 0, 1, 1, 1, 1, 0, 0, 0),
        )

        self.assertEqual(next_prefix, (0, 1, 0, 1, 0, 1, 1, 1, 1))

    def test_hnpga_rejects_passengers_not_sorted_by_arrival(self) -> None:
        scenario = Scenario(
            building=Building(elevator_count=2),
            passengers=(
                Passenger(0, 10.0, 0, 4),
                Passenger(1, 0.0, 0, 5),
            ),
            initial_cars=(CarState(0, 0), CarState(1, 0)),
        )

        with self.assertRaisesRegex(ValueError, "sorted by arrival"):
            PaperHNPGAHighLevelAssignmentPolicy().assign(scenario)

    def test_expand_then_select_survival_keeps_lowest_fitness_assignments(self) -> None:
        evaluator = FakeEvaluator(
            {
                (0, 0): 10.0,
                (0, 1): 1.0,
                (1, 0): 3.0,
                (1, 1): 2.0,
            }
        )

        selected = _select_best_assignments(
            population=((0, 0), (0, 1), (1, 0), (1, 1)),
            evaluator=evaluator,
            population_size=2,
        )

        self.assertEqual(selected, ((0, 1), (1, 1)))

    def test_assignment_repair_preserves_fixed_prefix(self) -> None:
        repaired = _repair_assignment(
            assignment=(9, 9),
            fixed_prefix=(1, 0),
            length=4,
            car_ids=(0, 1),
            rng=Random(0),
        )

        self.assertEqual(repaired[:2], (1, 0))
        self.assertEqual(len(repaired), 4)
        self.assertTrue(set(repaired).issubset({0, 1}))

    def test_paper_ga_seed_assignments_include_greedy_and_zone_chromosomes(self) -> None:
        scenario = Scenario(
            building=Building(elevator_count=4),
            passengers=(
                Passenger(0, 0.0, 0, 8),
                Passenger(1, 1.0, 8, 0),
                Passenger(2, 2.0, 2, 9),
                Passenger(3, 3.0, 6, 1),
                Passenger(4, 4.0, 0, 4),
            ),
            initial_cars=(
                CarState(0, 0),
                CarState(1, 3),
                CarState(2, 6),
                CarState(3, 9),
            ),
        )
        dispatcher = PaperTripHeuristicDispatcher()

        seeds = _seed_assignments(scenario, dispatcher=dispatcher)

        self.assertEqual(seeds[0], _greedy_incremental_assignment(scenario, dispatcher=dispatcher))
        self.assertIn(_round_robin_assignment(scenario), seeds)
        self.assertIn(_origin_zone_assignment(scenario), seeds)
        self.assertIn(_destination_zone_assignment(scenario), seeds)

        no_greedy = _seed_assignments(
            scenario,
            dispatcher=dispatcher,
            include_greedy=False,
        )
        self.assertNotIn(
            _greedy_incremental_assignment(scenario, dispatcher=dispatcher),
            no_greedy,
        )

    def test_paper_ga_children_expand_by_population_size(self) -> None:
        scenario = Scenario(
            building=Building(elevator_count=2),
            passengers=(
                Passenger(0, 0.0, 0, 5),
                Passenger(1, 1.0, 0, 6),
            ),
            initial_cars=(CarState(0, 0), CarState(1, 0)),
        )
        policy = PaperHighLevelAssignmentPolicy(
            population_size=4,
            crossover_rate=0.0,
            mutation_rate=0.0,
            tournament_size=1,
        )
        scored = (
            ScoredAssignment((0, 0), 1.0),
            ScoredAssignment((1, 1), 2.0),
        )

        children = policy._make_children(
            scored_population=scored,
            scenario=scenario,
            rng=Random(0),
        )

        self.assertEqual(len(children), policy.population_size)


if __name__ == "__main__":
    unittest.main()
