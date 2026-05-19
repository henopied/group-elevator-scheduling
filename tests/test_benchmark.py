import unittest

from elevator_sim.benchmark import (
    EXTENDED_GA_GENERATIONS,
    EXTENDED_GA_POPULATION_SIZE,
    GA_REF_GENERATIONS,
    GA_REF_POPULATION_SIZE,
    derive_algorithm_seed,
    make_policy,
    paper_ga_rates_for_pattern,
)
from elevator_sim.policies.paper import (
    PaperHighLevelAssignmentPolicy,
    PaperHNPGAHighLevelAssignmentPolicy,
)
from elevator_sim.policies.dispatch import BatchByDirectionDispatcher
from elevator_sim.policies.two_level import TwoLevelPolicy
from elevator_sim.traffic import TrafficPattern


class BenchmarkPolicyTest(unittest.TestCase):
    def test_paper_ga_rates_follow_paper_traffic_settings(self) -> None:
        self.assertEqual(paper_ga_rates_for_pattern(TrafficPattern.UP_PEAK), (0.6, 0.7))
        self.assertEqual(paper_ga_rates_for_pattern(TrafficPattern.DOWN_PEAK), (0.7, 0.5))
        self.assertEqual(paper_ga_rates_for_pattern(TrafficPattern.INTERFLOOR), (0.6, 0.9))
        self.assertEqual(paper_ga_rates_for_pattern(TrafficPattern.DECOY_BURST), (0.6, 0.7))

    def test_paper_ga_policy_uses_pattern_specific_rates(self) -> None:
        policy = make_policy(
            "paper-ga",
            BatchByDirectionDispatcher(),
            exact_max_assignments=16,
            pattern=TrafficPattern.DOWN_PEAK,
            algorithm_seed=123,
        )

        self.assertIsInstance(policy, TwoLevelPolicy)
        assignment_policy = policy.assignment_policy
        self.assertIsInstance(assignment_policy, PaperHighLevelAssignmentPolicy)
        self.assertEqual(assignment_policy.crossover_rate, 0.7)
        self.assertEqual(assignment_policy.mutation_rate, 0.5)
        self.assertEqual(assignment_policy.seed, 123)

    def test_hnpga_policy_uses_paper_constants_and_pattern_rates(self) -> None:
        policy = make_policy(
            "hnpga",
            BatchByDirectionDispatcher(),
            exact_max_assignments=16,
            pattern=TrafficPattern.INTERFLOOR,
            algorithm_seed=456,
        )

        self.assertIsInstance(policy, TwoLevelPolicy)
        assignment_policy = policy.assignment_policy
        self.assertIsInstance(assignment_policy, PaperHNPGAHighLevelAssignmentPolicy)
        self.assertEqual(assignment_policy.partition_size, 3)
        self.assertEqual(assignment_policy.partial_window, 6)
        self.assertEqual(assignment_policy.population_size, 5)
        self.assertEqual(assignment_policy.generations, 10)
        self.assertEqual(assignment_policy.crossover_rate, 0.6)
        self.assertEqual(assignment_policy.mutation_rate, 0.9)
        self.assertEqual(assignment_policy.seed, 456)

    def test_derived_algorithm_seed_is_stable_and_instance_specific(self) -> None:
        first = derive_algorithm_seed(
            base_seed=0,
            pattern=TrafficPattern.DOWN_PEAK,
            traffic_seed=5,
            policy_name="hnpga",
            dispatcher_name="paper-style-trip-heuristic",
        )
        second = derive_algorithm_seed(
            base_seed=0,
            pattern=TrafficPattern.DOWN_PEAK,
            traffic_seed=5,
            policy_name="hnpga",
            dispatcher_name="paper-style-trip-heuristic",
        )
        different_traffic = derive_algorithm_seed(
            base_seed=0,
            pattern=TrafficPattern.DOWN_PEAK,
            traffic_seed=6,
            policy_name="hnpga",
            dispatcher_name="paper-style-trip-heuristic",
        )

        self.assertEqual(first, second)
        self.assertNotEqual(first, different_traffic)

    def test_extended_ga_policy_uses_larger_budget_without_greedy_seed(self) -> None:
        policy = make_policy(
            "extended-ga",
            BatchByDirectionDispatcher(),
            exact_max_assignments=16,
            pattern=TrafficPattern.DOWN_PEAK,
        )

        self.assertIsInstance(policy, TwoLevelPolicy)
        assignment_policy = policy.assignment_policy
        self.assertIsInstance(assignment_policy, PaperHighLevelAssignmentPolicy)
        self.assertEqual(assignment_policy.population_size, EXTENDED_GA_POPULATION_SIZE)
        self.assertEqual(assignment_policy.generations, EXTENDED_GA_GENERATIONS)
        self.assertEqual(assignment_policy.crossover_rate, 0.7)
        self.assertEqual(assignment_policy.mutation_rate, 0.5)
        self.assertFalse(assignment_policy.include_greedy_seed)

    def test_extended_ga_greedy_policy_includes_greedy_seed(self) -> None:
        policy = make_policy(
            "extended-ga-greedy",
            BatchByDirectionDispatcher(),
            exact_max_assignments=16,
            pattern=TrafficPattern.DOWN_PEAK,
        )

        self.assertIsInstance(policy, TwoLevelPolicy)
        assignment_policy = policy.assignment_policy
        self.assertIsInstance(assignment_policy, PaperHighLevelAssignmentPolicy)
        self.assertEqual(assignment_policy.population_size, EXTENDED_GA_POPULATION_SIZE)
        self.assertEqual(assignment_policy.generations, EXTENDED_GA_GENERATIONS)
        self.assertTrue(assignment_policy.include_greedy_seed)

    def test_ga_ref_policy_uses_reference_budget_and_greedy_seed(self) -> None:
        policy = make_policy(
            "ga-ref",
            BatchByDirectionDispatcher(),
            exact_max_assignments=16,
            pattern=TrafficPattern.DOWN_PEAK,
        )

        self.assertIsInstance(policy, TwoLevelPolicy)
        assignment_policy = policy.assignment_policy
        self.assertIsInstance(assignment_policy, PaperHighLevelAssignmentPolicy)
        self.assertEqual(assignment_policy.population_size, GA_REF_POPULATION_SIZE)
        self.assertEqual(assignment_policy.generations, GA_REF_GENERATIONS)
        self.assertEqual(assignment_policy.crossover_rate, 0.7)
        self.assertEqual(assignment_policy.mutation_rate, 0.5)
        self.assertTrue(assignment_policy.include_greedy_seed)


if __name__ == "__main__":
    unittest.main()
