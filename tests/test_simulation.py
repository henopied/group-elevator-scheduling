import unittest

from elevator_sim.kinematics import TravelTimeTable
from elevator_sim.models import (
    Building,
    CarPlan,
    CarState,
    Direction,
    ElevatorSpec,
    Passenger,
    Schedule,
    Scenario,
    SingleCarDispatchProblem,
    Trip,
)
from elevator_sim.policies import RoundRobinPolicy, TwoLevelPolicy
from elevator_sim.policies.dispatch import BatchByDirectionDispatcher
from elevator_sim.policies.paper import (
    AssignmentFitnessEvaluator,
    PaperHighLevelAssignmentPolicy,
    PaperHNPGAHighLevelAssignmentPolicy,
)
from elevator_sim.policies.paper_dispatch import PaperTripHeuristicDispatcher
from elevator_sim.simulation import evaluate_car_trips, simulate_schedule
from elevator_sim.traffic import TrafficPattern, generate_passengers


class TrafficTest(unittest.TestCase):
    def test_up_peak_uses_lobby_origins(self) -> None:
        passengers = generate_passengers(
            pattern=TrafficPattern.UP_PEAK,
            time_window_s=60.0,
            floors=10,
            seed=1,
            count=8,
        )
        self.assertTrue(all(p.origin == 0 and p.destination > p.origin for p in passengers))

    def test_fixed_count_arrivals_are_sorted_within_window(self) -> None:
        passengers = generate_passengers(
            pattern=TrafficPattern.DOWN_PEAK,
            count=8,
            time_window_s=60.0,
            floors=10,
            seed=2,
        )
        arrivals = [p.arrival_time for p in passengers]
        self.assertEqual(arrivals, sorted(arrivals))
        self.assertTrue(all(0.0 <= arrival <= 60.0 for arrival in arrivals))

    def test_decoy_burst_has_upper_down_decoys_then_lobby_up_burst(self) -> None:
        passengers = generate_passengers(
            pattern=TrafficPattern.DECOY_BURST,
            count=16,
            time_window_s=60.0,
            floors=10,
            seed=0,
            elevator_count=2,
        )

        self.assertEqual(passengers[0].destination, 0)
        self.assertEqual(passengers[1].destination, 0)
        self.assertTrue(all(p.origin == 0 for p in passengers[2:]))
        self.assertTrue(all(p.destination > p.origin for p in passengers[2:]))


class SimulationTest(unittest.TestCase):
    def test_single_passenger_completes(self) -> None:
        scenario = Scenario(
            building=Building(elevator_count=1),
            passengers=(Passenger(0, 0.0, 0, 3),),
            initial_cars=(CarState(0, 0),),
        )
        schedule = TwoLevelPolicy(RoundRobinPolicy()).plan(scenario)
        result = simulate_schedule(scenario, schedule)
        self.assertEqual(result.metrics.passenger_count, 1)
        self.assertGreater(result.metrics.average_service_s, 0.0)
        self.assertEqual(result.records[0].car_id, 0)

    def test_table_vi_open_and_hold_pickup_timing(self) -> None:
        """Replay the paper's Table VI pickup-side schedule.

        Table VI's "Time to Close the Door" column is the end of assigned
        passenger loading at the origin floor. For trips with future assigned
        passengers, the car opens first and waits with the door open.
        """

        rows = (
            # id, arrival, destination, car, trip, pickup-start time, origin close-door time
            (0, 2.15, 6, 2, 1, 0.00, 4.15),
            (1, 11.26, 4, 1, 1, 0.00, 23.59),
            (2, 21.59, 4, 1, 1, 0.00, 23.59),
            (3, 31.20, 7, 2, 2, 32.11, 35.61),
            (4, 42.11, 3, 1, 2, 49.05, 54.55),
            (5, 51.25, 3, 1, 2, 49.05, 54.55),
            (6, 60.58, 8, 2, 3, 65.57, 71.85),
            (7, 69.85, 6, 2, 3, 65.57, 71.85),
            (8, 79.39, 4, 1, 3, 77.99, 81.49),
            (9, 89.82, 6, 1, 4, 105.45, 110.95),
            (10, 100.70, 4, 1, 4, 105.45, 110.95),
            (11, 111.11, 8, 2, 4, 113.17, 116.67),
        )
        passengers = tuple(
            Passenger(passenger_id, arrival, 0, destination)
            for passenger_id, arrival, destination, _car, _trip, _pickup, _close in rows
        )
        passenger_by_id = {passenger.id: passenger for passenger in passengers}

        for car_id, trip_number in sorted({(row[3], row[4]) for row in rows}):
            trip_rows = tuple(row for row in rows if row[3] == car_id and row[4] == trip_number)
            trip_passengers = tuple(passenger_by_id[row[0]] for row in trip_rows)
            scenario = Scenario(
                building=Building(elevator_count=1),
                passengers=trip_passengers,
                initial_cars=(CarState(0, 0, available_at=trip_rows[0][5]),),
            )
            schedule = Schedule(
                assignments=tuple(0 for _ in trip_passengers),
                car_plans=(
                    CarPlan(car_id=0, trips=(Trip(Direction.UP, trip_passengers),)),
                ),
            )
            result = simulate_schedule(scenario, schedule)
            last_pickup = max(record.pickup_time or 0.0 for record in result.records)
            self.assertAlmostEqual(last_pickup, trip_rows[0][6], places=2)

            if (car_id, trip_number) == (1, 1):
                records_by_id = {record.passenger.id: record for record in result.records}
                self.assertAlmostEqual(records_by_id[1].pickup_time, 13.26, places=2)
                self.assertAlmostEqual(records_by_id[2].pickup_time, 23.59, places=2)


class PolicyTest(unittest.TestCase):
    def test_round_robin_uses_arrival_order_but_returns_scenario_order(self) -> None:
        scenario = Scenario(
            building=Building(elevator_count=2),
            passengers=(
                Passenger(10, 10.0, 0, 5),
                Passenger(11, 0.0, 0, 5),
            ),
            initial_cars=(CarState(0, 0), CarState(1, 0)),
        )
        self.assertEqual(RoundRobinPolicy().assign(scenario), (1, 0))

    def test_paper_dispatcher_plans_all_passengers(self) -> None:
        problem = SingleCarDispatchProblem(
            car=CarState(0, 0),
            building=Building(),
            passengers=(
                Passenger(0, 0.0, 0, 5),
                Passenger(1, 3.0, 0, 6),
                Passenger(2, 9.0, 5, 1),
            ),
        )
        trips = PaperTripHeuristicDispatcher().plan(problem)
        planned_ids = {passenger.id for trip in trips for passenger in trip.passengers}
        self.assertEqual(planned_ids, {0, 1, 2})

    def test_paper_dispatcher_candidate_generation_includes_non_prefix_groups(self) -> None:
        passengers = (
            Passenger(0, 0.0, 0, 4),
            Passenger(1, 1.0, 8, 9),
            Passenger(2, 2.0, 1, 5),
        )
        candidates = PaperTripHeuristicDispatcher()._candidate_trips(
            passengers,
            Building().spec,
        )
        candidate_ids = {tuple(passenger.id for passenger in trip.passengers) for trip in candidates}
        self.assertIn((0, 2), candidate_ids)

    def test_paper_dispatcher_considers_full_capacity_prefix_candidates(self) -> None:
        building = Building()
        passengers = tuple(
            Passenger(passenger_id, float(passenger_id), 0, 4 + passenger_id % 5)
            for passenger_id in range(building.spec.capacity + 1)
        )

        candidates = PaperTripHeuristicDispatcher()._candidate_trips(passengers, building.spec)
        self.assertTrue(any(len(trip.passengers) == building.spec.capacity for trip in candidates))

    def test_dispatcher_receives_car_context(self) -> None:
        building = Building()
        problem = SingleCarDispatchProblem(
            car=CarState(0, floor=3),
            building=building,
            passengers=(Passenger(0, 0.0, 3, 6),),
        )
        trips = BatchByDirectionDispatcher().plan(problem)
        metrics = evaluate_car_trips(
            problem.car,
            trips,
            TravelTimeTable.from_spec(building.spec),
        )
        self.assertEqual(metrics.passenger_count, 1)
        self.assertGreater(metrics.average_service_s, 0.0)

    def test_dispatchers_allow_trip_larger_than_capacity_when_load_does_not_overlap(self) -> None:
        building = Building(spec=ElevatorSpec(capacity=1))
        problem = SingleCarDispatchProblem(
            car=CarState(0, 0),
            building=building,
            passengers=(
                Passenger(0, 0.0, 0, 2),
                Passenger(1, 1.0, 3, 5),
            ),
        )

        batch_trips = BatchByDirectionDispatcher().plan(problem)
        self.assertTrue(any(len(trip.passengers) == 2 for trip in batch_trips))
        paper_candidates = PaperTripHeuristicDispatcher()._candidate_trips(
            problem.passengers,
            building.spec,
        )
        self.assertTrue(any(len(trip.passengers) == 2 for trip in paper_candidates))

    def test_dispatchers_do_not_group_overlapping_capacity_violations(self) -> None:
        building = Building(spec=ElevatorSpec(capacity=1))
        problem = SingleCarDispatchProblem(
            car=CarState(0, 0),
            building=building,
            passengers=(
                Passenger(0, 0.0, 0, 5),
                Passenger(1, 1.0, 3, 6),
            ),
        )

        for dispatcher in (BatchByDirectionDispatcher(), PaperTripHeuristicDispatcher()):
            trips = dispatcher.plan(problem)
            self.assertTrue(all(len(trip.passengers) == 1 for trip in trips))

    def test_simulation_rejects_capacity_violations(self) -> None:
        building = Building(spec=ElevatorSpec(capacity=1))
        passenger_a = Passenger(0, 0.0, 0, 5)
        passenger_b = Passenger(1, 1.0, 3, 6)
        with self.assertRaises(RuntimeError):
            evaluate_car_trips(
                CarState(0, 0),
                (Trip(passenger_a.direction, (passenger_a, passenger_b)),),
                TravelTimeTable.from_spec(building.spec),
            )

    def test_paper_high_level_policy_returns_feasible_assignment(self) -> None:
        scenario = Scenario(
            building=Building(elevator_count=2),
            passengers=(
                Passenger(0, 0.0, 0, 5),
                Passenger(1, 2.0, 0, 6),
                Passenger(2, 4.0, 8, 1),
            ),
            initial_cars=(CarState(0, 0), CarState(1, 0)),
        )
        assignment = PaperHighLevelAssignmentPolicy(
            population_size=4,
            generations=2,
            seed=3,
        ).assign(scenario)

        self.assertEqual(len(assignment), len(scenario.passengers))
        self.assertTrue(set(assignment).issubset({0, 1}))

    def test_paper_hnpga_policy_returns_feasible_assignment(self) -> None:
        scenario = Scenario(
            building=Building(elevator_count=2),
            passengers=(
                Passenger(0, 0.0, 0, 5),
                Passenger(1, 2.0, 0, 6),
                Passenger(2, 4.0, 8, 1),
                Passenger(3, 6.0, 0, 7),
                Passenger(4, 8.0, 9, 2),
                Passenger(5, 10.0, 0, 4),
            ),
            initial_cars=(CarState(0, 0), CarState(1, 0)),
        )
        assignment = PaperHNPGAHighLevelAssignmentPolicy(
            population_size=4,
            generations=2,
            seed=3,
        ).assign(scenario)

        self.assertEqual(len(assignment), len(scenario.passengers))
        self.assertTrue(set(assignment).issubset({0, 1}))

    def test_paper_hnpga_requires_arrival_ordered_passengers(self) -> None:
        scenario = Scenario(
            building=Building(elevator_count=2),
            passengers=(
                Passenger(0, 5.0, 0, 5),
                Passenger(1, 0.0, 0, 6),
            ),
            initial_cars=(CarState(0, 0), CarState(1, 0)),
        )

        with self.assertRaises(ValueError):
            PaperHNPGAHighLevelAssignmentPolicy().assign(scenario)

    def test_assignment_fitness_evaluator_matches_final_simulation(self) -> None:
        scenario = Scenario(
            building=Building(elevator_count=2),
            passengers=(
                Passenger(0, 0.0, 0, 5),
                Passenger(1, 3.0, 2, 7),
                Passenger(2, 6.0, 8, 1),
                Passenger(3, 8.0, 0, 4),
            ),
            initial_cars=(CarState(0, 0), CarState(1, 5)),
        )
        assignment = (0, 0, 1, 0)
        evaluator = AssignmentFitnessEvaluator(
            scenario,
            dispatcher=PaperTripHeuristicDispatcher(),
        )

        schedule = evaluator.build_schedule(assignment)
        result = simulate_schedule(scenario, schedule)

        self.assertAlmostEqual(evaluator.evaluate(assignment), result.metrics.objective)

    def test_assignment_fitness_evaluator_rejects_unknown_car(self) -> None:
        scenario = Scenario(
            building=Building(elevator_count=1),
            passengers=(Passenger(0, 0.0, 0, 5),),
            initial_cars=(CarState(0, 0),),
        )

        with self.assertRaises(ValueError):
            AssignmentFitnessEvaluator(scenario).evaluate((99,))


if __name__ == "__main__":
    unittest.main()
