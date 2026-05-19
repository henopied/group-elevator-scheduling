import unittest

from elevator_sim.kinematics import TravelTimeTable, trapezoidal_travel_time
from elevator_sim.models import ElevatorSpec


class KinematicsTest(unittest.TestCase):
    def test_triangular_profile_when_distance_is_short(self) -> None:
        self.assertAlmostEqual(trapezoidal_travel_time(1.0, 10.0, 1.0), 2.0)

    def test_trapezoidal_profile_when_distance_is_long(self) -> None:
        self.assertAlmostEqual(trapezoidal_travel_time(30.0, 5.0, 1.0), 11.0)

    def test_precomputed_table_is_symmetric(self) -> None:
        table = TravelTimeTable.from_spec(ElevatorSpec(floors=4))
        self.assertEqual(table.between(2, 2), 0.0)
        self.assertAlmostEqual(table.between(0, 3), table.between(3, 0))


if __name__ == "__main__":
    unittest.main()
