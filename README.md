# elevator-sim

This repository contains a Python implementation and benchmark scaffold for group elevator scheduling with advance passenger information, based on Sun, Zhao, and Luh, "Optimization of Group Elevator Scheduling With Advance Information."

## Code Layout

- `src/elevator_sim/models.py`: core dataclasses for buildings, cars, passengers, trips, schedules, and metrics.
- `src/elevator_sim/kinematics.py`: trapezoidal floor-to-floor elevator travel times.
- `src/elevator_sim/traffic.py`: deterministic traffic generators for up-peak, down-peak, interfloor, and a synthetic stress pattern.
- `src/elevator_sim/simulation.py`: schedule replay and passenger service-time metrics.
- `src/elevator_sim/policies/`: baselines, exact assignment, two-level assignment/dispatch composition, paper-style GA/HNPGA, and the paper-style trip dispatcher.
- `src/elevator_sim/benchmark.py`: command-line benchmark runner used for the report tables.
- `tests/`: unit tests for kinematics, simulation behavior, benchmark policy construction, and HNPGA fidelity checks.
- `report.typ` and `ref.bib`: Typst report source and bibliography.

## Setup

Use `uv` for Python commands:

```sh
uv sync
```

Run tests:

```sh
uv run python -m unittest discover -s tests
```

## Reproducing Results

All benchmark commands below use the paper-style low-level dispatcher. Summary output is grouped by traffic pattern; the report tables pool the up-peak, down-peak, and interfloor rows for each window.

Exact-checkable 12-passenger, 2-elevator results:

```sh
uv run elevator-sim --dispatcher paper --policy exact round-robin greedy extended-ga extended-ga-greedy hnpga ga-ref --passengers 12 --elevators 2 --window-s 60 --seeds 10 --summary
uv run elevator-sim --dispatcher paper --policy exact round-robin greedy extended-ga extended-ga-greedy hnpga ga-ref --passengers 12 --elevators 2 --window-s 120 --seeds 10 --summary
```

Larger 32-passenger, 4-elevator stress results:

```sh
uv run elevator-sim --dispatcher paper --policy round-robin greedy extended-ga extended-ga-greedy hnpga ga-ref --passengers 32 --elevators 4 --window-s 30 --seeds 10 --summary
uv run elevator-sim --dispatcher paper --policy round-robin greedy extended-ga extended-ga-greedy hnpga ga-ref --passengers 32 --elevators 4 --window-s 60 --seeds 10 --summary
```

`ga-ref` is intentionally expensive: it uses the standalone GA with population size 600 and 300 generations. It is included as a reference search for non-exact stress cases, not as a proposed online policy.

Compile the report with Typst:

```sh
typst compile report.typ report.pdf
```

## Policy Names

- `round-robin`: arrival-order passenger assignment baseline.
- `static-zoning`: assigns passengers to cars by floor zone.
- `greedy`: greedy simulated passenger-to-car assignment.
- `paper-ga`: paper-style standalone GA using the paper's small default budget.
- `extended-ga`: larger standalone GA without the greedy seed.
- `extended-ga-greedy`: larger standalone GA with the greedy seed.
- `hnpga`: implemented Hybrid Nested Partitions and Genetic Algorithm method using the paper's default budget.
- `ga-ref`: expensive standalone GA reference search.
- `exact`: exhaustive passenger-to-car assignment for small instances.
