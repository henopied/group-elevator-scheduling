from __future__ import annotations

import argparse
import csv
import hashlib
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from statistics import mean, pstdev

from tabulate import tabulate

from elevator_sim.policies import (
    ExhaustiveAssignmentPolicy,
    GreedySimulatedAssignmentPolicy,
    PaperHighLevelAssignmentPolicy,
    PaperHNPGAHighLevelAssignmentPolicy,
    RoundRobinPolicy,
    SchedulePolicy,
    StaticZoningPolicy,
    TwoLevelPolicy,
)
from elevator_sim.policies.dispatch import (
    BatchByDirectionDispatcher,
    Dispatcher,
    OnePassengerPerTripDispatcher,
)
from elevator_sim.policies.exact import DEFAULT_EXACT_MAX_ASSIGNMENTS
from elevator_sim.policies.paper_dispatch import PaperTripHeuristicDispatcher
from elevator_sim.simulation import SimulationConfig, simulate_schedule
from elevator_sim.traffic import TrafficPattern, generated_scenario


FIELDNAMES = [
    "policy",
    "pattern",
    "seed",
    "algorithm_seed",
    "passengers",
    "window_s",
    "elevators",
    "objective",
    "avg_wait_s",
    "avg_transit_s",
    "avg_service_s",
    "makespan_s",
    "solve_s",
    "simulate_s",
]

DEFAULT_POLICY_NAMES = ("round-robin", "static-zoning", "greedy")
POLICY_CHOICES = (
    *DEFAULT_POLICY_NAMES,
    "paper-ga",
    "extended-ga",
    "extended-ga-greedy",
    "ga-ref",
    "hnpga",
    "exact",
)
PAPER_GA_RATES = {
    TrafficPattern.UP_PEAK: (0.6, 0.7),
    TrafficPattern.DOWN_PEAK: (0.7, 0.5),
    TrafficPattern.INTERFLOOR: (0.6, 0.9),
}
DEFAULT_PAPER_GA_RATES = (0.6, 0.7)
EXTENDED_GA_POPULATION_SIZE = 25
EXTENDED_GA_GENERATIONS = 50
GA_REF_POPULATION_SIZE = 600
GA_REF_GENERATIONS = 300


@dataclass(frozen=True)
class Summary:
    pattern: str
    policy: str
    runs: int
    avg_objective: float
    std_objective: float
    avg_gap_pct: float
    avg_wait_s: float
    avg_service_s: float
    avg_solve_ms: float
    max_solve_ms: float


def run_policy(
    policy: SchedulePolicy,
    *,
    pattern: TrafficPattern,
    seed: int,
    algorithm_seed: int,
    passenger_count: int,
    time_window_s: float,
    elevator_count: int,
) -> dict[str, object]:
    scenario = generated_scenario(
        pattern=pattern,
        passenger_count=passenger_count,
        time_window_s=time_window_s,
        elevator_count=elevator_count,
        seed=seed,
    )
    config = SimulationConfig()
    started = time.perf_counter()
    schedule = policy.plan(scenario)
    solve_s = time.perf_counter() - started
    result = simulate_schedule(
        scenario,
        schedule,
        config=config,
        policy_name=policy.name,
    )
    return {
        "policy": policy.name,
        "pattern": pattern.value,
        "seed": seed,
        "algorithm_seed": algorithm_seed,
        "passengers": result.metrics.passenger_count,
        "window_s": time_window_s,
        "elevators": elevator_count,
        "objective": round(result.metrics.objective, 6),
        "avg_wait_s": round(result.metrics.average_wait_s, 6),
        "avg_transit_s": round(result.metrics.average_transit_s, 6),
        "avg_service_s": round(result.metrics.average_service_s, 6),
        "makespan_s": round(result.metrics.makespan_s, 6),
        "solve_s": round(solve_s, 6),
        "simulate_s": round(result.elapsed_s, 6),
    }


def summarize_rows(rows: list[dict[str, object]]) -> list[Summary]:
    best_by_instance: dict[tuple[str, int], float] = {}
    for row in rows:
        key = (str(row["pattern"]), int(row["seed"]))
        objective = float(row["objective"])
        best_by_instance[key] = min(best_by_instance.get(key, float("inf")), objective)

    by_policy: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        by_policy[(str(row["pattern"]), str(row["policy"]))].append(row)

    summaries: list[Summary] = []
    for (pattern, policy), group in by_policy.items():
        objectives = [float(row["objective"]) for row in group]
        solve_ms = [1000.0 * float(row["solve_s"]) for row in group]
        gaps = []
        for row in group:
            best = best_by_instance[(str(row["pattern"]), int(row["seed"]))]
            gaps.append(
                0.0
                if best == 0.0
                else 100.0 * (float(row["objective"]) - best) / best
            )
        summaries.append(
            Summary(
                pattern=pattern,
                policy=policy,
                runs=len(group),
                avg_objective=mean(objectives),
                std_objective=0.0 if len(objectives) == 1 else pstdev(objectives),
                avg_gap_pct=mean(gaps),
                avg_wait_s=mean(float(row["avg_wait_s"]) for row in group),
                avg_service_s=mean(float(row["avg_service_s"]) for row in group),
                avg_solve_ms=mean(solve_ms),
                max_solve_ms=max(solve_ms),
            )
        )
    return sorted(summaries, key=lambda item: (item.pattern, item.avg_objective, item.policy))


def write_csv(rows: list[dict[str, object]]) -> None:
    writer = csv.DictWriter(sys.stdout, fieldnames=FIELDNAMES)
    writer.writeheader()
    writer.writerows(rows)


def write_summary(rows: list[dict[str, object]]) -> None:
    summaries = summarize_rows(rows)
    current_pattern: str | None = None
    pattern_rows: list[Summary] = []
    for summary in summaries:
        if summary.pattern != current_pattern:
            if current_pattern is not None and pattern_rows:
                _print_summary_table(current_pattern, pattern_rows)
            current_pattern = summary.pattern
            pattern_rows = []
        pattern_rows.append(summary)
    if current_pattern is not None and pattern_rows:
        _print_summary_table(current_pattern, pattern_rows)


def _print_summary_table(pattern: str, summaries: list[Summary]) -> None:
    headers = [
        "policy",
        "runs",
        "objective",
        "gap%",
        "wait_s",
        "service_s",
        "solve_ms",
        "max_ms",
    ]
    rows = [
        [
            summary.policy,
            str(summary.runs),
            f"{summary.avg_objective:.2f} +/- {summary.std_objective:.2f}",
            f"{summary.avg_gap_pct:.2f}",
            f"{summary.avg_wait_s:.2f}",
            f"{summary.avg_service_s:.2f}",
            f"{summary.avg_solve_ms:.3f}",
            f"{summary.max_solve_ms:.3f}",
        ]
        for summary in summaries
    ]
    print(pattern)
    print(tabulate(rows, headers=headers, tablefmt="github", disable_numparse=True))
    print()


def make_policies(
    policy_names: tuple[str, ...],
    exact_max_assignments: int,
    dispatchers: tuple[Dispatcher, ...],
    pattern: TrafficPattern,
    algorithm_seed: int = 0,
) -> tuple[SchedulePolicy, ...]:
    policies: list[SchedulePolicy] = []
    for dispatcher in dispatchers:
        for policy_name in policy_names:
            policies.append(
                make_policy(
                    policy_name,
                    dispatcher,
                    exact_max_assignments,
                    pattern,
                    algorithm_seed=algorithm_seed,
                )
            )
    return tuple(policies)


def make_policy(
    name: str,
    dispatcher: Dispatcher,
    exact_max_assignments: int,
    pattern: TrafficPattern,
    algorithm_seed: int = 0,
) -> SchedulePolicy:
    if name == "round-robin":
        return TwoLevelPolicy(RoundRobinPolicy(), dispatcher)
    if name == "static-zoning":
        return TwoLevelPolicy(StaticZoningPolicy(), dispatcher)
    if name == "greedy":
        return GreedySimulatedAssignmentPolicy(dispatcher)
    if name == "paper-ga":
        crossover_rate, mutation_rate = paper_ga_rates_for_pattern(pattern)
        return TwoLevelPolicy(
            PaperHighLevelAssignmentPolicy(
                fitness_dispatcher=dispatcher,
                crossover_rate=crossover_rate,
                mutation_rate=mutation_rate,
                seed=algorithm_seed,
            ),
            dispatcher,
        )
    if name == "extended-ga":
        crossover_rate, mutation_rate = paper_ga_rates_for_pattern(pattern)
        return TwoLevelPolicy(
            PaperHighLevelAssignmentPolicy(
                fitness_dispatcher=dispatcher,
                population_size=EXTENDED_GA_POPULATION_SIZE,
                generations=EXTENDED_GA_GENERATIONS,
                crossover_rate=crossover_rate,
                mutation_rate=mutation_rate,
                include_greedy_seed=False,
                seed=algorithm_seed,
                name="extended-ga-assignment",
            ),
            dispatcher,
        )
    if name == "extended-ga-greedy":
        crossover_rate, mutation_rate = paper_ga_rates_for_pattern(pattern)
        return TwoLevelPolicy(
            PaperHighLevelAssignmentPolicy(
                fitness_dispatcher=dispatcher,
                population_size=EXTENDED_GA_POPULATION_SIZE,
                generations=EXTENDED_GA_GENERATIONS,
                crossover_rate=crossover_rate,
                mutation_rate=mutation_rate,
                seed=algorithm_seed,
                name="extended-ga-greedy-assignment",
            ),
            dispatcher,
        )
    if name == "ga-ref":
        crossover_rate, mutation_rate = paper_ga_rates_for_pattern(pattern)
        return TwoLevelPolicy(
            PaperHighLevelAssignmentPolicy(
                fitness_dispatcher=dispatcher,
                population_size=GA_REF_POPULATION_SIZE,
                generations=GA_REF_GENERATIONS,
                crossover_rate=crossover_rate,
                mutation_rate=mutation_rate,
                seed=algorithm_seed,
                name="ga-ref-assignment",
            ),
            dispatcher,
        )
    if name == "hnpga":
        crossover_rate, mutation_rate = paper_ga_rates_for_pattern(pattern)
        return TwoLevelPolicy(
            PaperHNPGAHighLevelAssignmentPolicy(
                fitness_dispatcher=dispatcher,
                crossover_rate=crossover_rate,
                mutation_rate=mutation_rate,
                seed=algorithm_seed,
            ),
            dispatcher,
        )
    if name == "exact":
        return ExhaustiveAssignmentPolicy(
            max_assignments=exact_max_assignments,
            dispatcher=dispatcher,
        )
    raise ValueError(f"unknown policy: {name}")


def paper_ga_rates_for_pattern(pattern: TrafficPattern) -> tuple[float, float]:
    return PAPER_GA_RATES.get(pattern, DEFAULT_PAPER_GA_RATES)


def derive_algorithm_seed(
    *,
    base_seed: int,
    pattern: TrafficPattern,
    traffic_seed: int,
    policy_name: str,
    dispatcher_name: str,
) -> int:
    """Return a stable per-instance seed independent of Python hash randomization."""

    payload = "|".join(
        (
            str(base_seed),
            pattern.value,
            str(traffic_seed),
            policy_name,
            dispatcher_name,
        )
    ).encode("ascii")
    digest = hashlib.blake2s(payload, digest_size=4).digest()
    return int.from_bytes(digest, byteorder="big", signed=False)


def make_dispatcher(name: str) -> Dispatcher:
    if name == "batch":
        return BatchByDirectionDispatcher()
    if name == "one-passenger":
        return OnePassengerPerTripDispatcher()
    if name == "paper":
        return PaperTripHeuristicDispatcher()
    raise ValueError(f"unknown dispatcher: {name}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run elevator scheduling baseline benchmarks.")
    parser.add_argument("--passengers", type=int, default=12)
    parser.add_argument("--window-s", type=float, default=120.0)
    parser.add_argument("--elevators", type=int, default=2)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument(
        "--algorithm-seed",
        type=int,
        default=0,
        help="Base seed for deriving stochastic policy seeds per traffic instance.",
    )
    parser.add_argument("--pattern", choices=[p.value for p in TrafficPattern], default=None)
    parser.add_argument("--exact-max-assignments", type=int, default=DEFAULT_EXACT_MAX_ASSIGNMENTS)
    parser.add_argument(
        "--policy",
        "--policies",
        choices=POLICY_CHOICES,
        default=list(DEFAULT_POLICY_NAMES),
        nargs="+",
        help="Policies to benchmark with each selected dispatcher.",
    )
    parser.add_argument(
        "--dispatcher",
        "--dispatchers",
        choices=["batch", "one-passenger", "paper"],
        default=["batch"],
        nargs="+",
        help="Low-level trip builders to compose with each benchmark policy.",
    )
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args(argv)
    if "exact" in args.policy:
        assignment_count = args.elevators ** args.passengers
        if assignment_count > args.exact_max_assignments:
            parser.error(
                "--policy exact requested but exhaustive search would evaluate "
                f"{assignment_count} assignments; limit is {args.exact_max_assignments}"
            )

    patterns = (
        (TrafficPattern(args.pattern),)
        if args.pattern is not None
        else (TrafficPattern.UP_PEAK, TrafficPattern.DOWN_PEAK, TrafficPattern.INTERFLOOR)
    )
    dispatchers = tuple(make_dispatcher(name) for name in args.dispatcher)
    rows: list[dict[str, object]] = []
    for pattern in patterns:
        for seed in range(args.seeds):
            for dispatcher in dispatchers:
                for policy_name in args.policy:
                    algorithm_seed = derive_algorithm_seed(
                        base_seed=args.algorithm_seed,
                        pattern=pattern,
                        traffic_seed=seed,
                        policy_name=policy_name,
                        dispatcher_name=dispatcher.name,
                    )
                    policy = make_policy(
                        policy_name,
                        dispatcher,
                        args.exact_max_assignments,
                        pattern,
                        algorithm_seed=algorithm_seed,
                    )
                    try:
                        rows.append(
                            run_policy(
                                policy,
                                pattern=pattern,
                                seed=seed,
                                algorithm_seed=algorithm_seed,
                                passenger_count=args.passengers,
                                time_window_s=args.window_s,
                                elevator_count=args.elevators,
                            )
                        )
                    except NotImplementedError as exc:
                        parser.error(str(exc))
    if args.summary:
        write_summary(rows)
    else:
        write_csv(rows)
