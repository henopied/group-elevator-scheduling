#align(center)[
  #text(size: 16pt, weight: "bold")[Reproducing HNPGA for Group Elevator Scheduling]
  \
  #link("https://github.com/henopied/group-elevator-scheduling")[github.com/henopied/group-elevator-scheduling]
]

= Introduction

The problem of scheduling elevators in buildings is complex with solutions drawing from machine learning @crites1998 and classical optimization techniques @sun2010. The efficiency of scheduling is of particular importance for high and mid-rise buildings. In particular, algorithms may have to cope with time-dependent asymmetric flows (e.g., given a morning in a high-rise office, one could expect many passengers entering on the ground floor.)

Even a simple model for elevator scheduling has been shown to be NP-Hard @seckinger1999, requiring the use of approximate solutions, particularly when more sophisticated traffic models are employed. At a high-level, this class of problem is concerned with optimizing for passenger wait times by controlling the movement of one or more elevators in a building. In particular, group elevator scheduling (i.e., the problem of scheduling several elevators) can suffer from combinatorial explosion @sun2010, benefiting from specialized optimization techniques.

For the purposes of this report, we will consider the problem of assigning passengers with advance information. That is, we will have a full schedule of passenger arrivals and destinations for some interval. The objective is to minimize average passenger service time, including waiting, transit, and service completion time. In practice, methods of this form can be applied with partial information by using a rolling-horizon method where the schedule is continuously re-optimized as information becomes available.

= Background and Method

For this problem, we implement a two-level optimization framework based on the method of #cite(<sun2010>, form: "prose"). Using two stages, the method first uses Hybrid Nested Partitions and Genetic Algorithm (HNPGA) solver to assign passengers to particular elevator cars and a heuristic-based dispatcher to group passengers into trips (i.e., single-direction sequence of passengers to serve).

== Low-Level: Car Dispatching

The original work references an unpublished report for the low-level dispatching details. At a high level, the paper describes building a car's trip sequence by repeatedly selecting the best candidate trip from a set of randomly sampled and deterministically generated candidate trips, until all passengers assigned to the car have been assigned to a trip.

Because the paper does not provide the full candidate-generation or scoring procedure, this implementation fixes some choices. In particular, each next trip candidate is required to include the earliest remaining passenger assigned to that car. Additional passengers are added through same-direction candidate groups around that passenger. After testing several simple alternatives, we used a heuristic that avoids expensive rollout of future trips while still accounting for the cost of delaying remaining passengers. Each candidate is scored as the service time of passengers served by the candidate trip plus the waiting imposed on deferred passengers until that trip finishes, divided by the number of passengers served. The lowest-scoring trip is selected, the car state is advanced, and the process repeats.


== High-Level: Passenger-to-Car Assignment

The traditional NP method works by partitioning the feasible region of the solution space and iteratively selecting the most promising region determined by the partitioning. In the case of elevator scheduling, partitioning is defined as fixing the assignment of the first passengers yet to be assigned. That is, at each step we evaluate which assignment(s) result in the best performance by sampling their determined subregions and comparing the most promising subregion with the surrounding region (outside of the current most promising region). Should the most promising subregion outperform the surrounding region, we recurse on this subregion. Otherwise, we backtrack.

Improving on this method, the authors propose a hybrid method including a GA search for two purposes. A key result from the original work is that fixing several passengers at each iteration improves performance as it increases the amount of information available when comparing different partition choices, reducing backtracking. However, in traditional NP, this would result in many more evaluations for each subregion. Instead, a GA search is used over a partial/local problem of future passengers and the best sample is used to select the most promising region. Unlike traditional NP's fresh-sampling requirement for proof of convergence, HNPGA inherits good samples from previous iterations, instead relying on a different argument for convergence. Additionally, to correct for incorrect choices, a GA is performed over the global problem to determine if the most promising subregion should be carried into the next step, or if we should backtrack instead.

After selecting an initial population, the GA method evaluates each candidate's fitness by estimating the objective (service time). Children are generated by single-point crossover and mutation by reassigning a passenger or swapping the assigned cars of two passengers. Then, the next population is selected from the previous population and the modified samples based on fitness. Finally, iteration continues for the specified number of generations.

In particular, the paper specifies 3 passengers fixed per partition step, 6 passengers lookahead for the local search, GA population size of 5, and 10 GA generations. It also specifies traffic-dependent crossover and mutation probabilities: 0.6 and 0.7 for up-peak traffic, 0.7 and 0.5 for down-peak traffic, and 0.6 and 0.9 for interfloor traffic.

Some details in the concrete implementation are interpreted from the original work. In particular, exact details such as parent selection, survivor selection, inheritance count, and sampling proportions for the verification regions are absent. In this implementation, HNPGA's local and verification GA searches use uniform parent selection, the expanded population uses truncation selection by fitness, and inherited samples are carried forward exactly when their prefix aligns with the current region being evaluated.

= Experiments

== Experimental Setup

All experiments are run on fixed-window snapshot problems with full advance information. The building has 10 floors, with all cars initially idle at the lobby. Elevator travel times use a trapezoidal velocity profile. Elevator parameters follow Table 1 of @sun2010: speed $2.5 m / s$, acceleration $0.7 m / s^2$, capacity 16, door open 1.5 s, door close 2.5 s, dwell 3.0 s, load 2.0 s per passenger, and unload 1.5 s per passenger.

Traffic follows the paper's up-peak, down-peak, and interfloor patterns. Arrival times are sampled uniformly over the planning window. In up-peak, passengers start at the lobby; in down-peak, passengers travel to the lobby; in interfloor traffic, both origins and destinations are non-lobby floors.

The primary metric is average passenger service time, measured from passenger arrival until unloading at the destination floor. For small instances, we compare against exhaustive passenger-to-car assignment using the same low-level dispatcher. Solver time is reported separately from final schedule replay time. All stochastic policies use deterministic per-instance seeds derived from the traffic instance and a base algorithm seed.

Experiments were run with Python 3.14.2 on a laptop with an Intel i7-11800H CPU.

== Compared Policies

All policies in this section use the same heuristic low-level dispatcher described earlier, so the comparison is focused on high-level passenger-to-car assignment. The exact policy exhaustively enumerates high-level assignments and is used only on small instances. Round-robin assigns passengers to cars in arrival order. Greedy assigns passengers one at a time using the estimated marginal service-time cost. EGA is a standalone genetic algorithm with a larger budget than the paper default. EGA-G uses the same budget but adds the greedy incremental assignment to the initial population. EGA and EGA-G use small tournament parent selection; in practice this improves runtime because repeated chromosomes and car passenger sets hit the evaluation cache more often. HNPGA is the implemented hybrid nested-partitions method with the paper's population and generation settings. GA-Ref is reported only as an expensive reference search, using the same GA as EGA-G but with population size 600 and 300 generations; it is not intended to be a practical online policy.

== Exact-Checkable Instances

The first experiment uses 12 passengers and 2 elevators, making exhaustive high-level assignment feasible with $2^12 = 4096$ assignments per instance. The 120 s window corresponds to the paper's lighter traffic setting, while the 60 s window gives the same number of passengers in a denser arrival interval. Each row averages over up-peak, down-peak, and interfloor traffic with 10 seeds per traffic pattern. The reported standard deviation is pooled across the 30 traffic instances in that row.

#figure(
  table(
    columns: (auto, auto, auto, auto, auto),
    align: (left, left, right, right, right),
    table.header([Window], [Method], [Service time (s)], [Gap to exact], [Solve time (ms)]),
    [60 s], [Exact], [40.89 +/- 3.85], [0.00%], [4536.1],
    [60 s], [Round-robin], [50.13 +/- 6.77], [22.34%], [0.9],
    [60 s], [Greedy], [44.36 +/- 4.61], [8.51%], [9.9],
    [60 s], [EGA], [41.25 +/- 3.93], [0.88%], [164.2],
    [60 s], [EGA-G], [41.32 +/- 4.01], [1.04%], [154.7],
    [60 s], [HNPGA], [41.40 +/- 4.14], [1.20%], [135.8],
    [60 s], [GA-Ref], [40.89 +/- 3.85], [0.00%], [2948.9],
    [120 s], [Exact], [32.61 +/- 4.57], [0.00%], [5118.7],
    [120 s], [Round-robin], [39.16 +/- 6.08], [20.11%], [1.0],
    [120 s], [Greedy], [36.04 +/- 5.08], [10.72%], [11.0],
    [120 s], [EGA], [32.95 +/- 4.62], [1.04%], [194.3],
    [120 s], [EGA-G], [32.80 +/- 4.46], [0.65%], [186.7],
    [120 s], [HNPGA], [32.99 +/- 4.47], [1.25%], [141.0],
    [120 s], [GA-Ref], [32.61 +/- 4.57], [0.00%], [3088.4],
  ),
  caption: [Exact-checkable benchmark on 12-passenger, 2-elevator instances using the paper-style dispatcher.]
)

The optimization-based policies are consistently close to the exact solver, while round-robin and greedy leave a much larger quality gap. EGA-G tends to be slightly better than EGA overall. HNPGA is the fastest optimization-based method evaluated, but its solution quality is slightly worse than the larger standalone GA variants. GA-Ref matched exact on all 60 exact-checkable instances, which supports using it as a reference point in the larger cases.

== Larger Stress Instances

The next experiment uses 32 passengers and 4 elevators, giving $4^32$ possible high-level assignments. Brute-force assignment is not feasible here, so the reported gap is only relative to the best policy observed on the same traffic instance, including GA-Ref. Each row again averages over up-peak, down-peak, and interfloor traffic with 10 seeds per traffic pattern.

#figure(
  table(
    columns: (auto, auto, auto, auto, auto),
    align: (left, left, right, right, right),
    table.header([Window], [Method], [Service time (s)], [Gap to best], [Solve time (ms)]),
    [30 s], [Round-robin], [62.99 +/- 8.68], [43.12%], [2.9],
    [30 s], [Greedy], [47.49 +/- 4.75], [8.17%], [124.4],
    [30 s], [EGA], [45.96 +/- 4.36], [4.75%], [956.7],
    [30 s], [EGA-G], [44.70 +/- 3.97], [1.84%], [811.7],
    [30 s], [HNPGA], [45.59 +/- 4.17], [3.88%], [1417.9],
    [30 s], [GA-Ref], [43.95 +/- 3.51], [0.19%], [14267.2],
    [60 s], [Round-robin], [60.25 +/- 5.46], [46.37%], [4.0],
    [60 s], [Greedy], [46.62 +/- 3.77], [13.32%], [144.3],
    [60 s], [EGA], [43.12 +/- 3.22], [4.74%], [1223.3],
    [60 s], [EGA-G], [42.60 +/- 2.97], [3.52%], [1048.8],
    [60 s], [HNPGA], [43.19 +/- 3.02], [4.95%], [1588.0],
    [60 s], [GA-Ref], [41.21 +/- 2.60], [0.15%], [20617.0],
  ),
  caption: [Larger non-exact benchmark on 32-passenger, 4-elevator instances. Gaps are relative to the best observed policy including GA-Ref, not to a proven optimum.]
)

The larger instances separate the search-based policies from greedy more clearly. GA-Ref gives a substantially better reference value but is much slower. Among the practical benchmark methods, EGA-G is best on average in both dense settings, while HNPGA is slower and slightly worse here.

= Discussion

The main result is that HNPGA did not produce a better practical tradeoff than the simpler GA baselines in these experiments. On the exact-checkable instances, HNPGA was close to the exhaustive high-level assignment optimum, with about a 1.2% gap, and it was faster than the larger GA variants. However, on the larger 32-passenger instances, EGA-G has both lower average service time and lower solve time than HNPGA. Excluding GA-Ref, which is included only as an expensive reference search, HNPGA is not on the best observed quality/runtime frontier for these experiments.

This differs from the comparison in @sun2010, where HNPGA improves over a time-matched pure GA. One important detail is that the paper's pure GA baseline uses the same population size as the GA module inside HNPGA and is given the same CPU time. Since the paper's population size is only 5, this appears to compare HNPGA against a very small-population GA that is run for more generations. In these experiments, increasing the GA population size appeared more useful than spending more generations at the same small population size. This may partly explain why EGA-G is a stronger baseline than the paper's reported pure GA comparison.

The largest difficulty for a faithful replication is the low-level dispatcher. The paper describes the single-car problem as a trip-based heuristic, but the details are partly deferred to an unpublished report. Since every high-level assignment is evaluated through this dispatcher, different candidate-generation or trip-scoring choices can change the fitness landscape seen by both GA and HNPGA. The paper does specify several important high-level parameters, including traffic-specific crossover and mutation probabilities. However, those traffic-specific settings are also a limitation of the original evaluation: they suggest that performance may depend on tuning to a known traffic pattern, rather than on a single robust parameter setting. Other details still had to be fixed in this implementation, including parent selection, survivor selection, inherited sample handling, and the proportions used in verification-region sampling.

The runtime results are also tied to this Python implementation. A C++ or Rust implementation would likely reduce planning times, especially because the dominant cost is repeated fitness evaluation (i.e., a simulation of the elevator system). For the experiments here, HNPGA's extra search structure did not beat a straightforward GA baseline with a larger population and greedy initialization.

= LLM Usage

I used an LLM coding assistant while building this project. The assistant was used to iteratively scaffold the simulation framework, implement baseline policies, add the paper-inspired GA and HNPGA methods in stages, generate and revise benchmark scripts, and edit report text. I reviewed the code, selected the final experimental setup, ran the reported benchmarks, and checked the implementation behavior against the paper where details were available.


#bibliography("ref.bib")
