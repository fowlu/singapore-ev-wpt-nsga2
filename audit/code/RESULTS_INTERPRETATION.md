# Completed computational run

The main experiment was executed with:
- population = 200
- generations = 300
- independent seeds = 20
- final feasible solutions retained = 4,000 (200 per seed)

The combined non-dominated archive contained 773 solutions after merging the final populations from all 20 seeds and applying four-objective non-dominated sorting.

## Baseline

Nominal WPT/processor settings with all 50 candidate nodes active:
- WPT efficiency = 90.9966%
- delivered WPT power = 7.720 kW
- CPU energy = 4.5979 Wh/day
- control latency = 15.645 ms
- active nodes = 50

## Objective-extreme solutions on the combined Pareto front

Max WPT-efficiency solution:
- efficiency = 91.0018%
- CPU energy = 4.0122 Wh/day
- latency = 13.454 ms
- nodes = 33

Minimum CPU-energy solution:
- efficiency = 86.3889%
- CPU energy = 1.8717 Wh/day
- latency = 25.103 ms
- nodes = 24

Minimum-latency solution:
- efficiency = 86.6527%
- CPU energy = 3.8627 Wh/day
- latency = 8.563 ms
- nodes = 50

Minimum-node solution:
- efficiency = 88.4999%
- CPU energy = 2.1275 Wh/day
- latency = 18.568 ms
- nodes = 24

A normalized-distance-to-ideal compromise solution was also selected by the analysis script. It should be described as a scalarization-based compromise, not as an experimentally validated optimum.

## Important interpretation

The Pareto results demonstrate computational trade-offs under the present model assumptions. They do not demonstrate that these values will occur in a physical Singapore deployment. The road-distance approximation, peak-demand fraction, node capacity, WPT coil geometry, misalignment approximation and processor workload all require independent validation.
