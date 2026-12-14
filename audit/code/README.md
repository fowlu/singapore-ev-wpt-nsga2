# Singapore EV wireless charging NSGA-II project

This is the runnable computational prototype for the paper:

NSGA-II-Based Multi-Objective Optimization of Resonant Inductive Coupling and Low-Power Edge-Processor Microarchitecture for Spatially Distributed EV Wireless Charging in Singapore

## Run from VS Code terminal

```bash
python prepare_inputs.py
python baseline.py
python run_nsga.py --pop 40 --gen 10 --seed 1
python run_nsga.py --pop 200 --gen 300 --seeds 20
python analyze.py
```

The 20-seed, 200-population, 300-generation experiment has already been run in the supplied results folder.

## Model

Decision variables:
- WPT: f, L1, L2, air gap, x/y misalignment, tilt
- Processor: VDD, discrete CPU frequency state, core count
- Geography: 50 binary candidate-node variables

Capacitors are derived from the exact resonance condition, so the optimizer does not waste dimensions searching redundant capacitor values.

Objectives (all minimization form):
1. 1 - WPT efficiency
2. CPU control energy, Wh/day
3. control latency, seconds
4. active charging nodes

Constraints:
- every positive-population subzone covered within 5 km by at least one active candidate
- aggregate peak charging demand <= 30 vehicles per active node
- latency <= 100 ms
- aligned WPT efficiency >= 85%
- delivered WPT power >= 7.7 kW
- CPU VDD above the frequency-dependent voltage floor

## Important limitations

The geographic distance matrix is an approximation based on road geometry and a 1.15 detour factor, not a full routable street graph. The spatial demand is a population-based peak-demand proxy. The WPT misalignment corrections and processor workload are model assumptions. These are acceptable for a computational prototype but require source validation and sensitivity analysis before publication.

The numerical results in results/ are simulation outputs from this model, not experimental measurements.
