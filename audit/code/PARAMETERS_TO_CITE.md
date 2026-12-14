# Parameter/source register

Use this file to distinguish source-derived data from explicit model assumptions. Do not report assumptions as measurements.

## Official/data-derived quantities

- 2024 Singapore electric passenger-car population: 26,339, from the uploaded LTA Annual Car Population by Make dataset.
- 2020 resident population represented by the matched subzones: 4,044,340.
- 332 subzone demand points after removing higher-level aggregate records.
- 50 candidate charging nodes generated from Singapore major-road/expressway geometry using a road-snapped coverage-first greedy method.
- 332 x 50 preliminary road-distance matrix. It is an approximation, not a turn-by-turn routing graph.

## Literature-informed reference choices

- WPT reference power: 7.7 kW.
- WPT reference frequency: 85 kHz, with the optimization range 81.39–90 kHz.
- WPT coil ranges: L1 = 35–45 uH and L2 = 65–75 uH.
- ESP32-S3 reference architecture, with documented 40/80/160/240 MHz operating points and 3.0–3.6 V supply range.

## Explicit model assumptions requiring citation or sensitivity analysis

- Peak simultaneous charging fraction = 2% of the 2024 EV stock.
- Maximum road service distance = 5 km.
- Node capacity = 30 simultaneous charging vehicles.
- 50 km/day representative EV travel.
- 5.8 km/kWh representative EV efficiency.
- 5.5-day charging interval.
- 0.15 ohm coil resistance for each side.
- 12 ohm equivalent load.
- 240 V RMS WPT source used for the computational reference model.
- 97% inverter efficiency and 97% rectifier efficiency.
- Coil radii 0.25 m and 0.20 m, with 10 turns each.
- Misalignment ranges ±100 mm and tilt range ±10 degrees.
- Control workload instruction counts.
- 1.5 cycles/instruction.
- 80% dual-core parallel efficiency.
- ESP32-S3 voltage floors: 3.0, 3.1, 3.3 and 3.5 V for 40, 80, 160 and 240 MHz respectively.
- CPU power model coefficients calibrated to the supplied ESP32-S3 current endpoints.

## Modeling treatment

Capacitors are not independent chromosome variables in the final prototype. For each candidate frequency and inductance pair, C1 and C2 are computed analytically:

C = 1 / ((2*pi*f)^2 L)

This enforces exact series resonance and removes a redundant pair of decision variables.

The mutual inductance calculation uses the elliptic-integral closed form for coaxial circular loops plus smooth correction factors for lateral offset and tilt. The original Neumann formulation should be used for spot validation if the paper claims electromagnetic validation.

The spatial demand variable is a population-weighted peak concurrent charging-demand proxy. It is not a measured charging-session dataset.
