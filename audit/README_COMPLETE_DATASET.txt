SINGAPORE NSGA-II COMPLETE DATASET PACKAGE

This package contains the full original source files supplied/used for the
Singapore EV wireless charging NSGA-II study, derived model inputs, and the
NSGA-II code/results.

SOURCE DATA
-----------
1. AnnualCarPopulationbyMake.csv
   Full uploaded LTA annual car population dataset.
2. ResidentPopulationbyPlanningAreaSubzoneofResidenceAgeGroupandSexCensusofPopulation2020.csv
   Full uploaded SingStat Census 2020 population dataset.
3. MasterPlan2019SubzoneBoundaryNoSeaGEOJSON.geojson
   Full uploaded URA Master Plan 2019 subzone boundary GeoJSON.
4. NationalMapLine.zip
   Full uploaded Singapore National Map Line source archive.

DERIVED DATA
------------
- lta_electric_car_population.csv
- candidate_nodes_preliminary.csv/.geojson
- singapore_major_roads.geojson
- demand_points_population_proxy.csv
- demand_subzones_population_proxy.geojson
- distance_matrix_road_approx.csv
- input_manifest.csv

The demand-point file is a population-based spatial proxy. It is NOT a
measured charging-demand dataset.

The distance matrix is a preliminary road-geometry approximation and should
be replaced by a fully validated topological shortest-path matrix before
using final publication claims.

RESULTS
-------
The results folder contains the 20-seed NSGA-II runs, Pareto fronts,
histories, baseline, compromise solution, configuration, and comparison
files produced by the current computational model.

CODE
----
The code folder contains the current model and experiment scripts.

IMPORTANT
---------
Numerical simulation outputs are model outputs, not physical measurements.
Provisional assumptions are documented in PARAMETERS_TO_CITE.md and should be
replaced or validated with literature/measurement before final publication.
