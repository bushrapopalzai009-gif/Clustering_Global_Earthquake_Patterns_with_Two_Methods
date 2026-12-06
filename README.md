# Clustering Global Earthquake Patterns with Two Methods

**Student:** Bushra Popalzai (24PWDSC0161)  
**Project ID:** DS-A34

This individual project compares K-Means and Ward hierarchical clustering on a fixed, reproducible sample of global USGS earthquake events. It is descriptive analysis only; it does not make predictions.

## Dataset definition

The script retrieves USGS ComCat earthquakes from 2024-01-01 inclusive through 2025-01-01 exclusive, with magnitude at least 5.0. The query uses the FDSN Event Web Service and GeoJSON. The exact generated URL is saved in `project_outputs/results.json`; the source data is saved as `project_outputs/usgs_earthquakes_2024_m5plus_clustered.csv` after successful execution.

- Catalog search: https://earthquake.usgs.gov/earthquakes/search/
- API documentation: https://earthquake.usgs.gov/fdsnws/event/1/

## Run

Install the packages in `requirements.txt`, then run `python earthquake_project.py` with internet access. This creates the source data, two figures, cluster profiles and silhouette scores (`results.json`), and an evidence-based PDF (`project_report.pdf`) in `project_outputs/`.

Open `earthquake_clustering.ipynb` in Jupyter and run all cells for the documented project workflow. The notebook calls the same implementation as the Python source file.

## Method notes

Event locations are converted to 3D unit-sphere coordinates before scaling, which handles the longitude dateline more sensibly than treating -180° and +180° as far apart. The models use those three coordinates plus magnitude and depth (km), standardized with `StandardScaler`. Both methods use k=4 for a controlled comparison; the silhouette score assesses geometric cohesion/separation and is not evidence that four is the true number of natural groups. When needed, the score is computed on a reproducible random sample of at most 1,500 events.

Rows lacking location, depth, or magnitude and duplicate event IDs are removed. Magnitude and depth extremes are retained because they are meaningful earthquake observations; the magnitude threshold itself defines the sample. Review cluster sizes, profiles, maps, magnitude/depth plots, and silhouette values together. Cluster IDs have no ordering or correspondence across methods.

## Limitations and academic integrity

The magnitude threshold omits smaller events. USGS catalog completeness, location, depth, and magnitude uncertainty vary. Feature scaling and k=4 are analyst choices, and both methods favor compact variance-based groups. Cluster patterns are not tectonic classifications, causal claims, hazard estimates, or forecasts. The student should run and understand the code, verify the generated metrics and report, and acknowledge AI assistance as required by the course.
