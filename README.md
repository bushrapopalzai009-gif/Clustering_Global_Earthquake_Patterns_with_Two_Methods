# Clustering Global Earthquake Patterns with Two Methods

**Student:** Bushra Popalzai · **Registration:** 24PWDSC0161 · **Project:** DS-A34  
**Course:** Data Mining · BS Artificial Intelligence & Data Science, 5th Semester  
**Final submission date:** 20 December 2026

## Project question

How do K-Means and Ward hierarchical clustering partition a documented sample of global earthquake events when location, magnitude, and depth are represented and scaled consistently? The project is descriptive. It does not forecast earthquakes, estimate hazard, claim causality, or assign tectonic classes.

## Dataset and reproducible sample

The default sample uses the [USGS Earthquake Catalog](https://earthquake.usgs.gov/earthquakes/search/) through the [FDSN Event Web Service](https://earthquake.usgs.gov/fdsnws/event/1/): global earthquakes from 2024-01-01 00:00:00 UTC through 2024-12-31 23:59:59 UTC, magnitude ≥ 5.0, GeoJSON. The exact query URL and retrieval timestamp are included in the JSON results. USGS catalog records can be revised; preserve the generated CSV as the run's snapshot.

Fields include event ID, origin time, latitude, longitude, depth (km), magnitude, place, magnitude type, and status. ID/time/place are contextual, not model features.

## Methods

1. Remove duplicate event IDs and rows missing required location, depth, or magnitude; check coordinate ranges. Retain meaningful magnitude/depth extremes.
2. Encode latitude/longitude as x = cos(φ)cos(λ), y = cos(φ)sin(λ), z = sin(φ), reducing the artificial seam at ±180° longitude.
3. Standardize x, y, z, magnitude, and depth with `StandardScaler`.
4. Fit K-Means (k=4, 20 starts, seed 42) and Ward agglomerative clustering (k=4) on the same matrix.
5. Compare silhouette on a fixed-seed sample of up to 1,500 rows, plus cluster size/profile tables and plots.

Silhouette evaluates geometric cohesion/separation under the chosen scaled features. It does not validate geological meaning. Cluster labels are arbitrary and cannot be matched by their numeric IDs between methods.

## Run the professional dashboard

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

The downloaded source snapshot is in `data/usgs_earthquakes_2024_m5plus.csv`, alongside the original GeoJSON and query/retrieval metadata. The app opens from this local sample; choose **Sync default sample from USGS** to refresh and replace the snapshot. The sidebar lets you adjust the time window, magnitude threshold, cluster count, and silhouette sample, or upload a CSV with `latitude`, `longitude`, `depth_km`, and `magnitude` columns. The Overview presents eight sample-synchronized KPIs and seven project charts. It also provides filtered/full CSV, JSON summary, PNG chart bundle, a formatted approximately 25-page PDF report, and notebook downloads. Internet access is required to sync USGS or run a different date/magnitude query.

To download the default snapshot again from the command line, run `python download_dataset.py`.

## Python and notebook

```powershell
python earthquake_project.py
jupyter notebook earthquake_clustering.ipynb
```

The notebook is an explanatory, section-by-section workflow. `earthquake_analysis.py` contains shared loading, cleaning, clustering, plots, and report generation. The script writes the original sample with cluster assignments, summary JSON, PNG visualizations, and PDF in `project_outputs/`.

## Deliverables

- `app.py` — interactive dashboard and export controls
- `earthquake_project.py` — command-line runner
- `earthquake_analysis.py` — shared analysis and report generator
- `download_dataset.py` — downloader for a local CSV, original GeoJSON, and retrieval metadata
- `earthquake_clustering.ipynb` — detailed, executable Jupyter notebook with Markdown explanations
- `project_outputs/` — generated CSV snapshot, metrics, charts, and report after a run
- This README — setup, methodology, source, and interpretation guide

## Limitations and academic integrity

The magnitude cutoff excludes smaller events. Catalog completeness and measurement uncertainty vary by region and time. One annual sample, feature design, standardization, and k are analyst choices. K-Means and Ward favor compact variance-based groups. The silhouette uses a sample for runtime and is not an external validation measure. No predictions are made.

Run and understand the code yourself, verify generated outputs, cite the USGS source and software, and acknowledge AI-assisted work according to the course instructions. Be prepared to explain the data fields, preprocessing, algorithms, plots, metric, and limitations in the individual viva.
