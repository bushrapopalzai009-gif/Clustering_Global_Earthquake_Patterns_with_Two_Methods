# Dataset snapshot

This folder contains the downloaded USGS ComCat sample used by the DS-A34 project.

- `usgs_earthquakes_2024_m5plus.csv` — convenient tabular dataset
- `usgs_earthquakes_2024_m5plus.geojson` — original API response
- `usgs_earthquakes_2024_m5plus_metadata.json` — exact query parameters, source URL, and retrieval timestamp

The query selects global earthquakes from 2024-01-01 through 2024-12-31 23:59:59 UTC with magnitude at least 5.0. The CSV has 1,507 records in the retrieved snapshot. USGS catalog records may be revised; use the metadata and retrieval time when citing this copy. Run `python download_dataset.py` or use the dashboard's **Sync default sample from USGS** button to update the snapshot.
