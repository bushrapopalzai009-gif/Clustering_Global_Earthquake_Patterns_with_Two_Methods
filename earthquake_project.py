"""Command-line entry point for the DS-A34 earthquake clustering project.

Run `python earthquake_project.py` with internet access. The default query
uses USGS ComCat events from calendar year 2024 with magnitude >= 5.0.
"""
import json
from pathlib import Path

from earthquake_analysis import load_events, run_analysis, save_outputs


def main():
    raw, source = load_events()
    events, summary = run_analysis(raw, k=4, silhouette_sample=1500, random_state=42)
    summary["query_url"] = source
    summary["sample_description"] = "Global USGS earthquakes · 2024 · magnitude ≥ 5.0"
    summary["sample_definition"] = {
        "starttime_inclusive": "2024-01-01", "endtime_inclusive": "2024-12-31T23:59:59",
        "minimum_magnitude": 5.0, "event_type": "earthquake", "geographic_scope": "global",
    }
    out = save_outputs(events, summary, "project_outputs")
    print(json.dumps(summary, indent=2))
    print(f"\nProject outputs saved in: {out.resolve()}")


if __name__ == "__main__":
    main()
