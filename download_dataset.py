"""Download the reproducible DS-A34 USGS ComCat sample to data/."""
from datetime import datetime, timezone
import csv
import json
from pathlib import Path
import urllib.parse
import urllib.request


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
PARAMS = {
    "format": "geojson", "starttime": "2024-01-01",
    "endtime": "2024-12-31T23:59:59", "minmagnitude": 5.0,
    "eventtype": "earthquake", "orderby": "time",
}
API = "https://earthquake.usgs.gov/fdsnws/event/1/query?"
FIELDS = ["event_id", "time", "longitude", "latitude", "depth_km", "magnitude", "place", "mag_type", "status"]


def download_dataset(params=None, data_dir=DATA):
    params = params or PARAMS
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    url = API + urllib.parse.urlencode(params)
    request = urllib.request.Request(url, headers={"User-Agent": "DS-A34-Earthquake-Clustering/1.0 (student project)"})
    with urllib.request.urlopen(request, timeout=120) as response:
        raw = response.read()
    payload = json.loads(raw.decode("utf-8"))
    features = payload.get("features", [])
    if not features:
        raise RuntimeError("USGS returned an empty result; no dataset was written.")
    csv_path = data_dir / "usgs_earthquakes_2024_m5plus.csv"
    geojson_path = data_dir / "usgs_earthquakes_2024_m5plus.geojson"
    metadata_path = data_dir / "usgs_earthquakes_2024_m5plus_metadata.json"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for feature in features:
            props = feature.get("properties") or {}
            coords = feature.get("geometry", {}).get("coordinates", [None, None, None])
            time_ms = props.get("time")
            event_time = (datetime.fromtimestamp(time_ms / 1000, tz=timezone.utc).isoformat()
                          if time_ms is not None else "")
            writer.writerow({
                "event_id": feature.get("id"), "time": event_time,
                "longitude": coords[0], "latitude": coords[1], "depth_km": coords[2],
                "magnitude": props.get("mag"), "place": props.get("place", ""),
                "mag_type": props.get("magType"), "status": props.get("status"),
            })
    geojson_path.write_bytes(raw)
    metadata = {
        "source": "USGS ComCat FDSN Event Web Service",
        "catalog_search": "https://earthquake.usgs.gov/earthquakes/search/",
        "api_documentation": "https://earthquake.usgs.gov/fdsnws/event/1/",
        "query_url": url, "parameters": params,
        "retrieved_utc": datetime.now(timezone.utc).isoformat(),
        "records_returned": len(features), "csv_file": csv_path.name,
        "original_geojson_file": geojson_path.name,
        "note": "Catalog snapshot; USGS records may be revised. This sample is descriptive and is not a forecast.",
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main():
    metadata = download_dataset()
    csv_path = DATA / metadata["csv_file"]
    geojson_path = DATA / metadata["original_geojson_file"]
    print(f"Saved {metadata['records_returned']:,} USGS events to {csv_path}")
    print(f"Saved original GeoJSON to {geojson_path}")
    print(f"Saved query and retrieval metadata to {metadata_path}")


if __name__ == "__main__":
    main()
