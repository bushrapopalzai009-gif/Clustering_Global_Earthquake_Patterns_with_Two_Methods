"""Reproducible USGS earthquake clustering project.

Run: python earthquake_project.py
The script downloads the documented 2024 global M>=5 sample and writes
data, figures, and a machine-readable cluster summary to project_outputs/.
"""
from pathlib import Path
import json
import urllib.parse
import urllib.request

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

OUT = Path("project_outputs")
OUT.mkdir(exist_ok=True)
PARAMS = {
    "format": "geojson", "starttime": "2024-01-01", "endtime": "2025-01-01",
    "minmagnitude": 5.0, "eventtype": "earthquake", "orderby": "time",
}
BASE = "https://earthquake.usgs.gov/fdsnws/event/1/query?"
QUERY_URL = BASE + urllib.parse.urlencode(PARAMS)

def load_events():
    req = urllib.request.Request(QUERY_URL, headers={"User-Agent": "EarthquakeClusteringCourseProject/1.0"})
    with urllib.request.urlopen(req, timeout=60) as response:
        payload = json.load(response)
    rows = []
    for feature in payload.get("features", []):
        p = feature.get("properties", {})
        coords = feature.get("geometry", {}).get("coordinates", [None, None, None])
        rows.append({"event_id": feature.get("id"), "time": p.get("time"),
                     "longitude": coords[0], "latitude": coords[1], "depth_km": coords[2],
                     "magnitude": p.get("mag"), "place": p.get("place"),
                     "mag_type": p.get("magType"), "status": p.get("status")})
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("The USGS query returned no events. Check the query URL or service status.")
    df["time"] = pd.to_datetime(df["time"], unit="ms", utc=True)
    return df

def main():
    df = load_events()
    initial_rows = len(df)
    df = df.drop_duplicates(subset="event_id").copy()
    df = df.dropna(subset=["latitude", "longitude", "depth_km", "magnitude"]).copy()
    # Project geographic coordinates to a unit sphere to handle longitude wrap.
    lat, lon = np.radians(df.latitude), np.radians(df.longitude)
    df["x"] = np.cos(lat) * np.cos(lon)
    df["y"] = np.cos(lat) * np.sin(lon)
    df["z"] = np.sin(lat)
    features = ["x", "y", "z", "magnitude", "depth_km"]
    X = StandardScaler().fit_transform(df[features])
    k = 4  # fixed for a direct method comparison; silhouette is reported, not optimized blindly
    df["kmeans_cluster"] = KMeans(n_clusters=k, n_init=20, random_state=42).fit_predict(X)
    df["hierarchical_cluster"] = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
    # Silhouette is computed on a reproducible subsample to keep runtime manageable.
    sample_n = min(1500, len(df))
    sample_ix = np.random.default_rng(42).choice(len(df), size=sample_n, replace=False)
    scores = {}
    for label in ["kmeans_cluster", "hierarchical_cluster"]:
        scores[label] = float(silhouette_score(X[sample_ix], df[label].to_numpy()[sample_ix]))
    df.to_csv(OUT / "usgs_earthquakes_2024_m5plus_clustered.csv", index=False)
    # Spatial plots use raw coordinates; colors identify algorithm-assigned groups.
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), constrained_layout=True)
    for ax, col, title in zip(axes, ["kmeans_cluster", "hierarchical_cluster"], ["K-Means", "Hierarchical (Ward)"]):
        sc = ax.scatter(df.longitude, df.latitude, c=df[col], cmap="tab10", s=9, alpha=.65, linewidths=0)
        ax.set(xlim=(-180, 180), ylim=(-90, 90), xlabel="Longitude", ylabel="Latitude", title=title)
        ax.grid(alpha=.2)
    fig.suptitle("Global earthquakes, 2024 (magnitude ≥ 5.0)")
    fig.savefig(OUT / "cluster_maps.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for ax, col, title in zip(axes, ["kmeans_cluster", "hierarchical_cluster"], ["K-Means", "Hierarchical (Ward)"]):
        for group, g in df.groupby(col):
            ax.scatter(g.magnitude, g.depth_km, s=9, alpha=.45, label=f"Cluster {group}")
        ax.set(xlabel="Magnitude", ylabel="Depth (km)", title=title)
        ax.legend(fontsize=8, ncol=2)
        ax.grid(alpha=.2)
    fig.suptitle("Magnitude and depth by assigned cluster")
    fig.savefig(OUT / "magnitude_depth.png", dpi=180)
    plt.close(fig)
    summary = {
        "query_url": QUERY_URL, "records_returned": initial_rows, "records_used": len(df),
        "duplicates_removed": initial_rows - len(df), "feature_columns": features,
        "cluster_count": k, "silhouette_subsample_size": sample_n,
        "silhouette_scores": scores,
        "cluster_profiles": {method: df.groupby(method).agg(count=("event_id", "count"),
            mean_magnitude=("magnitude", "mean"), median_depth_km=("depth_km", "median"),
            mean_latitude=("latitude", "mean"), mean_longitude=("longitude", "mean")).round(3).to_dict(orient="index")
            for method in ["kmeans_cluster", "hierarchical_cluster"]},
    }
    (OUT / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    build_report(summary)
    print(json.dumps(summary, indent=2))

def build_report(summary):
    """Create the evidence-based PDF after a successful catalog run."""
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(OUT / "project_report.pdf"), pagesize=letter,
                            rightMargin=.65*inch, leftMargin=.65*inch,
                            topMargin=.6*inch, bottomMargin=.6*inch)
    story = [Paragraph("Clustering Global Earthquake Patterns with Two Methods", styles["Title"]),
             Paragraph("Bushra Popalzai | 24PWDSC0161 | Project DS-A34", styles["Heading2"]),
             Paragraph("BS Artificial Intelligence & Data Science — Data Mining Final Individual Project", styles["Normal"]),
             Spacer(1, 12), Paragraph("1. Introduction and problem statement", styles["Heading1"]),
             Paragraph("This study describes the spatial and magnitude-related structure of recorded global earthquakes. It compares K-Means with Ward hierarchical clustering. The purpose is exploratory grouping; the clusters are not forecasts, hazard estimates, or tectonic classifications.", styles["BodyText"]),
             Paragraph("2. Objectives", styles["Heading1"]),
             Paragraph("Retrieve a documented USGS sample; inspect and preprocess event fields; scale a compact feature set; compare two clustering methods with silhouette scores; interpret cluster profiles and visualizations; state limitations.", styles["BodyText"]),
             Paragraph("3. Dataset and source", styles["Heading1"]),
             Paragraph(f"Source: USGS ComCat FDSN Event Web Service. Query: global earthquake events from 2024-01-01 inclusive to 2025-01-01 exclusive, magnitude ≥ 5.0, ordered by time, GeoJSON. Retrieved {summary['records_returned']} records; {summary['records_used']} remained after duplicate removal and required-field checks. The script stores event id, UTC time, longitude, latitude, depth (km), magnitude, place, magnitude type, and status.", styles["BodyText"]),
             Paragraph("4. Preprocessing and methods", styles["Heading1"]),
             Paragraph("Duplicate event IDs are removed and rows missing coordinates, depth, or magnitude are excluded. Latitude/longitude are converted to three unit-sphere coordinates so that locations near ±180° longitude remain neighbors. These coordinates, magnitude, and depth are standardized. Both methods use k=4: K-Means minimizes within-cluster squared distances; Ward agglomerative clustering merges groups to minimize increases in within-cluster variance. A fixed k enables a direct comparison, but does not claim to be the uniquely correct number of groups.", styles["BodyText"]),
             Paragraph("5. Results and evaluation", styles["Heading1"])]
    rows = [["Method", "Silhouette", "Clusters", "Interpretation"]]
    for name, label in [("K-Means", "kmeans_cluster"), ("Hierarchical (Ward)", "hierarchical_cluster")]:
        rows.append([name, f"{summary['silhouette_scores'][label]:.3f}", "4", "Higher values indicate tighter, better-separated groups on the sampled scaled features."])
    tbl = Table(rows, colWidths=[1.35*inch, .85*inch, .65*inch, 3.8*inch], repeatRows=1)
    tbl.setStyle(TableStyle([("BACKGROUND", (0,0),(-1,0),colors.HexColor("#17324D")),("TEXTCOLOR",(0,0),(-1,0),colors.white),
                            ("GRID",(0,0),(-1,-1),.4,colors.grey),("VALIGN",(0,0),(-1,-1),"TOP"),
                            ("BACKGROUND",(0,1),(-1,-1),colors.HexColor("#EEF4F7")),("FONTSIZE",(0,0),(-1,-1),8)]))
    story.extend([tbl, Spacer(1, 8), Paragraph("Cluster profiles are written to results.json. Read the figures together with the profile table: geographic centroids shown in degrees are descriptive summaries, and longitude means can be misleading across the dateline.", styles["BodyText"]),
                  Image(str(OUT / "cluster_maps.png"), width=7.1*inch, height=2.84*inch),
                  Image(str(OUT / "magnitude_depth.png"), width=6.7*inch, height=2.8*inch),
                  PageBreak(), Paragraph("6. Discussion and limitations", styles["Heading1"]),
                  Paragraph("Silhouette values measure geometric separation under the chosen scaled features and distance geometry. They do not establish geological meaning or predictive value. Cluster labels are arbitrary; numeric label 0 in one method has no inherent relation to label 0 in the other. Compare distributions and maps, not label numbers.", styles["BodyText"]),
                  Paragraph("The M≥5 threshold excludes smaller events and creates a selected sample. Catalog locations, depths, and magnitudes have measurement uncertainty and uneven detection completeness, especially across time and regions. Standardization assigns comparable variance to location, magnitude, and depth, an analyst choice that affects results. K-Means favors compact groups; Ward also favors variance-minimizing merges and both can struggle with elongated seismic belts. Silhouette uses a fixed random subsample when the catalog is large. No clustering method here infers causal mechanisms or predicts future earthquakes.", styles["BodyText"]),
                  Paragraph("7. Conclusion", styles["Heading1"]),
                  Paragraph("The two methods provide complementary descriptive partitions of the same scaled event sample. Use the silhouette scores, cluster profiles, and maps jointly to discuss separation and spatial/magnitude patterns. Conclusions should stay within this specific catalog window and feature design.", styles["BodyText"]),
                  Paragraph("8. Reproducibility and references", styles["Heading1"]),
                  Paragraph(f"Run `python earthquake_project.py` with internet access and the packages in requirements.txt. The exact query is recorded in results.json. USGS ComCat FDSN Event Web Service: https://earthquake.usgs.gov/fdsnws/event/1/ (accessed 6 December 2026). USGS earthquake catalog search: https://earthquake.usgs.gov/earthquakes/search/.", styles["BodyText"])])
    doc.build(story)

if __name__ == "__main__":
    main()
