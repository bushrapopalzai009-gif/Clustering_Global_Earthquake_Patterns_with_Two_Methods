"""Shared data, clustering, visualization, and reporting functions.

The fixed default sample is the 2024 USGS ComCat catalogue, magnitude >= 5.
All analysis is descriptive and must not be read as an earthquake forecast.
"""
from __future__ import annotations

import io
import json
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

API = "https://earthquake.usgs.gov/fdsnws/event/1/query?"
CATALOG_URL = "https://earthquake.usgs.gov/earthquakes/search/"
API_DOCS = "https://earthquake.usgs.gov/fdsnws/event/1/"
DEFAULT_QUERY = {
    "format": "geojson", "starttime": "2024-01-01", "endtime": "2024-12-31T23:59:59",
    "minmagnitude": 5.0, "eventtype": "earthquake", "orderby": "time",
}
FEATURES = ["x", "y", "z", "magnitude", "depth_km"]
METHODS = {"K-Means": "kmeans_cluster", "Hierarchical (Ward)": "hierarchical_cluster"}


def query_url(params=None):
    return API + urllib.parse.urlencode(params or DEFAULT_QUERY)


def load_events(params=None, uploaded=None):
    """Load a CSV upload or query USGS and return normalized raw event fields."""
    if uploaded is not None:
        frame = pd.read_csv(uploaded)
        aliases = {"id": "event_id", "mag": "magnitude", "depth": "depth_km", "lat": "latitude", "lon": "longitude"}
        frame = frame.rename(columns={k: v for k, v in aliases.items() if k in frame.columns and v not in frame.columns})
        required = {"latitude", "longitude", "depth_km", "magnitude"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError("CSV missing required columns: " + ", ".join(sorted(missing)))
        if "event_id" not in frame:
            frame["event_id"] = [f"uploaded-{i}" for i in range(len(frame))]
        if "time" not in frame:
            frame["time"] = pd.NaT
        if "place" not in frame:
            frame["place"] = ""
        return frame, "User-uploaded CSV"

    url = query_url(params)
    request = urllib.request.Request(url, headers={"User-Agent": "DS-A34-Earthquake-Clustering/1.0 (educational project)"})
    with urllib.request.urlopen(request, timeout=90) as response:
        payload = json.load(response)
    rows = []
    for feature in payload.get("features", []):
        props = feature.get("properties", {})
        coords = feature.get("geometry", {}).get("coordinates", [None, None, None])
        rows.append({
            "event_id": feature.get("id"), "time": props.get("time"),
            "longitude": coords[0], "latitude": coords[1], "depth_km": coords[2],
            "magnitude": props.get("mag"), "place": props.get("place", ""),
            "mag_type": props.get("magType"), "status": props.get("status"),
        })
    if not rows:
        raise ValueError("The USGS query returned no events. Check the query or service status.")
    df = pd.DataFrame(rows)
    df["time"] = pd.to_datetime(df["time"], unit="ms", utc=True)
    return df, url


def prepare_events(raw):
    """Document duplicate/missing checks; preserve substantive extremes."""
    df = raw.copy()
    before = len(df)
    duplicate_ids = int(df.duplicated("event_id").sum()) if "event_id" in df else 0
    df = df.drop_duplicates("event_id").copy() if "event_id" in df else df.drop_duplicates().copy()
    required = ["latitude", "longitude", "depth_km", "magnitude"]
    for column in required:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    missing_rows = int(df[required].isna().any(axis=1).sum())
    df = df.dropna(subset=required).copy()
    df = df[df.latitude.between(-90, 90) & df.longitude.between(-180, 180)].copy()
    if len(df) < 4:
        raise ValueError("At least four complete events are needed for four-cluster analysis.")
    lat, lon = np.radians(df.latitude), np.radians(df.longitude)
    df["x"], df["y"], df["z"] = np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)
    audit = {"rows_received": before, "duplicate_rows_removed": duplicate_ids,
             "rows_missing_required_values": missing_rows, "rows_used": int(len(df)),
             "magnitude_outliers_removed": 0, "depth_outliers_removed": 0}
    return df.reset_index(drop=True), audit


def run_analysis(raw, k=4, silhouette_sample=1500, random_state=42):
    """Scale features and compare K-Means and Ward agglomerative clustering."""
    df, audit = prepare_events(raw)
    k = int(k)
    if not 2 <= k < len(df):
        raise ValueError("Choose a cluster count from 2 up to one less than the row count.")
    scaler = StandardScaler()
    X = scaler.fit_transform(df[FEATURES])
    df["kmeans_cluster"] = KMeans(n_clusters=k, n_init=20, random_state=random_state).fit_predict(X)
    df["hierarchical_cluster"] = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
    sample_n = min(int(silhouette_sample), len(df))
    sample_ix = np.random.default_rng(random_state).choice(len(df), size=sample_n, replace=False)
    scores = {col: float(silhouette_score(X[sample_ix], df[col].to_numpy()[sample_ix])) for col in METHODS.values()}
    profiles = {}
    for method, col in METHODS.items():
        profiles[method] = df.groupby(col).agg(
            event_count=("event_id", "count"), mean_magnitude=("magnitude", "mean"),
            median_magnitude=("magnitude", "median"), mean_depth_km=("depth_km", "mean"),
            median_depth_km=("depth_km", "median"), mean_latitude=("latitude", "mean"),
            mean_longitude=("longitude", "mean")).round(3).to_dict(orient="index")
    summary = {
        "query_url": None, "records_returned": audit["rows_received"], "records_used": len(df),
        "audit": audit, "feature_columns": FEATURES, "scaling": "StandardScaler (z-score)",
        "cluster_count": k, "linkage": "Ward", "silhouette_subsample_size": sample_n,
        "silhouette_random_seed": random_state, "silhouette_scores": scores,
        "cluster_profiles": profiles,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
    }
    return df, summary


def make_figures(df):
    """Return portable matplotlib figure objects used by the app and PDF."""
    maps, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for ax, (name, col) in zip(axes, METHODS.items()):
        ax.scatter(df.longitude, df.latitude, c=df[col], cmap="tab10", s=13, alpha=.72, linewidths=0)
        ax.set(xlim=(-180, 180), ylim=(-90, 90), xlabel="Longitude (°)", ylabel="Latitude (°)", title=name)
        ax.grid(alpha=.18)
    maps.suptitle("Global earthquake locations by assigned cluster", fontsize=14, fontweight="bold")
    md, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for ax, (name, col) in zip(axes, METHODS.items()):
        for group, g in df.groupby(col):
            ax.scatter(g.magnitude, g.depth_km, s=13, alpha=.52, label=f"Group {group}")
        ax.set(xlabel="Magnitude", ylabel="Depth (km)", title=name)
        ax.grid(alpha=.18); ax.legend(fontsize=8, ncol=2)
    md.suptitle("Magnitude and depth by cluster", fontsize=14, fontweight="bold")
    hist, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
    ax.hist(df.magnitude, bins=min(24, max(8, int(np.sqrt(len(df))))), color="#18a999", edgecolor="white")
    ax.set(title="Magnitude distribution in the selected sample", xlabel="Magnitude", ylabel="Event count")
    ax.grid(axis="y", alpha=.18)
    return {"cluster_maps": maps, "magnitude_depth": md, "magnitude_distribution": hist}


def figure_png(fig, dpi=160):
    stream = io.BytesIO(); fig.savefig(stream, format="png", dpi=dpi, bbox_inches="tight"); stream.seek(0)
    return stream


def cluster_profile_frame(summary):
    rows = []
    for method, groups in summary["cluster_profiles"].items():
        for cluster, values in groups.items():
            rows.append({"method": method, "cluster": cluster, **values})
    return pd.DataFrame(rows)


def build_pdf(df, summary, title="Earthquake Clustering Project Report", target_pages=25):
    """Generate an evidence-backed, student-editable report of about 25 pages.

    Each chapter is deliberately given room for interpretation and viva notes;
    observations are computed from the supplied data, never prefilled guesses.
    """
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image, KeepTogether
    from xml.sax.saxutils import escape

    buf = io.BytesIO()
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="CoverTitle", parent=styles["Title"], fontSize=27, leading=34, textColor=colors.HexColor("#12304A"), alignment=TA_CENTER, spaceAfter=18))
    styles.add(ParagraphStyle(name="SmallText", parent=styles["BodyText"], fontSize=8.5, leading=12, textColor=colors.HexColor("#526273")))
    styles.add(ParagraphStyle(name="Callout", parent=styles["BodyText"], borderColor=colors.HexColor("#1AAE9F"), borderWidth=1, borderPadding=9, backColor=colors.HexColor("#EFF9F8"), spaceBefore=6, spaceAfter=10))
    doc = SimpleDocTemplate(buf, pagesize=A4, rightMargin=19*mm, leftMargin=19*mm, topMargin=18*mm, bottomMargin=18*mm, title=title, author="Bushra Popalzai")
    story = []
    def P(text, style="BodyText"):
        story.append(Paragraph(text, styles[style]))
    def H(text): P(text, "Heading1")
    def page(title_, paras, note=None):
        H(title_)
        for text in paras: P(text)
        if note: P("<b>Viva / interpretation note:</b> " + note, "Callout")
        story.append(PageBreak())
    def footer(canvas, document):
        canvas.saveState(); canvas.setStrokeColor(colors.HexColor("#D8E2E9")); canvas.line(19*mm, 13*mm, 191*mm, 13*mm)
        canvas.setFont("Helvetica", 8); canvas.setFillColor(colors.HexColor("#607182"))
        canvas.drawString(19*mm, 8*mm, "DS-A34 · Descriptive clustering · USGS ComCat")
        canvas.drawRightString(191*mm, 8*mm, f"{document.page}"); canvas.restoreState()
    # Cover
    story += [Spacer(1, 35*mm), Paragraph("CLUSTERING GLOBAL<br/>EARTHQUAKE PATTERNS", styles["CoverTitle"]),
              Paragraph("A descriptive comparison of K-Means and Ward hierarchical clustering", styles["Heading2"]), Spacer(1, 10*mm)]
    cover = [["STUDENT", "Bushra Popalzai"], ["REGISTRATION", "24PWDSC0161"], ["PROJECT", "DS-A34 · Data Mining"],
             ["PROGRAM", "BS Artificial Intelligence & Data Science · Semester 5"], ["SAMPLE", summary.get("sample_description", "USGS ComCat · 2024 · magnitude ≥ 5.0")],
             ["EVENTS ANALYZED", f"{len(df):,}"], ["REPORT GENERATED", datetime.now().strftime("%d %B %Y")]]
    t = Table(cover, colWidths=[42*mm, 112*mm]); t.setStyle(TableStyle([
        ("BACKGROUND", (0,0),(0,-1),colors.HexColor("#12304A")), ("TEXTCOLOR",(0,0),(0,-1),colors.white),
        ("FONTNAME",(0,0),(0,-1),"Helvetica-Bold"),("GRID",(0,0),(-1,-1),.4,colors.HexColor("#D7E0E7")),
        ("BACKGROUND",(1,0),(1,-1),colors.HexColor("#F3F7FA")),("VALIGN",(0,0),(-1,-1),"MIDDLE"),
        ("FONTSIZE",(0,0),(-1,-1),9),("TOPPADDING",(0,0),(-1,-1),8),("BOTTOMPADDING",(0,0),(-1,-1),8)]))
    story += [t, Spacer(1, 14*mm), Paragraph("This project describes a recorded sample. It does not predict earthquakes, estimate hazard, or identify tectonic causes.", styles["Callout"]),
              Spacer(1, 12*mm), Paragraph("Final Individual Project · Data Mining · Submission date: 20 December 2026", styles["SmallText"]), PageBreak()]
    page("Report map and reading guide", ["This report is organized as a project submission and viva companion. Pages introduce the question, source, data preparation, descriptive exploration, model mechanics, evaluation, interpretation, limitations, reproducibility, and oral defense.",
          "Replace any student reflection prompts with your own explanation after running the code. Reported counts, means, silhouettes, charts, and profiles are generated from the data currently loaded by the app or script.",
          "Navigation: introductory chapters 1–5; methodology and implementation 6–12; results and discussion 13–18; limitations and closing chapters 19–21; technical and viva appendices 22–25."],
         "Explain how the selected sample differs from all earthquakes, and why this is an exploratory data mining task.")
    page("1. Introduction", ["Earthquake catalogues contain event times, locations, depths, magnitudes, and descriptive metadata. Clustering is an unsupervised learning task: it groups observations by a chosen distance representation without a supplied target label.",
          "This project compares two common approaches on a global sample. The intended contribution is a reproducible workflow and a careful description of how the chosen feature design partitions the records.",
          "A cluster is a mathematical grouping under a model and representation. It is not automatically a fault, tectonic plate, physical event family, or hazard category."],
         "Define unsupervised learning and distinguish it from classification.")
    page("2. Problem statement", ["The project asks: how do K-Means and Ward hierarchical clustering partition a documented set of global USGS earthquake events when location, magnitude, and depth are represented and scaled consistently?",
          "A secondary question is whether the two partitions differ in within-cluster cohesion and between-cluster separation under the silhouette coefficient. The score provides a geometric diagnostic, not geological validation.",
          "The comparison holds the event sample, feature representation, scaling procedure, and requested cluster count fixed. This improves interpretability of the method comparison while leaving analyst choices visible."],
         "State the problem in one sentence without claiming prediction or causation.")
    page("3. Objectives and scope", ["1. Retrieve or load a documented event sample. 2. Audit identifiers, completeness, coordinate ranges, duplicates, and distributions. 3. Represent spherical location without a longitude discontinuity. 4. Standardize location, magnitude, and depth features.",
          "5. Fit K-Means and Ward agglomerative clustering using the same k. 6. Compare silhouette values and descriptive profiles. 7. Communicate maps and magnitude/depth patterns. 8. Explain uncertainty, limitations, and the boundary between clustering and prediction.",
          "Scope is limited to the selected catalogue records and analysis settings. No future time period is forecast and no seismic risk is calculated."],
         "Which objective is addressed by the silhouette score, and which objectives require visual inspection?")
    page("4. Dataset source and provenance", [f"The analyzed sample is {escape(summary.get('sample_description', 'global USGS ComCat events, 2024, magnitude ≥ 5.0'))}. Records returned: {summary['records_returned']:,}; records used: {summary['records_used']:,}.",
          f"The exact API request is preserved in project metadata. API query: <link href='{escape(summary.get('query_url') or '')}' color='blue'>open exact query</link>. Catalog search: <link href='{CATALOG_URL}' color='blue'>USGS search</link>. FDSN API documentation: <link href='{API_DOCS}' color='blue'>USGS API documentation</link>.",
          "USGS catalogue values can be revised. A later retrieval may differ from the original run; retain the exported CSV and retrieval timestamp as a snapshot for reproducibility."],
         "Why record both the source link and the exact query URL?")
    page("5. Attribute dictionary", ["event_id: catalog event identifier; time: event origin time in UTC; longitude and latitude: epicentral coordinates in degrees; depth_km: event depth in kilometers; magnitude: catalog preferred magnitude; place: human-readable location description.",
          "mag_type and status may be present in the USGS response and are retained for documentation. They are not clustering features in the default analysis. Identifiers and free-text place labels are not numeric measurements of distance.",
          "Derived x, y, z encode latitude and longitude as coordinates on the unit sphere. These are transformed features used by the models; they are not physical distances in kilometers."],
         "Name the five model features and explain why event_id is excluded.")
    page("6. Data quality audit", [f"The preparation audit found {summary['audit']['duplicate_rows_removed']:,} duplicate event IDs and {summary['audit']['rows_missing_required_values']:,} rows missing at least one required field. The final analysis contains {len(df):,} events.",
          "Rows with missing latitude, longitude, depth, or magnitude are excluded because the selected models need complete numeric features. Coordinates outside valid latitude/longitude ranges are excluded. Duplicate event IDs are removed once.",
          "Magnitude and depth extremes are retained. They may be legitimate observations and should be investigated in context instead of removed by a mechanical outlier rule."],
         "How does listwise deletion affect the analyzed sample? What would you inspect before treating an extreme value as an error?")
    page("7. Preprocessing decisions", ["The pipeline converts required fields to numeric values, removes repeated event IDs, checks missingness, and validates geographic coordinate ranges. It does not impute missing coordinates or magnitude because artificial values could distort spatial relationships.",
          "The raw magnitude and depth measurements remain in the exported table. The clustering representation uses standardized versions through a fitted StandardScaler. Standardization centers each feature and scales it to unit variance within the selected sample.",
          "If the sample or feature set changes, the means and standard deviations change. Consequently, assignments are conditional on this sample and this preprocessing pipeline."],
         "Explain what StandardScaler does using a feature mean and standard deviation.")
    page("8. Spherical coordinate encoding", ["Longitude is circular: locations at +179° and −179° are geographically close, even though their numeric difference is 358°. Treating longitude as a straight numeric axis creates an artificial seam.",
          "The project converts latitude φ and longitude λ to x = cos(φ)cos(λ), y = cos(φ)sin(λ), z = sin(φ). These values place the coordinates on a unit sphere and preserve proximity across the antimeridian more sensibly.",
          "The Earth is not a perfect sphere, and the unit-sphere representation is a feature engineering approximation. It does not account for depth-dependent geodesics or tectonic context."],
         "Why are three coordinates required instead of simply using latitude and longitude?")
    page("9. Exploratory analysis", ["Begin with row counts, data types, missing-value totals, duplicate checks, ranges, quantiles, and histograms. Plot event locations before interpreting cluster assignments to understand where the sample is concentrated.",
          "Magnitude and depth distributions are often skewed or uneven in a thresholded catalogue. Report median and spread alongside means. Event counts in the catalog describe recorded entries subject to the query and reporting process.",
          "A global scatter plot is a useful overview, but it is not a projected map. Longitude/latitude axes distort area and distance, so do not infer physical area or exact travel distance from the displayed geometry."],
         "Describe one finding from the generated magnitude distribution and one caveat about the map.")
    figs = make_figures(df)
    for title_, key, note in [("10. Spatial cluster visualization", "cluster_maps", "Describe where colors concentrate, then remember that labels are arbitrary and map projection is omitted."),
                              ("11. Magnitude and depth visualization", "magnitude_depth", "Compare distributions and overlaps; do not infer that depth or magnitude causes membership."),
                              ("12. Magnitude distribution", "magnitude_distribution", "Read this as the thresholded sample, not a complete global frequency-magnitude law.")]:
        H(title_); story.append(Image(figure_png(figs[key]), width=170*mm, height=75*mm)); P(note, "Callout"); story.append(PageBreak())
    profile = cluster_profile_frame(summary)
    page("13. K-Means method", ["K-Means initializes k centroids, assigns each point to the closest centroid, recalculates each centroid as the mean of its assigned points, and iterates until convergence. The objective is the sum of squared distances within clusters.",
          "The implementation uses k = %d, 20 initializations, and random_state = 42. Repeated initializations reduce sensitivity to one random start; the fixed seed supports reproducibility." % summary["cluster_count"],
          "K-Means works with numeric Euclidean geometry and tends to favor compact, roughly spherical groups. It can be sensitive to scaling, outliers, and the chosen k."],
         "What is a centroid, and why does scaling matter for its location?")
    page("14. Ward hierarchical clustering", ["Agglomerative clustering begins with each observation in its own group and repeatedly merges groups. Ward linkage chooses the merge with the smallest increase in within-cluster sum of squares.",
          "The dendrogram is an intuitive description of hierarchical merges, but this implementation requests a flat partition of k groups for a like-for-like comparison with K-Means. The hierarchy is not a sequence of predicted events.",
          "Ward linkage is variance-minimizing and usually uses Euclidean distances. It also favors compact groups and can be affected by scaling and outlying observations."],
         "How does agglomerative clustering differ from K-Means initialization and updating?")
    page("15. Shared model design", ["Both models receive the same rows and five standardized values: x, y, z, magnitude, and depth in kilometers. Both are asked for k = %d groups. A fixed k controls one major comparison setting." % summary["cluster_count"],
          "This design does not establish that k is optimal. Silhouette can be compared across a planned range of k values as an exploratory sensitivity check, but choosing k solely to maximize one internal score may produce an unhelpful or unstable interpretation.",
          "Cluster IDs are assigned by each algorithm independently. A K-Means cluster numbered 0 is not the same object as Ward cluster 0."],
         "What is controlled in the comparison, and what remains an analyst decision?")
    page("16. Silhouette evaluation", ["The silhouette coefficient compares a record's average distance to its own cluster with its average distance to the nearest alternative cluster. Values near 1 indicate stronger separation under the selected metric, values around 0 indicate overlap, and negative values can indicate possible misassignment.",
          "The analysis uses a fixed-seed random subset of %d observations for computational efficiency. The scores are: K-Means %.4f; Ward %.4f." % (summary["silhouette_subsample_size"], summary["silhouette_scores"]["kmeans_cluster"], summary["silhouette_scores"]["hierarchical_cluster"]),
          "Silhouette only evaluates geometry under the scaled features and Euclidean distance. It cannot establish statistical significance, tectonic meaning, stability under new samples, or forecasting utility."],
         "Which score is higher in this run? What can and cannot that difference tell you?")
    for method, score in [("K-Means",summary["silhouette_scores"]["kmeans_cluster"]),("Ward hierarchical",summary["silhouette_scores"]["hierarchical_cluster"])]:
        rows=[["Cluster","Events","Mean M","Median M","Median depth (km)"]]
        col=METHODS[method]
        for cid,g in df.groupby(col): rows.append([str(cid),str(len(g)),f"{g.magnitude.mean():.2f}",f"{g.magnitude.median():.2f}",f"{g.depth_km.median():.1f}"])
        H("17. Results: "+method); P(f"Silhouette score: <b>{score:.4f}</b>. Cluster profiles summarize this run's event counts and magnitude/depth values. These are descriptive statistics and do not label physical earthquake classes.")
        tb=Table(rows, repeatRows=1, colWidths=[22*mm,25*mm,25*mm,30*mm,43*mm]); tb.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#12304A")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),.4,colors.HexColor("#D8E2E9")),("FONTSIZE",(0,0),(-1,-1),8),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#F3F7FA")]),("ALIGN",(1,1),(-1,-1),"RIGHT")])); story += [Spacer(1,5*mm),tb,Spacer(1,5*mm)]
        P("Interpretation prompt: note the largest and smallest groups, compare median depth and magnitude, and check the map for geographic structure. Avoid claims about mechanism.", "Callout"); story.append(PageBreak())
    page("18. Cross-method comparison", ["Compare silhouette values as diagnostics under shared feature geometry. A larger value suggests stronger average geometric cohesion and separation on the evaluated sample, but should be read alongside cluster sizes, distributions, and plots.",
          "Compare partitions using profile patterns rather than numeric labels. If desired, a contingency table or adjusted Rand index can quantify assignment agreement after accounting for label permutations. Agreement is not a truth criterion: both methods can agree on an unhelpful partition.",
          "Large differences in group sizes or profiles may reflect optimization objectives and group geometry. Investigate observations near borders and sensitivity to feature design before summarizing a preferred method."],
         "Give one fair reason to prefer each method and one reason neither is universally best.")
    page("19. Discussion of spatial patterns", ["The location plot can reveal broad concentrations and sparse areas in this particular sample. A cluster may span disconnected regions because the model combines spatial coordinates with magnitude and depth in one Euclidean representation.",
          "The model has no knowledge of tectonic plates, fault geometry, or geology. Similarity in the encoded feature space should not be translated directly into a geophysical category.",
          "Geographic interpretation should mention the unit-sphere coordinates, the standardized weighting, the global map's projection limits, and the magnitude threshold."],
         "Use one actual map observation and name the evidence supporting it.")
    page("20. Discussion of magnitude and depth", ["The magnitude-depth scatter shows joint feature patterns and overlap. Cluster profiles report means and medians so skewed measurements are less likely to be summarized by a mean alone.",
          "Magnitude scales are logarithmic in physical interpretation; a numeric difference of one unit is not a simple one-unit increase in released energy. Do not treat magnitude as an interval attribute in causal statements.",
          "Depth and magnitude contribute to standardized Euclidean distance with unit variance each, alongside the three location features. This is a modeling choice, not evidence that these dimensions have equal scientific importance."],
         "Why can standardization still encode a questionable weighting choice?")
    page("21. Limitations and responsible interpretation", ["The magnitude cutoff omits smaller events. Catalog completeness, detection, magnitude estimation, depth, and location uncertainty vary across regions and time. The sample is not a uniform census of all seismic activity.",
          "The analysis uses one year, one threshold, a particular feature transformation, z-score scaling, and fixed k. K-Means and Ward prefer compact variance-based groups and may not represent elongated seismic belts. A silhouette subset adds sampling variability.",
          "There is no predictive target, temporal holdout, hazard model, causal design, or geophysical validation. Findings describe this dataset and these settings only."],
         "Name at least three limitations without turning them into unsupported claims.")
    page("22. Conclusion and future work", ["This workflow demonstrates data retrieval, preprocessing, feature engineering, scaling, two clustering algorithms, profile analysis, visualization, and an internal evaluation metric. The generated outputs give a reproducible basis for discussing how the two methods partition the selected sample.",
          "A conclusion must cite the actual scores and observed profiles from this run. It should say which partition appears more separated under silhouette if the difference supports that statement, then qualify that evidence as geometric and sample-specific.",
          "Possible extensions include sensitivity to k and magnitude cutoffs, stability across time windows, a geodesic-aware distance, map projections, robust scaling, and comparison with independently defined tectonic regions. Each extension needs a clear question and suitable validation."],
         "Write a three-sentence conclusion after inspecting the real outputs.")
    page("23. Reproducibility and run guide", ["Install the packages listed in requirements.txt. Run `python earthquake_project.py` for the command-line workflow or `streamlit run app.py` for the dashboard. Open earthquake_clustering.ipynb and run cells in order for the teaching workflow.",
          "The output directory stores the event CSV, summary JSON, plots, and generated PDF. Keep the raw snapshot, query URL, retrieval time, random seed, package versions, and settings with submitted results.",
          "For a user-uploaded CSV, include event_id if possible and numeric latitude, longitude, depth_km, and magnitude columns. Exported rows retain both model labels for inspection."],
         "Demonstrate that a second run uses the same query and random seed.")
    page("24. Viva preparation: concepts and code", ["Be ready to explain: the FDSN query parameters; why time is not a model feature; why three spatial coordinates are used; how duplicates and missing values are handled; the role of StandardScaler; K-Means objective; Ward linkage; silhouette interpretation.",
          "Trace the code path: load_events → prepare_events → run_analysis → make_figures → export. Explain the cluster labels appended to the dataframe and how the score uses the same scaled matrix as the models.",
          "Academic integrity: read and modify the code yourself, verify all results, cite USGS and software documentation, and acknowledge AI assistance in accordance with the course instructions."],
         "Practice explaining one code cell without reading from the screen.")
    page("25. Viva questions, glossary, and references", ["Questions: What makes this unsupervised? What does k control? Why might a high silhouette be misleading? How are longitude and latitude encoded? What is a limitation of using one annual sample? Why are labels arbitrary? What would you change with more time?",
          "Glossary: ComCat—USGS Comprehensive Earthquake Catalog; feature—input variable; scaling—rescaling numeric variables; centroid—mean position of a K-Means group; linkage—criterion used to merge groups; silhouette—internal cluster separation diagnostic.",
          f"References: USGS Earthquake Catalog, {CATALOG_URL}; USGS FDSN Event Web Service, {API_DOCS}; scikit-learn user guides for K-Means, AgglomerativeClustering, StandardScaler, and silhouette_score. Accessed {datetime.now().strftime('%d %B %Y')}.",
          "Submission checklist: source code, executable notebook, dataset or exact source query, this PDF report, generated charts and metrics, live demonstration, and individual viva readiness."],
         "Use this page to prepare your own answers; the student remains responsible for understanding the implementation.")
    for fig in figs.values(): plt.close(fig)
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    buf.seek(0)
    return buf


def save_outputs(df, summary, output_dir="project_outputs"):
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    summary = dict(summary); summary["query_url"] = summary.get("query_url")
    df.to_csv(out / "usgs_earthquakes_2024_m5plus_clustered.csv", index=False)
    (out / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for name, fig in make_figures(df).items():
        fig.savefig(out / f"{name}.png", dpi=180, bbox_inches="tight"); plt.close(fig)
    (out / "project_report.pdf").write_bytes(build_pdf(df, summary).read())
    return out
