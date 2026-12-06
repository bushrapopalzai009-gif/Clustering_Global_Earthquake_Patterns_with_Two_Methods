"""Polished Streamlit dashboard for the DS-A34 earthquake clustering project."""
from datetime import date
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd
import plotly.express as px
import streamlit as st

from download_dataset import download_dataset
from earthquake_analysis import (API_DOCS, CATALOG_URL, METHODS, build_pdf,
                                 cluster_profile_frame, figure_png, load_events,
                                 make_figures, run_analysis)

ROOT = Path(__file__).resolve().parent
SAVED_CSV = ROOT / "data" / "usgs_earthquakes_2024_m5plus.csv"
SAVED_META = ROOT / "data" / "usgs_earthquakes_2024_m5plus_metadata.json"
DEFAULT_SAMPLE = (date(2024, 1, 1), date(2025, 1, 1), 5.0)

st.set_page_config(page_title="Seismic Patterns | DS-A34", page_icon="🌍", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
html, body, [class*="css"] {font-family:'DM Sans',sans-serif}
h1,h2,h3 {font-family:'Manrope',sans-serif; letter-spacing:-.035em}
.block-container {padding-top:1.5rem; padding-bottom:3rem; max-width:1500px}
[data-testid="stSidebar"] {background:linear-gradient(180deg,#10283d 0%,#163a52 100%)}
[data-testid="stSidebar"] * {color:#eef6fa}
.hero {padding:1.5rem 1.8rem; border:1px solid #dce7ec; border-radius:18px;
 background:linear-gradient(110deg,#f1f8f8,#f4f7fb 62%,#fff); margin-bottom:1rem}
.eyebrow {font-size:.75rem;text-transform:uppercase;letter-spacing:.14em;color:#168b83;font-weight:700}
.muted {color:#607384;font-size:.92rem}
div[data-testid="stMetric"] {background:white;border:1px solid #e3ebef;padding:1rem 1.1rem;border-radius:14px;box-shadow:0 3px 12px #10283d08}
.stDownloadButton button {border-radius:10px;font-weight:600}
</style>
""", unsafe_allow_html=True)

st.sidebar.markdown("## 🌍 Seismic Patterns")
st.sidebar.caption("DATA MINING · DS-A34")
page = st.sidebar.radio("NAVIGATION", ["Overview", "Explore events", "Compare clusters", "Methodology & viva"], label_visibility="collapsed")
st.sidebar.divider()
st.sidebar.markdown("**Project owner**  \nBushra Popalzai · 24PWDSC0161")
st.sidebar.markdown("**Analysis scope**  \nDescriptive only · no predictions")

with st.sidebar.expander("Dataset & model settings", expanded=True):
    uploaded = st.file_uploader("Use a local event CSV", type=["csv"], help="Required fields: latitude, longitude, depth_km, magnitude. event_id is recommended.")
    date_col1, date_col2 = st.columns(2)
    start = date_col1.date_input("Start (UTC)", date(2024, 1, 1))
    end = date_col2.date_input("End (exclusive)", date(2025, 1, 1))
    min_mag = st.number_input("Minimum magnitude", min_value=-2.0, max_value=9.0, value=5.0, step=.5)
    k = st.slider("Clusters (k)", 2, 8, 4)
    sample_n = st.slider("Silhouette sample", 100, 3000, 1500, 100)
    refresh = st.button("↻ Sync default sample from USGS", use_container_width=True, type="primary")

if "raw_events" not in st.session_state or refresh or uploaded is not None:
    try:
        with st.spinner("Loading catalog events and preparing the analysis…"):
            local_default = (uploaded is None and not refresh and
                             (start, end, float(min_mag)) == DEFAULT_SAMPLE and SAVED_CSV.exists())
            retrieved_utc = None
            if uploaded is not None:
                raw, source = load_events(uploaded=uploaded)
            elif local_default:
                raw, _ = load_events(uploaded=SAVED_CSV)
                local_metadata = json.loads(SAVED_META.read_text(encoding="utf-8")) if SAVED_META.exists() else {}
                source = local_metadata.get("query_url", "Saved USGS CSV snapshot")
                retrieved_utc = local_metadata.get("retrieved_utc")
            else:
                end_inclusive = pd.Timestamp(end) - pd.Timedelta(seconds=1)
                params = {"format":"geojson", "starttime":start.isoformat(), "endtime":end_inclusive.strftime("%Y-%m-%dT%H:%M:%S"),
                          "minmagnitude":float(min_mag), "eventtype":"earthquake", "orderby":"time"}
                if (start, end, float(min_mag)) == DEFAULT_SAMPLE:
                    local_metadata = download_dataset(params=params)
                    raw, _ = load_events(uploaded=SAVED_CSV)
                    source = local_metadata["query_url"]
                    retrieved_utc = local_metadata["retrieved_utc"]
                else:
                    raw, source = load_events(params=params)
                    retrieved_utc = pd.Timestamp.now(tz="UTC").isoformat()
            df, summary = run_analysis(raw, k=k, silhouette_sample=sample_n)
            summary["query_url"] = source
            summary["sample_description"] = (f"Uploaded event CSV ({len(raw):,} rows)" if uploaded is not None
                                             else f"Global USGS earthquakes · {start} to {end} · magnitude ≥ {min_mag:g}")
            st.session_state.update(raw_events=raw, source=source, retrieved_utc=retrieved_utc,
                                    query_params=(start,end,min_mag), analysis_params=(k, sample_n, start, end, min_mag))
            st.session_state.analysis_df, st.session_state.summary = df, summary
    except Exception as exc:
        st.error(f"Could not prepare the dataset: {exc}")
        st.info("Check the internet connection or upload a CSV with latitude, longitude, depth_km, and magnitude columns.")
        st.stop()
elif st.session_state.get("analysis_params") != (k, sample_n, start, end, min_mag):
    try:
        with st.spinner("Recomputing clusters with the selected settings…"):
            if st.session_state.get("query_params") != (start,end,min_mag) and uploaded is None:
                local_default = ((start, end, float(min_mag)) == DEFAULT_SAMPLE and SAVED_CSV.exists())
                if local_default:
                    raw, _ = load_events(uploaded=SAVED_CSV)
                    local_metadata = json.loads(SAVED_META.read_text(encoding="utf-8")) if SAVED_META.exists() else {}
                    source = local_metadata.get("query_url", "Saved USGS CSV snapshot")
                    retrieved = local_metadata.get("retrieved_utc")
                else:
                    end_inclusive = pd.Timestamp(end) - pd.Timedelta(seconds=1)
                    params = {"format":"geojson", "starttime":start.isoformat(), "endtime":end_inclusive.strftime("%Y-%m-%dT%H:%M:%S"),
                              "minmagnitude":float(min_mag), "eventtype":"earthquake", "orderby":"time"}
                    raw, source = load_events(params=params)
                    retrieved = pd.Timestamp.now(tz="UTC").isoformat()
                st.session_state.raw_events, st.session_state.source = raw, source
                st.session_state.retrieved_utc = retrieved
                st.session_state.query_params = (start,end,min_mag)
            df, summary = run_analysis(st.session_state.raw_events, k=k, silhouette_sample=sample_n)
            summary["query_url"] = st.session_state.source
            summary["sample_description"] = (f"Uploaded event CSV ({len(st.session_state.raw_events):,} rows)" if uploaded is not None
                                             else f"Global USGS earthquakes · {start} to {end} · magnitude ≥ {min_mag:g}")
            st.session_state.analysis_df, st.session_state.summary = df, summary
            st.session_state.analysis_params = (k, sample_n, start, end, min_mag)
    except Exception as exc:
        st.error(str(exc)); st.stop()

df, summary = st.session_state.analysis_df, st.session_state.summary
if page == "Overview":
    st.markdown("<div class='hero'><div class='eyebrow'>USGS ComCat · Exploratory data mining</div><h1>Global earthquake patterns</h1><div class='muted'>A transparent comparison of K-Means and Ward hierarchical clustering across location, magnitude and depth.</div></div>", unsafe_allow_html=True)
    audit=summary["audit"]
    excluded=max(0, int(audit["rows_received"])-int(audit["rows_used"]))
    cards=st.columns(4)
    cards[0].metric("Events fetched",f"{audit['rows_received']:,}")
    cards[1].metric("Events analyzed",f"{len(df):,}")
    cards[2].metric("Excluded in cleaning",f"{excluded:,}")
    cards[3].metric("Mean magnitude",f"{df.magnitude.mean():.2f}")
    cards=st.columns(4)
    cards[0].metric("Median depth",f"{df.depth_km.median():.1f} km")
    cards[1].metric("Largest magnitude",f"{df.magnitude.max():.2f}")
    cards[2].metric("K-Means silhouette",f"{summary['silhouette_scores']['kmeans_cluster']:.3f}")
    cards[3].metric("Ward silhouette",f"{summary['silhouette_scores']['hierarchical_cluster']:.3f}")
    sync=st.session_state.get("retrieved_utc") or summary["generated_utc"]
    origin="Uploaded CSV" if str(summary["query_url"]).startswith("User-uploaded") else "USGS ComCat"
    st.caption(f"Source: {origin}  ·  Data synced: {sync}  ·  Analysis seed: 42  ·  k={summary['cluster_count']}")
    st.subheader("Project charts · synchronized to the selected sample")
    chart_method=st.selectbox("Cluster labels",list(METHODS),key="overview_map")
    cluster_col=METHODS[chart_method]
    chart_df=df.copy()
    chart_df[cluster_col]=chart_df[cluster_col].astype(str)
    left,right=st.columns([1.2,1])
    with left:
        st.markdown("#### Global event map")
        fig=px.scatter_geo(chart_df,lat="latitude",lon="longitude",color=cluster_col,
                           hover_data={"place":True,"magnitude":":.1f","depth_km":":.1f","latitude":False,"longitude":False},
                           color_discrete_sequence=px.colors.qualitative.Safe, projection="natural earth", opacity=.76)
        fig.update_layout(height=480, margin=dict(l=0,r=0,t=8,b=0), geo=dict(showland=True,landcolor="#eef2ef",showocean=True,oceancolor="#f4f8fa",showcoastlines=True,coastlinecolor="#cbd7dd"), paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig,use_container_width=True)
    with right:
        st.markdown("#### Magnitude distribution")
        fig=px.histogram(chart_df,x="magnitude",color=cluster_col,nbins=24,barmode="overlay",opacity=.72,
                         color_discrete_sequence=px.colors.qualitative.Safe)
        fig.update_layout(height=330,margin=dict(l=4,r=4,t=12,b=4),paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="white",xaxis_title="Magnitude",yaxis_title="Events")
        st.plotly_chart(fig,use_container_width=True)
        st.markdown("#### Depth distribution")
        fig=px.violin(chart_df,x=cluster_col,y="depth_km",color=cluster_col,box=True,points=False,
                      color_discrete_sequence=px.colors.qualitative.Safe)
        fig.update_layout(showlegend=False,height=330,margin=dict(l=4,r=4,t=8,b=4),paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="white",xaxis_title="Assigned cluster",yaxis_title="Depth (km)")
        st.plotly_chart(fig,use_container_width=True)
    left,right=st.columns(2)
    with left:
        st.markdown("#### Magnitude vs depth by cluster")
        fig=px.scatter(chart_df,x="magnitude",y="depth_km",color=cluster_col,hover_data=["place","time"],
                       color_discrete_sequence=px.colors.qualitative.Safe,opacity=.68)
        fig.update_layout(height=390,margin=dict(l=4,r=4,t=8,b=4),paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="white")
        st.plotly_chart(fig,use_container_width=True)
    with right:
        st.markdown("#### Event counts over time")
        dated=df.assign(month=pd.to_datetime(df.time,utc=True,errors="coerce").dt.to_period("M").astype("string"))
        monthly=dated.dropna(subset=["month"]).groupby("month",as_index=False).size().rename(columns={"size":"events"})
        if monthly.empty:
            st.info("Upload event times to view the monthly event-count chart.")
        else:
            fig=px.line(monthly,x="month",y="events",markers=True,color_discrete_sequence=["#15998d"])
            fig.update_layout(height=390,margin=dict(l=4,r=4,t=8,b=4),paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="white",xaxis_title="Month (UTC)",yaxis_title="Catalog events")
            st.plotly_chart(fig,use_container_width=True)
    score_df=pd.DataFrame({"Method":list(METHODS),"Silhouette":[summary["silhouette_scores"][c] for c in METHODS.values()]})
    sizes=pd.concat([df[col].value_counts().rename_axis("cluster").reset_index(name="events").assign(method=method)
                     for method,col in METHODS.items()],ignore_index=True)
    left,right=st.columns(2)
    with left:
        st.markdown("#### Cluster-size comparison")
        sizes["cluster"]=sizes["cluster"].astype(str)
        fig=px.bar(sizes,x="cluster",y="events",color="method",barmode="group",text_auto=True,
                   color_discrete_sequence=["#169e91","#5585a1"])
        fig.update_layout(height=360,margin=dict(l=4,r=4,t=8,b=4),paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="white",xaxis_title="Cluster ID (method-specific)")
        st.plotly_chart(fig,use_container_width=True)
    with right:
        st.markdown("#### Silhouette · internal separation metric")
        fig=px.bar(score_df,x="Method",y="Silhouette",color="Method",text_auto=".3f",
                   color_discrete_sequence=["#169e91","#5585a1"])
        fig.update_layout(showlegend=False,height=360,margin=dict(l=4,r=4,t=8,b=4),paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="white")
        st.plotly_chart(fig,use_container_width=True)
    st.warning("Descriptive grouping only. Clusters are not tectonic classes, hazard estimates, or forecasts.")

elif page == "Explore events":
    st.title("Explore the event sample")
    st.caption("Filter for inspection. The model labels shown below are from the complete selected dataset.")
    c1,c2,c3=st.columns(3)
    mag_range=c1.slider("Magnitude range",float(df.magnitude.min()),float(df.magnitude.max()),(float(df.magnitude.min()),float(df.magnitude.max())))
    depth_range=c2.slider("Depth range (km)",float(df.depth_km.min()),float(df.depth_km.max()),(float(df.depth_km.min()),float(df.depth_km.max())))
    method=c3.selectbox("Color by cluster",list(METHODS),key="events_method")
    sub=df[df.magnitude.between(*mag_range)&df.depth_km.between(*depth_range)]
    st.metric("Rows in current view",f"{len(sub):,}")
    col=METHODS[method]
    fig=px.scatter_geo(sub,lat="latitude",lon="longitude",color=col,size="magnitude",size_max=13,
                       hover_data=["event_id","place","time","magnitude","depth_km"],projection="natural earth",opacity=.75)
    fig.update_layout(height=520,margin=dict(l=0,r=0,t=5,b=0),geo=dict(showland=True,landcolor="#eff3f0",showocean=True,oceancolor="#f4f8fa"))
    st.plotly_chart(fig,use_container_width=True)
    st.dataframe(sub.drop(columns=["x","y","z"],errors="ignore"),use_container_width=True,height=360)
    st.download_button("⬇ Export filtered CSV",sub.to_csv(index=False).encode("utf-8"),"earthquake_events_filtered.csv","text/csv")

elif page == "Compare clusters":
    st.title("Compare the two partitions")
    st.caption("Cluster numbers are arbitrary within each method. Compare distributions and profiles, not matching label numbers.")
    p1,p2=st.columns(2)
    for container,(method,col) in zip((p1,p2),METHODS.items()):
        with container:
            container.subheader(method)
            fig=px.scatter(df,x="magnitude",y="depth_km",color=col,hover_data=["place","latitude","longitude"],opacity=.64)
            fig.update_layout(height=420,margin=dict(l=3,r=3,t=5,b=5),xaxis_title="Magnitude",yaxis_title="Depth (km)")
            st.plotly_chart(fig,use_container_width=True)
            st.metric("Silhouette",f"{summary['silhouette_scores'][col]:.4f}")
    st.subheader("Cluster profiles")
    profiles=cluster_profile_frame(summary)
    st.dataframe(profiles,use_container_width=True,hide_index=True)
    st.subheader("Exports")
    left,right,third=st.columns(3)
    left.download_button("⬇ Download full clustered dataset (CSV)",df.to_csv(index=False).encode("utf-8"),"earthquake_events_clustered.csv","text/csv",use_container_width=True)
    right.download_button("⬇ Download analysis summary (JSON)",json.dumps(summary,indent=2).encode("utf-8"),"earthquake_cluster_results.json","application/json",use_container_width=True)
    chart_archive=BytesIO()
    with ZipFile(chart_archive,"w",ZIP_DEFLATED) as archive:
        for name, fig in make_figures(df).items():
            archive.writestr(f"{name}.png",figure_png(fig).getvalue())
            import matplotlib.pyplot as plt
            plt.close(fig)
    third.download_button("⬇ Download chart pack (PNG)",chart_archive.getvalue(),"earthquake_charts.zip","application/zip",use_container_width=True)
    with st.spinner("Preparing the formatted project report…"):
        try: pdf=build_pdf(df,summary).getvalue()
        except Exception as exc: pdf=None; st.error(f"PDF generation failed: {exc}")
    if pdf: st.download_button("⬇ Download formatted PDF report",pdf,"DS-A34_Earthquake_Clustering_Report.pdf","application/pdf",type="primary")

else:
    st.title("Methodology & viva guide")
    st.markdown("### Problem and scope\nCompare K-Means with Ward hierarchical clustering on a documented sample of global USGS events. Describe spatial and magnitude-related patterns; do not forecast.")
    with st.expander("Data source and variables",expanded=True):
        st.markdown(f"The default sample is global USGS ComCat, 2024, minimum magnitude 5.0. The FDSN query and its timestamp are recorded in the JSON export. [Catalog search]({CATALOG_URL}) · [API documentation]({API_DOCS}).")
        st.markdown("Features: spherical location coordinates x/y/z, magnitude, and depth (km). ID, place, and event time are retained for inspection, not used to form clusters.")
    with st.expander("Preprocessing and feature scaling"):
        st.markdown("Duplicate event IDs and rows missing required numeric values are removed. Coordinate bounds are checked. Latitude/longitude are mapped onto the unit sphere to reduce the antimeridian discontinuity. StandardScaler z-scores all five features. Magnitude and depth extremes are retained.")
    with st.expander("Algorithms and evaluation"):
        st.markdown("**K-Means** iteratively assigns observations to their nearest centroid and minimizes within-cluster squared distance. **Ward agglomerative** repeatedly merges groups to minimize the increase in within-cluster variance. Both use the same k and scaled features. Silhouette compares within-cluster distance with distance to the nearest other group; higher indicates better geometric separation under this representation.")
    with st.expander("Limitations to state in the report and viva",expanded=True):
        st.markdown("Magnitude threshold excludes smaller earthquakes; catalog completeness and measurement uncertainty vary; scaling weights and k are analyst choices; both algorithms favor compact groups; silhouette is an internal metric on a fixed-seed sample. These clusters do not represent validated tectonic classes, causal mechanisms, hazard, or prediction.")
    st.subheader("Viva check")
    st.write("Can you explain why event time is excluded, how the unit-sphere coordinates handle ±180° longitude, what silhouette values mean, and why a cluster ID has no meaning across methods?")
    path=Path("earthquake_clustering.ipynb")
    if path.exists(): st.download_button("⬇ Download detailed Jupyter notebook",path.read_bytes(),path.name,"application/x-ipynb+json")

