"""
DS-A34 Earthquake Clustering Project — main entry point.

Usage:
    python main.py            → launches the Streamlit dashboard (default)
    python main.py --cli      → runs the command-line analysis and saves outputs
    python main.py --notebook → opens the Jupyter notebook
"""
import sys
import subprocess
from pathlib import Path

BASE = Path(__file__).parent


def run_dashboard():
    print("Starting Streamlit dashboard at http://localhost:8501 ...")
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(BASE / "app.py")], check=True)


def run_cli():
    print("Running command-line analysis ...")
    subprocess.run([sys.executable, str(BASE / "earthquake_project.py")], check=True)


def run_notebook():
    print("Opening Jupyter notebook ...")
    subprocess.run([sys.executable, "-m", "jupyter", "notebook", str(BASE / "earthquake_clustering.ipynb")], check=True)


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "--dashboard"

    if arg == "--cli":
        run_cli()
    elif arg == "--notebook":
        run_notebook()
    else:
        run_dashboard()
