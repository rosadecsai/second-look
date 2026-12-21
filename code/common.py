"""Shared helpers for the analysis scripts.

The analysis was first run as a sequence of notebook cells that kept their working
tables in a cache folder.  `load(name)` returns, under the name of each of those
working files, the same object rebuilt from the tables in data/, so that the
analysis code below runs as it was written.  Results are written to output/.
"""
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "output")
os.makedirs(OUT, exist_ok=True)

# similarity bands of the later-acceptance table (left-closed intervals of the cosine)
BANDS = [0.0, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 1.01]


def read(name, index_col=None):
    """Read one table of data/ ("NA" marks a missing value; an empty field is an empty string)."""
    df = pd.read_csv(os.path.join(DATA, name), keep_default_na=False, na_values=["NA"], index_col=index_col)
    if index_col == "_row":
        df.index.name = None
    return df


def later_acceptance():
    M = read("later_acceptance.csv.gz")
    M["band"] = pd.cut(M["cos"], bins=BANDS, right=False)
    return M


def load(name):
    """The working table that the original analysis stored as `name`, rebuilt from data/."""
    if name == "audit_res4.pkl":
        return {"M": later_acceptance()}
    if name == "openalex_final_join.pkl":
        return {"j": read("citations_2021_2024.csv.gz"), "t5": read("citations_2025.csv.gz", "_row")}
    if name == "openalex_prelim_join.pkl":
        return {"j": read("citations_2021_2024_preliminary.csv.gz"), "t5": read("citations_2025_preliminary.csv.gz", "_row")}
    if name == "rev_long.pkl":
        return {2024: read("reviews_2024.csv.gz"), 2025: read("reviews_2025.csv.gz")}
    if name == "audit_tab.pkl":
        return {"TAB": {y: read(f"iclr_{y}.csv.gz", "id") for y in range(2021, 2026)}}
    if name == "controls_v14.pkl":
        return read("controls.csv.gz")
    raise KeyError(f"{name} is not among the tables in data/")
