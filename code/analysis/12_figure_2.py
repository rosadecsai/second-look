"""Figure 2: value of a gained point for each yardstick, without and with controls, with one
colour for each yardstick (blue: later acceptance; orange: citations; grey: chairs of 2026).

Writes output/value_of_revised_point.png.

The drawing code is the one used for the article, with the plot settings of the analysis
environment written out in plain matplotlib.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import OUT, ROOT
RESULTS = os.path.join(ROOT, "results")
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
# the main estimates as recomputed by scripts 10 and 11 (else as published); the new ICLR panel and the
# ICLR 2026 chairs come from the published results (computed by the record code; see README)
_F = os.path.join(OUT, "paper_numbers_v14_final.json")
F = json.load(open(_F if os.path.exists(_F) else os.path.join(RESULTS, "paper_numbers_v14_final.json")))
NUM = json.load(open(os.path.join(RESULTS, "paper_numbers.json"))); CH = json.load(open(os.path.join(RESULTS, "paper_numbers_v11_c.json")))["chairs_2026"]
L = lambda name, ctrl, yc: F[name][ctrl]["y"][yc]["lam"]
assert F["later_far_below"]["none"]["n"] == 6847 and F["oa_far_above"]["none"]["n"] == 2927 and F["oa_far_below"]["none"]["n"] == 6775 and CH["n"] == 13692 and NUM["fresh"]["n"] == 743
assert F["later_not_accepted"]["none"]["n"] == 19878 and F["oa_rejected"]["none"]["n"] == 13469 and F["oa_accepted"]["none"]["n"] == 9241 and F["rejected_2021_2024"]["none"]["n"] == 8600 and F["accepted_2021_2024"]["none"]["n"] == 5568
G = [  # group header, key of its colour, rows: (label, estimate without controls, estimate with controls or None, marker)
    ("Later acceptance", "later", [
        ("All not accepted (19,878)", L("later_not_accepted", "none", "pub"), L("later_not_accepted", "both", "pub"), "o"),
        ("Rejected, far below bar (6,847)", L("later_far_below", "none", "pub"), L("later_far_below", "both", "pub"), "o"),
        ("New ICLR panel (743)", NUM["fresh"]["lam"], None, "o")]),
    ("Citations, rejected papers", "cites", [
        ("OpenAlex (13,469)", L("oa_rejected", "none", "oa"), L("oa_rejected", "both", "oa"), "o"),
        ("Google Scholar (8,600)", L("rejected_2021_2024", "none", "lc"), L("rejected_2021_2024", "both", "lc"), "o"),
        ("OpenAlex, far below bar (6,775)", L("oa_far_below", "none", "oa"), L("oa_far_below", "both", "oa"), "o")]),
    ("Citations, accepted papers", "cites", [
        ("OpenAlex (9,241)", L("oa_accepted", "none", "oa"), L("oa_accepted", "both", "oa"), "o"),
        ("Google Scholar (5,568)", L("accepted_2021_2024", "none", "lc"), L("accepted_2021_2024", "both", "lc"), "o"),
        ("OpenAlex, far above bar (2,927)", L("oa_far_above", "none", "oa"), L("oa_far_above", "both", "oa"), "o")]),
    ("Chairs of ICLR 2026, erased raises", "chairs", [
        ("Linear model (13,692)", CH["linear_ratio"], None, "s"),
        ("Logistic model (13,692)", CH["logit_ratio"], None, "s")]),
]
for h, key, rows in G:
    print(h)
    for lab, a, b, m in rows: print(f"   {lab:34s} no controls {a[0]:6.3f} [{a[1]:6.3f}, {a[2]:6.3f}]" + (f" | with controls {b[0]:6.3f} [{b[1]:6.3f}, {b[2]:6.3f}]" if b else ""))
# the house style of the published figure: three type sizes, open frame, 400 dpi
from matplotlib.patches import Rectangle
from matplotlib.transforms import blended_transform_factory
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out",
                     "axes.linewidth": 0.6, "patch.linewidth": 0.6, "xtick.major.size": 3.0, "xtick.major.width": 0.6, "ytick.major.size": 3.0, "ytick.major.width": 0.6,
                     "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "standard", "pdf.fonttype": 42, "ps.fonttype": 42})
small = plt.rcParams["legend.fontsize"]; tick = plt.rcParams["xtick.labelsize"]
# one colour for each yardstick: later committees, readers (citations), and the chairs of 2026 in neutral grey
MARK = {"later": "#0072B2", "cites": "#D55E00", "chairs": "#3A3A3A"}   # points and intervals
HEAD = {"later": "#005F96", "cites": "#A84A00", "chairs": "#222222"}   # group headings
BAND = {"later": "#E8F2F9", "cites": "#FCEEE4", "chairs": "#F0F0F0"}   # light band behind each group
GREY = "#595959"
fig, ax = plt.subplots(figsize=(5.0, 5.9))
fig.subplots_adjust(left=0.415, right=0.745, top=0.895, bottom=0.112)
XMIN, XMAX = -0.5, 2.0
across = blended_transform_factory(fig.transFigure, ax.transData)
txt = lambda v: f"{v[0]:.2f} ({v[1]:.2f} to {v[2]:.2f})".replace("-", "\u2212")
def draw(v, y, marker, filled, col):
    lo, hi = max(v[1], XMIN), min(v[2], XMAX)
    ax.plot([lo, hi], [y, y], color=col, lw=1.3, zorder=3, solid_capstyle="butt")
    for edge, clipped, mk in ((lo, v[1] < XMIN, "<"), (hi, v[2] > XMAX, ">")):
        if clipped: ax.plot([edge + (0.04 if mk == "<" else -0.04)], [y], marker=mk, ms=4.4, color=col, zorder=4, clip_on=False)
        else: ax.plot([edge, edge], [y - 0.09, y + 0.09], color=col, lw=1.3, zorder=3)
    ax.plot([v[0]], [y], marker=marker, ms=5.0 if marker == "o" else 5.2, mfc=col if filled else "white", mec=col, mew=1.1, zorder=5, ls="none")
    ax.annotate(txt(v), xy=(1, y), xycoords=("axes fraction", "data"), xytext=(6, 0), textcoords="offset points", ha="left", va="center", fontsize=tick, color="#1A1A1A" if filled else GREY)
y = 0.0; off = 0.215
for h, key, rows in G:
    top = y + 0.52
    ax.annotate(h, xy=(0, y), xycoords=("figure fraction", "data"), xytext=(7, 0), textcoords="offset points", ha="left", va="center", fontsize=small, fontweight="bold", color=HEAD[key])
    y -= 0.95
    for lab, a, b, m in rows:
        ax.annotate(lab, xy=(0, y), xycoords=("figure fraction", "data"), xytext=(14, 0), textcoords="offset points", ha="left", va="center", fontsize=small, color="#1A1A1A")
        if b is None: draw(a, y, m, True, MARK[key])
        else: draw(a, y + off, m, True, MARK[key]); draw(b, y - off, m, False, MARK[key])
        y -= 1.0
    ax.add_patch(Rectangle((0.008, y + 0.42), 0.984, top - (y + 0.42), transform=across, facecolor=BAND[key], edgecolor="none", zorder=0, clip_on=False))
    y -= 0.35
ax.axvline(1, color="#333333", lw=0.9, ls=(0, (4, 3)), zorder=2); ax.axvline(0, color="#9A9A9A", lw=0.7, zorder=2)
ax.set_ylim(y + 0.7, 0.62); ax.set_xlim(XMIN, XMAX); ax.set_xticks([-0.5, 0, 0.5, 1, 1.5, 2]); ax.set_xticklabels(["\u22120.5", "0", "0.5", "1", "1.5", "2"])
ax.set_yticks([]); ax.spines["left"].set_visible(False)
ax.set_xlabel("Value of a gained point,\nin first-look points")
ax.annotate("one first-look point", xy=(1, 1), xycoords=("data", "axes fraction"), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", color=GREY, fontsize=tick)
ax.annotate("Value\n(95% interval)", xy=(1, 1), xycoords="axes fraction", xytext=(6, 3), textcoords="offset points", ha="left", va="bottom", fontsize=tick, color="#1A1A1A")
hs = [plt.Line2D([], [], marker="o", ls="none", mfc=GREY, mec=GREY, ms=5.0), plt.Line2D([], [], marker="o", ls="none", mfc="white", mec=GREY, mew=1.1, ms=5.0),
      plt.Line2D([], [], marker="s", ls="none", mfc=MARK["chairs"], mec=MARK["chairs"], ms=5.2)]
fig.legend(hs, ["no controls", "controls for topic and authors", "chairs' weight"], loc="upper left", bbox_to_anchor=(0.0, 1.0), ncol=3, handletextpad=0.2, columnspacing=1.0, borderaxespad=0.3)

# Methods:
# 1. ICLR submissions of 2021-2025 with a mean rating on the day reviews were released and a mean rating after discussion; the revision is the difference.
# 2. Each yardstick is projected on the first-look mean and the revision within edition and decision category; the value drawn is the ratio of the two coefficients. Open circles add controls: topic of the paper (40 clusters per edition), number of authors, the authors' earlier record and their institutions.
# 3. Later acceptance: papers not accepted at ICLR matched by title, abstract and authors to papers accepted at 20 venues. New panel: standardised first-look mean of the resubmission to the next ICLR.
# 4. Citations: log(1 + count), separately for rejected and for accepted papers; OpenAlex counts of December 2026 for 2021-2025 and Google Scholar counts of June 2025 for 2021-2024; a paper not located in OpenAlex counts as zero.
# 5. Far from the bar: rejected papers in quarter-point bins of the final score where fewer than 5% were accepted, and accepted papers in bins where at least 95% were.
# 6. Squares: decisions of ICLR 2026 regressed on the official first-look mean and on the revision that the conference erased; ratio of coefficients from a linear probability model and from a logistic model.
# 7. Intervals are 95% percentile intervals from a bootstrap of papers stratified by edition; an arrow marks an interval that continues beyond the axis.
fig.savefig(os.path.join(OUT, "value_of_revised_point.png"))
plt.close(fig)
print("written", os.path.join(OUT, "value_of_revised_point.png"))
