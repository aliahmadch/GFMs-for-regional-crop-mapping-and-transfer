"""Shared figure style (Times New Roman, 10 pt, journal widths, model order, colours) and access to results/.

Times New Roman is not included for licence reasons: put the .ttf files in figures/_style/fonts/ or matplotlib
falls back to its default serif font.
"""
from pathlib import Path
import matplotlib as mpl
from matplotlib import font_manager
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]          # Mahdi paper#03
DATA = ROOT / "results"
for f in (Path(__file__).resolve().parent / "fonts").glob("*.ttf"):
    font_manager.fontManager.addfont(str(f))

MM = 1 / 25.4
WIDTH = {"single": 90 * MM, "onehalf": 140 * MM, "double": 190 * MM}   # RSE column widths
FS = {"tiny": 6.0, "small": 7.0, "base": 8.0, "title": 8.5}

mpl.rcParams.update({
    "font.family": "Times New Roman", "mathtext.fontset": "custom", "mathtext.rm": "Times New Roman",
    "mathtext.it": "Times New Roman:italic", "mathtext.bf": "Times New Roman:bold",
    "font.size": FS["base"], "axes.titlesize": FS["title"], "axes.labelsize": FS["base"],
    "xtick.labelsize": FS["small"], "ytick.labelsize": FS["small"], "legend.fontsize": FS["small"],
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.direction": "out", "ytick.direction": "out",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "savefig.dpi": 600, "figure.dpi": 150, "pdf.fonttype": 42, "ps.fonttype": 42,
    "legend.frameon": False, "lines.linewidth": 1.0,
})

# Okabe-Ito based, colour-blind safe. One colour per tier, used in every figure.
TIER_COLOR = {"AlphaEarth": "#1F3A93", "Foundation (S2)": "#009E73", "Deep learning (S2)": "#56B4E9",
              "Classical (S2)": "#E69F00", "Control": "#B85C96"}
CLASS_COLOR = {"Potatoes": "#8E6BB8", "Pasture and Forages": "#7CB342", "Barley": "#F2C12E",
               "Corn for Grain": "#E8743B", "Wheat": "#C9A66B"}
# Display name, tier, order (order = rows top to bottom in every figure)
MODELS = [
    ("AlphaEarth + XGBoost", "AlphaEarth + XGBoost", "AlphaEarth"),
    ("AlphaEarth + U-Net head", "AlphaEarth + U-Net head", "AlphaEarth"),
    ("AlphaEarth + RF", "AlphaEarth + RF", "AlphaEarth"),
    ("Prithvi (fine-tuned)", "Prithvi-EO-2.0, fine-tuned", "Foundation (S2)"),
    ("Prithvi (frozen)", "Prithvi-EO-2.0, frozen", "Foundation (S2)"),
    ("TerraMind (frozen)", "TerraMind-v1-B, frozen", "Foundation (S2)"),
    ("U-Net", "U-Net (ResNet34)", "Deep learning (S2)"),
    ("SegFormer-B0", "SegFormer-B0", "Deep learning (S2)"),
    ("S2 + XGBoost", "XGBoost (S2)", "Classical (S2)"),
    ("S2 + RF", "Random Forest (S2)", "Classical (S2)"),
    ("U-Net control (4 steps)", "U-Net control, 24 channels", "Control"),
    ("U-Net control (1 step)", "U-Net control, 1 date", "Control"),
]
TIER_LABEL = {"AlphaEarth": "AlphaEarth\nembeddings", "Foundation (S2)": "EO foundation\nmodels",
              "Deep learning (S2)": "Deep\nlearning", "Classical (S2)": "Classical\nML", "Control": "Controls"}

def summary():
    return pd.read_csv(DATA / "results_summary.csv")

def value(S, model_short, cond_short, metric="Macro F1 (present)"):
    r = S[(S["Model short"] == model_short) & (S["Condition short"] == cond_short)]
    if r.empty: raise KeyError((model_short, cond_short))
    r = r.iloc[0]
    lo, hi = f"F1 CI low mean", f"F1 CI high mean"     # bootstrap CI (v5); fall back to seed SD
    if metric.startswith("Macro F1") and lo in r and pd.notna(r.get(lo)) and pd.notna(r.get(hi)):
        return r[metric + " mean"], r[lo], r[hi], "95% bootstrap CI"
    m, s = r[metric + " mean"], r[metric + " std"]
    return m, m - s, m + s, "± 1 SD over 3 seeds"

def protocol():
    import json
    return json.loads((DATA / "data_current_info.json").read_text())["active_protocol"]

def panel_label(ax, s, x=-0.02, y=1.02):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=FS["title"], fontweight="bold", va="bottom", ha="right")

def save(fig, outdir, stem):
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(outdir / f"{stem}.{ext}", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(outdir / f"{stem}.tif", bbox_inches="tight", pad_inches=0.02, pil_kwargs={"compression": "tiff_lzw"})

# Marker and line style per model (tier colour + marker identify a model in every line/scatter figure)
MODEL_MARKER = {"AlphaEarth + XGBoost": "s", "AlphaEarth + U-Net head": "^", "AlphaEarth + RF": "o",
                "Prithvi (fine-tuned)": "o", "Prithvi (frozen)": "s", "TerraMind (frozen)": "^",
                "U-Net": "o", "SegFormer-B0": "s", "S2 + XGBoost": "s", "S2 + RF": "o",
                "U-Net control (4 steps)": "D", "U-Net control (1 step)": "v"}
MODEL_LS = {"AlphaEarth + XGBoost": "-", "AlphaEarth + U-Net head": (0, (4, 1.5)), "AlphaEarth + RF": (0, (1, 1)),
            "Prithvi (fine-tuned)": "-", "Prithvi (frozen)": (0, (4, 1.5)), "TerraMind (frozen)": (0, (1, 1)),
            "U-Net": "-", "SegFormer-B0": (0, (4, 1.5)), "S2 + XGBoost": "-", "S2 + RF": (0, (4, 1.5)),
            "U-Net control (4 steps)": "-", "U-Net control (1 step)": (0, (4, 1.5))}
def tier_of(model_short):
    return {m: t for m, _, t in MODELS}[model_short]
def display(model_short):
    return {m: n for m, n, _ in MODELS}[model_short]
CLASSES = ["Potatoes", "Pasture and Forages", "Barley", "Corn for Grain", "Wheat"]
CLASS_LABEL = {"Potatoes": "Potatoes", "Pasture and Forages": "Pasture and forages", "Barley": "Barley",
               "Corn for Grain": "Corn for grain", "Wheat": "Wheat"}

# One size for every piece of text in a figure (titles, axis labels, ticks, annotations, cell values) and one size
# for legend entries, identical in every figure. Panel titles: bold letter + Title Case words. More white space
# between panels. Call ps.standard() right after importing paper_style in any figure made from now on.
TEXT_PT, LEGEND_PT = 10.0, 10.0
GAP_MM = 8.0                                    # minimum clear space between neighbouring panels
def standard():
    for k in FS: FS[k] = TEXT_PT
    mpl.rcParams.update({"font.size": TEXT_PT, "axes.titlesize": TEXT_PT, "axes.labelsize": TEXT_PT,
                         "xtick.labelsize": TEXT_PT, "ytick.labelsize": TEXT_PT, "legend.fontsize": LEGEND_PT,
                         "legend.title_fontsize": LEGEND_PT, "figure.titlesize": TEXT_PT,
                         "legend.handletextpad": 0.5, "legend.columnspacing": 1.6, "legend.borderaxespad": 0.6,
                         "legend.labelspacing": 0.6, "axes.labelweight": "bold"})
    _patch_bold_title_case()
    return TEXT_PT, LEGEND_PT

_SMALL = {"a", "an", "and", "as", "at", "but", "by", "for", "in", "nor", "of", "on", "or", "per", "the", "to",
          "vs", "vs.", "via", "with", "from", "m", "km", "px", "pp", "mm", "ha", "pt", "n", "x"}
def title_case(s):
    """Rule for bold text: 'AAFC field-survey points' -> 'AAFC Field-survey Points'. Words that already hold a
    capital or a digit are kept; small words stay lower case except at the start of a line."""
    out = []
    for line in str(s).split("\n"):
        words, first = line.split(" "), True
        for i, w in enumerate(words):
            core = w.lstrip("(\"'[")
            if w.startswith("("): first = True                    # start of a parenthesis counts as a start
            import re as _re
            if _re.fullmatch(r"\([a-zA-Z0-9,\u2013\-]{1,7}\)[,.:]?", w):      # panel letters such as (a), (c-g)
                out_w = w
            elif core.rstrip(",.:;)") in ("n", "km", "m", "pp", "px"):            # symbols and units stay lower case
                out_w = w
            elif not core or any(ch.isupper() or ch.isdigit() for ch in core) or core.startswith("$"):
                out_w = w
            elif core.lower() in _SMALL and not first:
                out_w = w
            else:
                k = len(w) - len(core); out_w = w[:k] + core[0].upper() + core[1:]
            words[i] = out_w
            if core and not core.startswith("("): first = False
        out.append(" ".join(words))
    return "\n".join(out)

def _is_bold(kw):
    fw = kw.get("fontweight", kw.get("weight"))
    return fw in ("bold", "heavy", "black", "semibold") or (isinstance(fw, (int, float)) and fw >= 600)
def _patch_bold_title_case():
    import matplotlib.axes, matplotlib.figure
    if getattr(matplotlib.axes.Axes, "_tc_patched", False): return
    _st, _at, _ft = matplotlib.axes.Axes.set_title, matplotlib.axes.Axes.text, matplotlib.figure.Figure.text
    def set_title(self, label, *a, **k):
        if _is_bold(k) or str(mpl.rcParams.get("axes.titleweight")) == "bold": label = title_case(label)
        return _st(self, label, *a, **k)
    def atext(self, x, y, s, *a, **k):
        return _at(self, x, y, title_case(s) if _is_bold(k) else s, *a, **k)
    def ftext(self, x, y, s, *a, **k):
        return _ft(self, x, y, title_case(s) if _is_bold(k) else s, *a, **k)
    _sx, _sy = matplotlib.axes.Axes.set_xlabel, matplotlib.axes.Axes.set_ylabel
    def set_xlabel(self, label, *a, **k):
        return _sx(self, title_case(label) if (_is_bold(k) or str(mpl.rcParams.get("axes.labelweight")) == "bold") else label, *a, **k)
    def set_ylabel(self, label, *a, **k):
        return _sy(self, title_case(label) if (_is_bold(k) or str(mpl.rcParams.get("axes.labelweight")) == "bold") else label, *a, **k)
    matplotlib.axes.Axes.set_xlabel, matplotlib.axes.Axes.set_ylabel = set_xlabel, set_ylabel
    matplotlib.axes.Axes.set_title, matplotlib.axes.Axes.text, matplotlib.figure.Figure.text = set_title, atext, ftext
    matplotlib.axes.Axes._tc_patched = True

def panel_title(ax, letter, text, pad=4, **kw):
    """(a) in bold + Title Case text in bold, both at TEXT_PT."""
    ax.set_title(f"({letter}) {text}", loc="left", fontsize=TEXT_PT, fontweight="bold", pad=pad, **kw)
