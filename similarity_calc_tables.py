"""
Generate compact per-condition similarity tables as PNG images for the poster.

Each condition uses the exemplar model's theoretically-preferred attention
setting for its structure:
  - Circle-like structures (jointly diagnostic dims): w = 0.5
  - Unidimensional-solution structures: w = 1.0 on the diagnostic dimension

Model preference is compared to human preference with a three-level match
indicator (✓ / ~ / ✗ / —) that distinguishes confident agreement from
directional-but-near-chance agreement.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

out_dir = "similarity_tables"
os.makedirs(out_dir, exist_ok=True)

SHOW_RAW_SIMILARITY = True

# ==========================================
# CATEGORY COORDINATES
# ==========================================
full_circle_A = np.array([[.3,.1], [.3,.9], [.7,.1], [.7,.9],
                          [.9,.3], [.9,.5], [.1,.5], [.1,.7]])
full_circle_B = np.array([[.3,.3], [.5,.3], [.7,.3], [.3,.5],
                          [.3,.7], [.7,.5], [.7,.7], [.5,.7]])

curtailed_circle_A = np.array([[.7,.1], [.7,.9], [.9,.3], [.9,.5]])
curtailed_circle_B = np.array([[.5,.3], [.7,.3], [.7,.5], [.7,.7]])

uniVproxi_A = np.array([[.9,1], [0,.8], [.9,.6]])
uniVproxi_B = np.array([[0,.4], [0,.2], [0,0]])

learn_extra_A = np.array([[.2,0],[.2,.1],[.2,.2],[.2,.3],[.2,.4],[.2,.5],
                          [.45,0],[.45,.1],[.45,.2],[.45,.3],[.45,.4],[.45,.5]])
learn_extra_B = np.array([[.55,.4],[.55,.5],[.55,.6],[.55,.7],[.55,.8],[.55,.9],
                          [.8,.4],[.8,.5],[.8,.6],[.8,.7],[.8,.8],[.8,.9]])

tmb_A = np.array([[0.4, 0.7], [0.5, 0.7], [0.9, 0.7],
                  [0.5, 0.45], [0.7, 0.55], [0.9, 0.45]])
tmb_B = np.array([[0.1, 0.55], [0.2, 0.45], [0.6, 0.55],
                  [0.35, 0.3], [0.5, 0.3], [0.6, 0.3]])

# ==========================================
# CONDITION SPECS
# ==========================================
# preferred_w: attention weight on dim 0 (x-axis / shading).
#   0.5 = equal attention (appropriate for jointly diagnostic structures)
#   1.0 = full attention on dim 0 (appropriate when dim 0 provides the
#         unidimensional solution)
#   0.0 = full attention on dim 1
# rationale: short text explaining why this w is theoretically warranted;
#   used in the footnote so each table justifies its own attention setting.

conditions = [
    {
        "name": "Full Circle",
        "experiment": "Exp 1",
        "A": full_circle_A, "B": full_circle_B,
        "preferred_w": 0.5,
        "rationale": "w = 0.5: both dimensions equally diagnostic on a "
                     "rotationally symmetric structure.",
        "test_items": [
            {"coords": (0.9, 0.7), "human": "Alpha (0.73)"},
            {"coords": (0.5, 0.9), "human": "Alpha (0.90)"},
        ],
    },
    {
        "name": "Curtailed Circle",
        "experiment": "Exp 1",
        "A": curtailed_circle_A, "B": curtailed_circle_B,
        "preferred_w": 0.5,
        "rationale": "w = 0.5: no single dimension is uniquely diagnostic.",
        "test_items": [
            {"coords": (0.9, 0.7), "human": "Alpha (0.86)"},
        ],
    },
    {
        "name": "Top Middle Bottom",
        "experiment": "Exp 1",
        "A": tmb_A, "B": tmb_B,
        "preferred_w": 0.5,
        "rationale": "w = 0.5: no clean rule-like boundary on either dim.",
        "test_items": [
            {"coords": (0.1, 0.7), "human": "Split — see profile analysis"},
            {"coords": (0.9, 0.3), "human": "Split — see profile analysis"},
        ],
    },
    {
        "name": "Learn Extra",
        "experiment": "Exp 2",
        "A": learn_extra_A, "B": learn_extra_B,
        "preferred_w": 1.0,
        "rationale": "w = 1.0: shading (dim 0) provides a perfect "
                     "unidimensional solution; selective attention theory "
                     "predicts full attention on this dim.",
        "test_items": [
            {"coords": (0.55, 0.0), "human": "Alpha (0.88)"},
        ],
    },
    {
        "name": "Uni vs Proxi",
        "experiment": "Exp 2",
        "A": uniVproxi_A, "B": uniVproxi_B,
        "preferred_w": 0.0,
        "rationale": "w = 0.0: size (dim 1) provides a perfect "
                     "unidimensional solution; selective attention theory "
                     "predicts full attention on this dim.",
        "test_items": [
            {"coords": (0.9, 0.4), "human": "Split — see profile analysis"},
        ],
    },
]

# ==========================================
# SIMILARITY CALCULATION (with attention weighting)
# ==========================================
def summed_similarity(test_pt, exemplars, c=1.0, w=0.5):
    """Attention-weighted city-block similarity, summed across exemplars.
    w is attention to dim 0; (1-w) is attention to dim 1."""
    test_pt = np.asarray(test_pt)
    dists = w * np.abs(exemplars[:, 0] - test_pt[0]) + \
            (1 - w) * np.abs(exemplars[:, 1] - test_pt[1])
    return float(np.sum(np.exp(-c * dists)))

def compute_rows(cond):
    """Build the table rows for one condition using its preferred w."""
    w = cond["preferred_w"]
    rows = []
    for item in cond["test_items"]:
        sim_A = summed_similarity(item["coords"], cond["A"], w=w)
        sim_B = summed_similarity(item["coords"], cond["B"], w=w)
        p_alpha = sim_A / (sim_A + sim_B)
        pref_cat = "Alpha" if sim_A > sim_B else "Beta"
        pref_str = f"{pref_cat} ({np.round(p_alpha,2)} Alpha)"
        rows.append({
            "coords": item["coords"],
            "sim_A": sim_A,
            "sim_B": sim_B,
            "p_alpha": p_alpha,
            "pref_cat": pref_cat,
            "pref_str": pref_str,
            "human": item["human"],
        })
    return rows

# ==========================================
# TABLE RENDERING (hand-drawn cells)
# ==========================================
ALPHA_FILL   = "#fde0dc"   # light red
BETA_FILL    = "#d6e4f0"   # light blue
HEADER_FILL  = "#e0e0e0"
NEUTRAL_FILL = "white"
MATCH_OK     = "#2e7d32"   # dark green (strong match)
MATCH_WEAK   = "#8d6e63"   # muted brown (weak match, ~)
MATCH_BAD    = "#c62828"   # dark red (mismatch)
MATCH_NEUT   = "#616161"   # gray (split)


def pref_fill(pref_cat):
    if pref_cat == "Alpha":
        return ALPHA_FILL
    if pref_cat == "Beta":
        return BETA_FILL
    return NEUTRAL_FILL


def human_fill(human_str):
    if human_str.startswith("Alpha"):
        return ALPHA_FILL
    if human_str.startswith("Beta"):
        return BETA_FILL
    return NEUTRAL_FILL


def _extract_human_pct(human_str):
    """Pull the human P(Alpha) if the string is like 'Alpha (73%)'."""
    if "(" not in human_str or "%" not in human_str:
        return None
    try:
        inside = human_str[human_str.index("(") + 1: human_str.index("%")]
        pct = float(inside.strip())
        # If human string starts with Alpha, pct IS P(Alpha)
        # If it starts with Beta, invert
        if human_str.startswith("Beta"):
            return 1.0 - pct / 100.0
        return pct / 100.0
    except ValueError:
        return None


def match_symbol(model_p_alpha, model_pref_cat, human_str,
                 near_chance_thresh=0.10, human_conf_thresh=0.15):
    """Return (symbol, color, tooltip) for the Match column.

    - Split human profile -> "—" (gray)
    - Different preferred category -> "✗" (red)
    - Same category, both confident -> "✓" (green)
    - Same category, model near chance while human confident -> "~" (brown)
    - Same category, both near chance -> "~" (brown)
    """
    if human_str.startswith("Split"):
        return ("—", MATCH_NEUT)

    human_cat = "Alpha" if human_str.startswith("Alpha") else "Beta"
    human_p_alpha = _extract_human_pct(human_str)

    if model_pref_cat != human_cat:
        return ("✗", MATCH_BAD)

    model_confident = abs(model_p_alpha - 0.5) >= near_chance_thresh
    if human_p_alpha is None:
        # Can't judge confidence-match; fall back to directional only
        return ("✓", MATCH_OK) if model_confident else ("~", MATCH_WEAK)

    human_confident = abs(human_p_alpha - 0.5) >= human_conf_thresh
    if model_confident and human_confident:
        return ("✓", MATCH_OK)
    return ("~", MATCH_WEAK)


def render_table(cond, rows, show_raw=True):
    """Hand-draw the table so column widths and text don't collide."""

    if show_raw:
        col_labels = ["Test item",
                      "sim → Alpha",
                      "sim → Beta",
                      "Model preference",
                      "Human preference",
                      "Match?"]
        col_widths = [0.13, 0.14, 0.14, 0.23, 0.28, 0.08]
    else:
        col_labels = ["Test item",
                      "Model preference",
                      "Human preference",
                      "Match?"]
        col_widths = [0.18, 0.28, 0.42, 0.12]

    n_rows = len(rows)
    n_cols = len(col_labels)

    fig_w = 11.5 if show_raw else 8.5
    header_h = 0.55
    row_h    = 0.55
    title_h  = 0.50
    footer_h = 0.55  # taller footer to hold the two-line rationale
    fig_h = title_h + header_h + row_h * n_rows + footer_h

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    total_in = fig_h
    y_title_top  = 1.0
    y_title_bot  = 1.0 - title_h / total_in
    y_header_top = y_title_bot
    y_header_bot = y_header_top - header_h / total_in
    y_footer_top = footer_h / total_in

    # # Title
    # ax.text(0.5, (y_title_top + y_title_bot) / 2,
    #         f'{cond["experiment"]} — {cond["name"]}',
    #         ha="center", va="center",
    #         fontsize=15, fontweight="bold")

    # Compute column x-boundaries
    col_edges = [0.0]
    for w in col_widths:
        col_edges.append(col_edges[-1] + w)

    def draw_cell(x0, x1, y0, y1, text, fill, bold=False, fontsize=11,
                  color="black"):
        rect = Rectangle((x0, y0), x1 - x0, y1 - y0,
                         facecolor=fill, edgecolor="#9e9e9e", linewidth=0.8)
        ax.add_patch(rect)
        ax.text((x0 + x1) / 2, (y0 + y1) / 2, text,
                ha="center", va="center",
                fontsize=fontsize,
                fontweight="bold" if bold else "normal",
                color=color)

    # Header row
    for i, label in enumerate(col_labels):
        draw_cell(col_edges[i], col_edges[i + 1],
                  y_header_bot, y_header_top,
                  label, HEADER_FILL, bold=True, fontsize=11)

    # Body rows
    for r_i, r in enumerate(rows):
        y_top = y_header_bot - r_i * (row_h / total_in)
        y_bot = y_top - (row_h / total_in)

        coord_str = f'({r["coords"][0]}, {r["coords"][1]})'
        sym, sym_color = match_symbol(r["p_alpha"], r["pref_cat"], r["human"])

        if show_raw:
            cells = [
                {"text": coord_str,             "fill": NEUTRAL_FILL,             "bold": False, "fontsize": 11, "color": "black"},
                {"text": f'{r["sim_A"]:.3f}',   "fill": NEUTRAL_FILL,             "bold": False, "fontsize": 11, "color": "black"},
                {"text": f'{r["sim_B"]:.3f}',   "fill": NEUTRAL_FILL,             "bold": False, "fontsize": 11, "color": "black"},
                {"text": r["pref_str"],         "fill": pref_fill(r["pref_cat"]), "bold": True,  "fontsize": 11, "color": "black"},
                {"text": r["human"],            "fill": human_fill(r["human"]),   "bold": True,  "fontsize": 10, "color": "black"},
                {"text": sym,                   "fill": NEUTRAL_FILL,             "bold": True,  "fontsize": 20, "color": sym_color},
            ]
        else:
            cells = [
                {"text": coord_str,             "fill": NEUTRAL_FILL,             "bold": False, "fontsize": 11, "color": "black"},
                {"text": r["pref_str"],         "fill": pref_fill(r["pref_cat"]), "bold": True,  "fontsize": 11, "color": "black"},
                {"text": r["human"],            "fill": human_fill(r["human"]),   "bold": True,  "fontsize": 10, "color": "black"},
                {"text": sym,                   "fill": NEUTRAL_FILL,             "bold": True,  "fontsize": 20, "color": sym_color},
            ]

        for c_i, cell in enumerate(cells):
            draw_cell(col_edges[c_i], col_edges[c_i + 1],
                      y_bot, y_top,
                      cell["text"], cell["fill"],
                      bold=cell["bold"],
                      fontsize=cell["fontsize"],
                      color=cell["color"])

    # Footer: rationale for attention setting + methodology note
    footer_lines = [
        cond["rationale"],
        "sim uses city-block distance with c = 1. "
        "Parenthetical shows P(Alpha) = sim_A / (sim_A + sim_B).",
    ]
    n_lines = len(footer_lines)
    line_spacing = (footer_h / total_in) / (n_lines + 1)
    for li, line in enumerate(footer_lines):
        y_pos = (footer_h / total_in) - line_spacing * (li + 1)
        ax.text(0.5, y_pos, line,
                ha="center", va="center",
                fontsize=8.5, style="italic", color="#555555",
                wrap=True)

    # Save
    safe_name = cond["name"].replace(" ", "_")
    fname = f'simtable_{safe_name}.png'
    plt.savefig(os.path.join(out_dir, fname), dpi=300, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)
    print(f"  saved {fname}")


# ==========================================
# MAIN LOOP
# ==========================================
if __name__ == "__main__":
    print("Generating similarity tables...")
    for cond in conditions:
        print(f"\n[{cond['name']}]  w = {cond['preferred_w']}")
        rows = compute_rows(cond)
        for r in rows:
            print(f"  {r['coords']}: sim_A={r['sim_A']:.3f}, "
                  f"sim_B={r['sim_B']:.3f}, P(A)={r['p_alpha']:.3f}, "
                  f"model={r['pref_str']}, human={r['human']}")
        render_table(cond, rows, show_raw=SHOW_RAW_SIMILARITY)
    print(f"\nDone! Tables saved to '{out_dir}/'")