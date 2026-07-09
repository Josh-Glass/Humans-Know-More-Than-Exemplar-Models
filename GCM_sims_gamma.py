import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')

# ==========================================
# 0. SETUP
# ==========================================
out_dir = "gcm_sim_img"
os.makedirs(out_dir, exist_ok=True)

# ==========================================
# 1. CATEGORY COORDINATES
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
# 2. CONDITION SPECS
# ==========================================
# Conditions with one test item -> 1D histogram.
# Conditions with two test items -> 2D joint scatter.
# Each "profile" is a distinct human response pattern we want to find best GCM
# params for. For 1D conditions, profile has p_alpha. For 2D conditions,
# profile has p_alpha_1 and p_alpha_2.

conditions_list = [
    {
        "name": "Full Circle",
        "experiment": "Exp 1",
        "A": full_circle_A, "B": full_circle_B,
        "viz": "2d",
        "test_items": [
            {"label": "T1", "coords": np.array([0.9, 0.7])},
            {"label": "T2", "coords": np.array([0.5, 0.1])},
        ],
        "profiles": [
            # Humans: both test items -> Alpha (regularity: "extreme values")
            {"label": "Human Behavior", "p_alpha_1": 0.73, "p_alpha_2": 0.9,
             "color": "darkgreen", "n": 26},
        ],
    },
    {
        "name": "Curtailed Circle",
        "experiment": "Exp 1",
        "A": curtailed_circle_A, "B": curtailed_circle_B,
        "viz": "1d",
        "test_items": [
            {"label": "T1", "coords": np.array([0.9, 0.7])},
        ],
        "profiles": [
            {"label": "Human mean (M=0.86)", "p_alpha": 0.86,
             "color": "black", "n": 29},
        ],
    },
    {
        "name": "Top Middle Bottom",
        "experiment": "Exp 1",
        "A": tmb_A, "B": tmb_B,
        "viz": "2d",
        "test_items": [
            {"label": "T1 (0.1, 0.7)", "coords": np.array([0.1, 0.7])},
            {"label": "T2 (0.9, 0.3)", "coords": np.array([0.9, 0.3])},
        ],
        "profiles": [
            {"label": "Regularity",  "p_alpha_1": 1.00, "p_alpha_2": 0.00,
             "color": "darkgreen",  "n": 7},
            {"label": "Similarity", "p_alpha_1": 0.00, "p_alpha_2": 1.00,
             "color": "darkorange", "n": 10},
            {"label": "Concordant",  "p_alpha_1": 0.50, "p_alpha_2": 0.50,
             "color": "gray",       "n": 7},
        ],
    },
    {
        "name": "Learn Extra",
        "experiment": "Exp 2",
        "A": learn_extra_A, "B": learn_extra_B,
        "viz": "1d",
        "test_items": [
            {"label": "T1", "coords": np.array([0.55, 0.0])},
        ],
        "profiles": [
            # TODO: replace with your empirical P(Alpha) on the critical item
            {"label": "Human mean (0.88)", "p_alpha": 0.88,
             "color": "black", "n": 83},
        ],
    },
    {
        "name": "Uni vs Proxi",
        "experiment": "Exp 2",
        "A": uniVproxi_A, "B": uniVproxi_B,
        "viz": "1d",
        "test_items": [
            {"label": "T1", "coords": np.array([0.9, 0.4])},
        ],
        "profiles": [
            {"label": "Proximity dominant (n=27)",     "p_alpha": 1.00,
             "color": "darkorange", "n": 27},
            {"label": "Unidimensional dominant (n=31)", "p_alpha": 0.00,
             "color": "darkgreen",  "n": 31},
        ],
    },
]

# ==========================================
# 3. GCM CORE
# ==========================================
def gcm_predict_alpha(test_pt, catA, catB, c, w, gamma):
    dist_A = w * np.abs(catA[:, 0] - test_pt[0]) + (1 - w) * np.abs(catA[:, 1] - test_pt[1])
    dist_B = w * np.abs(catB[:, 0] - test_pt[0]) + (1 - w) * np.abs(catB[:, 1] - test_pt[1])
    sim_A = np.sum(np.exp(-c * dist_A))
    sim_B = np.sum(np.exp(-c * dist_B))
    if sim_A == 0 and sim_B == 0:
        return 0.5
    sA = sim_A ** gamma
    sB = sim_B ** gamma
    if sA == 0 and sB == 0:
        return 0.5
    return sA / (sA + sB)

def gcm_training_accuracy(catA, catB, c, w, gamma):
    accs = []
    for a in catA:
        accs.append(gcm_predict_alpha(a, catA, catB, c, w, gamma))
    for b in catB:
        accs.append(1 - gcm_predict_alpha(b, catA, catB, c, w, gamma))
    return np.mean(accs)

# ==========================================
# 4. PARAMETER SEARCH
# ==========================================
def sweep_parameter_space(cond, c_vals, w_vals, gamma_vals, apply_filter=True):
    """
    Returns a DataFrame of every parameterization (optionally filtered) with
    columns: c, w, gamma, train_acc, p1, p2 (p2 is NaN if only one test item).
    """
    test_items = cond["test_items"]
    rows = []
    for c in c_vals:
        for w in w_vals:
            for g in gamma_vals:
                acc = gcm_training_accuracy(cond["A"], cond["B"], c, w, g)
                if apply_filter and acc < 0.80:
                    continue
                p1 = gcm_predict_alpha(test_items[0]["coords"],
                                       cond["A"], cond["B"], c, w, g)
                p2 = (gcm_predict_alpha(test_items[1]["coords"],
                                        cond["A"], cond["B"], c, w, g)
                      if len(test_items) > 1 else np.nan)
                rows.append({"c": c, "w": w, "gamma": g,
                             "train_acc": acc, "p1": p1, "p2": p2})
    return pd.DataFrame(rows)

def best_overall(df):
    """Row with the highest training accuracy."""
    if df.empty:
        return None
    return df.loc[df["train_acc"].idxmax()].to_dict()

def best_humanlike_1d(df, target_p):
    """Row (with train_acc >= 0.80 already applied upstream) whose p1 is
    closest to target_p."""
    if df.empty or target_p is None:
        return None
    dists = (df["p1"] - target_p).abs()
    return df.loc[dists.idxmin()].to_dict()

def best_humanlike_2d(df, target_p1, target_p2):
    """Row whose (p1, p2) is closest (Euclidean) to (target_p1, target_p2)."""
    if df.empty or target_p1 is None or target_p2 is None:
        return None
    dists = np.sqrt((df["p1"] - target_p1) ** 2 + (df["p2"] - target_p2) ** 2)
    return df.loc[dists.idxmin()].to_dict()

def format_param_box(title, params, two_d=False):
    if params is None:
        return f"{title}\n  (none found)"
    lines = [
        title,
        f"  c = {params['c']:.2f}",
        f"  w = {params['w']:.2f}",
        f"  γ = {params['gamma']:.2f}",
        f"  train acc = {params['train_acc']:.3f}",
    ]
    if two_d:
        lines.append(f"  P(A|T1) = {params['p1']:.3f}")
        lines.append(f"  P(A|T2) = {params['p2']:.3f}")
    else:
        lines.append(f"  P(A) = {params['p1']:.3f}")
    return "\n".join(lines)

# ==========================================
# 5. 1D HISTOGRAM (single test item)
# ==========================================
def plot_1d_histogram(cond, df, apply_filter, search_gamma):
    fig, ax = plt.subplots(figsize=(10, 6.5))

    # Histogram of P(Alpha)
    if not df.empty:
        sns.histplot(x=df["p1"], bins=25, kde=True, ax=ax,
                     color="steelblue", edgecolor="black",
                     alpha=0.6, stat="density")

    # Chance
    ax.axvline(0.5, color='red', linestyle='--', linewidth=2,
               label='Chance (0.5)', alpha=0.7)

    # Best overall (across all params, ignoring filter—call sweep with apply_filter=False elsewhere if you want that)
    bo = best_overall(df)
    if bo is not None:
        ax.axvline(bo["p1"], color="gold", linestyle=":", linewidth=2.5,
                   label=f'Best overall acc (P={bo["p1"]:.2f})', alpha=0.9)

    # Per-profile human markers + per-profile best-humanlike params
    humanlike_boxes = []
    for prof in cond["profiles"]:
        target = prof.get("p_alpha")
        if target is None:
            continue
        # Human marker line
        ax.axvline(target, color=prof["color"], linestyle='-', linewidth=3,
                   label=prof["label"], alpha=0.9)
        ax.plot(target, ax.get_ylim()[1] * 0.95, marker='v',
                color=prof["color"], markersize=12, markeredgecolor='black')

        # Best human-like for this specific profile
        bh = best_humanlike_1d(df, target)
        humanlike_boxes.append(
            (prof["label"], prof["color"], format_param_box(
                f"Best fit → {prof['label']}", bh, two_d=False))
        )

    # Textbox: best overall params (top-left)
    ax.text(0.02, 0.98, format_param_box("Best overall training acc", bo, two_d=False),
            transform=ax.transAxes, fontsize=9, va='top', ha='left',
            family='monospace',
            bbox=dict(boxstyle="round,pad=0.5", fc="lightyellow", ec="gray"))

    # Textboxes: one per profile (stacked down the right side)
    y_cursor = 0.98
    for label, color, text in humanlike_boxes:
        ax.text(0.98, y_cursor, text,
                transform=ax.transAxes, fontsize=9, va='top', ha='right',
                family='monospace',
                bbox=dict(boxstyle="round,pad=0.5",
                          fc="lavender", ec=color, lw=2))
        y_cursor -= 0.30  # stack downward

    # Titles/labels
    gamma_note = " (full grid)" if search_gamma else " (γ = 1)"
    filter_note = " | ≥80% train acc" if apply_filter else " | unfiltered"
    test_desc = cond["test_items"][0]["coords"]
    ax.set_title(
        f'{cond["experiment"]} — {cond["name"]}\n'
        f'Test item: ({test_desc[0]}, {test_desc[1]}){gamma_note}{filter_note}',
        fontsize=13, fontweight='bold')
    ax.set_xlabel('GCM Predicted P(Alpha)')
    ax.set_ylabel('Density')
    ax.set_xlim(-0.05, 1.05)
    ax.legend(loc='lower center', fontsize=8, framealpha=0.9,
              bbox_to_anchor=(0.5, -0.28), ncol=2)

    fig.tight_layout()

    tag = "gamma" if search_gamma else "no_gamma"
    filt = "filtered" if apply_filter else "unfiltered"
    safe = cond["name"].replace(" ", "_")
    fname = f'hist_{safe}_{filt}_{tag}.png'
    plt.savefig(os.path.join(out_dir, fname), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  saved {fname}")

# ==========================================
# 6. 2D JOINT SCATTER (two test items)
# ==========================================
def plot_2d_joint_scatter(cond, df, apply_filter, search_gamma):
    from collections import defaultdict

    # Wider figure with dedicated right panel for textboxes
    fig = plt.figure(figsize=(14, 9))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.2, 1], wspace=0.05, left=0.10)
    ax = fig.add_subplot(gs[0, 0])
    side = fig.add_subplot(gs[0, 1])
    side.axis('off')

    # Quadrant shading
    ax.axhspan(0.5, 1.05, xmin=0.0, xmax=0.5,
               facecolor="#e8f5e9", alpha=0.35, zorder=0)
    ax.axhspan(0.5, 1.05, xmin=0.5, xmax=1.0,
               facecolor="#fff8e1", alpha=0.35, zorder=0)
    ax.axhspan(-0.05, 0.5, xmin=0.0, xmax=0.5,
               facecolor="#eceff1", alpha=0.35, zorder=0)
    ax.axhspan(-0.05, 0.5, xmin=0.5, xmax=1.0,
               facecolor="#fce4ec", alpha=0.35, zorder=0)

    # Scatter of all valid parameterizations, colored by training accuracy
    if not df.empty:
        sc = ax.scatter(df["p1"], df["p2"], c=df["train_acc"],
                        cmap="viridis", s=14, alpha=0.55,
                        edgecolor="none", zorder=2)
        cbar_ax = fig.add_axes([0.02, 0.15, 0.015, 0.7])
        cbar = fig.colorbar(sc, cax=cbar_ax)
        cbar.set_label("GCM training accuracy")
        cbar_ax.yaxis.set_ticks_position('left')
        cbar_ax.yaxis.set_label_position('left')

    # Reference lines at 0.5
    ax.axhline(0.5, color='red', linestyle='--', linewidth=1.5, alpha=0.6)
    ax.axvline(0.5, color='red', linestyle='--', linewidth=1.5, alpha=0.6)

    # ------------------------------------------------------------------
    # JITTER: collect ALL point markers (stars AND X's) into one list,
    # then resolve collisions across the entire set so an X sitting on
    # top of a star gets pushed off it.
    # ------------------------------------------------------------------
    def _jitter_offset(k, total, radius=0.010):
        if total <= 1:
            return 0.0, 0.0
        angle = 2 * np.pi * k / total
        return radius * np.cos(angle), radius * np.sin(angle)

    def _resolve_collisions(points, decimals=2):
        groups = defaultdict(list)
        for i, (x, y) in enumerate(points):
            groups[(round(x, decimals), round(y, decimals))].append(i)
        offsets = [(0.0, 0.0)] * len(points)
        for idxs in groups.values():
            for k, i in enumerate(idxs):
                offsets[i] = _jitter_offset(k, len(idxs))
        return offsets

    # Build a single unified list of every marker to be drawn.
    markers = []

    bo = best_overall(df)
    if bo is not None:
        markers.append({
            "kind": "star_overall",
            "x": bo["p1"], "y": bo["p2"],
            "color": "gold", "size": 350,
            "label": f'Best overall acc ({bo["train_acc"]:.2f})',
        })

    profile_star_indices = {}   # id(prof) -> index in markers list
    for prof in cond["profiles"]:
        t1 = prof.get("p_alpha_1")
        t2 = prof.get("p_alpha_2")
        if t1 is None or t2 is None:
            continue
        n_str = f" (n={prof['n']})" if prof.get("n") is not None else ""
        profile_star_indices[id(prof)] = len(markers)
        markers.append({
            "kind": "star_profile",
            "x": t1, "y": t2,
            "color": prof["color"], "size": 500,
            "label": f'{prof["label"]}{n_str}',
            "profile": prof,
        })

    first_x = True
    for prof in cond["profiles"]:
        t1 = prof.get("p_alpha_1")
        t2 = prof.get("p_alpha_2")
        if t1 is None or t2 is None:
            continue
        bh = best_humanlike_2d(df, t1, t2)
        if bh is None:
            continue
        markers.append({
            "kind": "x_fit",
            "x": bh["p1"], "y": bh["p2"],
            "color": prof["color"],
            "label": "Best GCM fit to human profile" if first_x else None,
            "profile": prof, "bh": bh,
            "star_index": profile_star_indices.get(id(prof)),
        })
        first_x = False

    # One collision pass across the whole set
    offsets = _resolve_collisions([(m["x"], m["y"]) for m in markers])
    for m, (dx, dy) in zip(markers, offsets):
        m["draw_x"] = m["x"] + dx
        m["draw_y"] = m["y"] + dy

    # ------------------------------------------------------------------
    # Draw everything using the jittered positions
    # ------------------------------------------------------------------
    boxes = []
    if bo is not None:
        boxes.append(("goldenrod",
                      format_param_box("Best overall training acc",
                                       bo, two_d=True)))

    for m in markers:
        if m["kind"] == "star_overall":
            ax.scatter([m["draw_x"]], [m["draw_y"]],
                       marker="*", s=m["size"],
                       color=m["color"], edgecolor="black", linewidth=1.8,
                       label=m["label"], zorder=5)

        elif m["kind"] == "star_profile":
            ax.scatter([m["draw_x"]], [m["draw_y"]],
                       marker="*", s=m["size"],
                       color=m["color"], edgecolor="black", linewidth=1.8,
                       label=m["label"], zorder=6)

        elif m["kind"] == "x_fit":
            # Dotted line from jittered X to jittered profile star
            if m["star_index"] is not None:
                star_m = markers[m["star_index"]]
                ax.plot([m["draw_x"], star_m["draw_x"]],
                        [m["draw_y"], star_m["draw_y"]],
                        color=m["color"], linestyle=":", linewidth=1.5,
                        alpha=0.7, zorder=4)
            ax.scatter([m["draw_x"]], [m["draw_y"]],
                       marker="X", s=140,
                       color=m["color"], edgecolor="black", linewidth=1.2,
                       label=m["label"], zorder=7)  # X on top of star

            boxes.append((
                m["color"],
                format_param_box(f"Best fit → {m['profile']['label']}",
                                 m["bh"], two_d=True)
            ))

    # ------------------------------------------------------------------
    # Render textboxes on the side panel, stacked top-to-bottom
    # ------------------------------------------------------------------
    n_boxes = len(boxes)
    if n_boxes > 0:
        box_height = 0.9 / n_boxes
        for i, (color, text) in enumerate(boxes):
            y_top = 0.98 - i * box_height
            side.text(0.02, y_top, text,
                      transform=side.transAxes,
                      fontsize=10, va='top', ha='left',
                      family='monospace',
                      bbox=dict(boxstyle="round,pad=0.6",
                                fc="lavender", ec=color, lw=2))

    # ------------------------------------------------------------------
    # Axis labels, title, legend, save
    # ------------------------------------------------------------------
    t1_coords = cond["test_items"][0]["coords"]
    t2_coords = cond["test_items"][1]["coords"]
    ax.set_xlabel(f'P(Alpha) for T1 = ({t1_coords[0]}, {t1_coords[1]})',
                  fontsize=11)
    ax.set_ylabel(f'P(Alpha) for T2 = ({t2_coords[0]}, {t2_coords[1]})',
                  fontsize=11)

    gamma_note = " (full grid)" if search_gamma else " (γ = 1)"
    filter_note = " | ≥80% train acc" if apply_filter else " | unfiltered"
    ax.set_title(
        f'{cond["experiment"]} — {cond["name"]} (joint response){gamma_note}{filter_note}',
        fontsize=13, fontweight='bold')
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_aspect('equal', adjustable='box')
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, -0.18),
              fontsize=9, ncol=2, framealpha=0.9)

    tag = "gamma" if search_gamma else "no_gamma"
    filt = "filtered" if apply_filter else "unfiltered"
    safe = cond["name"].replace(" ", "_")
    fname = f'joint_{safe}_{filt}_{tag}.png'
    plt.savefig(os.path.join(out_dir, fname), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  saved {fname}")

# ==========================================
# 7. PER-CONDITION HEATMAP (unchanged behavior, one file each)
# ==========================================
def plot_condition_heatmap(cond, c_vals, w_vals, gamma_val=1.0, apply_filter=True,
                           test_index=0):
    """Heatmap over (w, c) at fixed gamma, for a single test item of the condition."""
    test_pt = cond["test_items"][test_index]["coords"]
    W, C = np.meshgrid(w_vals, c_vals)
    Z = np.zeros_like(W)
    valid = 0
    for i in range(W.shape[0]):
        for j in range(W.shape[1]):
            acc = gcm_training_accuracy(cond["A"], cond["B"],
                                        C[i, j], W[i, j], gamma_val)
            if (not apply_filter) or acc >= 0.80:
                Z[i, j] = gcm_predict_alpha(test_pt, cond["A"], cond["B"],
                                            C[i, j], W[i, j], gamma_val)
                valid += 1
            else:
                Z[i, j] = np.nan

    fig, ax = plt.subplots(figsize=(8, 6))
    cmap = plt.cm.RdBu_r.copy()
    cmap.set_bad(color='lightgrey')

    if valid > 0:
        contour = ax.contourf(W, C, Z, levels=np.linspace(0, 1, 21), cmap=cmap)
        if np.nanmin(Z) <= 0.5 <= np.nanmax(Z):
            ax.contour(W, C, Z, levels=[0.5], colors='black',
                       linestyles='dashed', linewidths=2)
        fig.colorbar(contour, ax=ax, label='Predicted P(Alpha)')
    else:
        ax.set_facecolor('lightgrey')
        ax.text(0.5, 0.5, 'ZERO Valid Models', ha='center', va='center',
                fontsize=14, color='red', transform=ax.transAxes)

    test_pt = cond["test_items"][test_index]["coords"]
    ax.set_title(
        f'{cond["experiment"]} — {cond["name"]}\n'
        f'Test item: ({test_pt[0]}, {test_pt[1]}) | γ = {gamma_val} | '
        f'{"≥80% train acc" if apply_filter else "unfiltered"}\n'
        f'Valid models: {valid} / {W.size}',
        fontsize=12, fontweight='bold')
    ax.set_xlabel('Attention to Dim 1 (w)')
    ax.set_ylabel('Sensitivity (c)')
    fig.tight_layout()

    safe = cond["name"].replace(" ", "_")
    t_label = cond["test_items"][test_index]["label"].replace(" ", "").replace("(", "").replace(")", "")
    filt = "filtered" if apply_filter else "unfiltered"
    fname = f'heatmap_{safe}_{t_label}_{filt}_gamma{gamma_val}.png'
    plt.savefig(os.path.join(out_dir, fname), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  saved {fname}  |  valid = {valid}/{W.size}")

# ==========================================
# 8. DRIVER
# ==========================================
def run_condition(cond, c_vals, w_vals, gamma_vals,
                  apply_filter=True, search_gamma=False):
    print(f"\n[{cond['name']}]  viz = {cond['viz']}  "
          f"| gamma_search = {search_gamma}")
    df = sweep_parameter_space(cond, c_vals, w_vals, gamma_vals,
                               apply_filter=apply_filter)
    print(f"  {len(df)} parameterizations passed filter")

    if cond["viz"] == "1d":
        plot_1d_histogram(cond, df, apply_filter, search_gamma)
    elif cond["viz"] == "2d":
        plot_2d_joint_scatter(cond, df, apply_filter, search_gamma)
    else:
        raise ValueError(f"Unknown viz type: {cond['viz']}")

# ==========================================
# 9. EXECUTE
# ==========================================
if __name__ == "__main__":
    print("Starting GCM Simulations (per-condition)...")

    w_vals = np.linspace(0.0, 1.0, 40)
    c_vals = np.linspace(0.1, 15.0, 40)
    gamma_vals_fixed = [1.0]
    gamma_vals_grid  = np.linspace(0.5, 5.0, 15)

    # Histograms / joint scatters — fixed gamma
    for cond in conditions_list:
        run_condition(cond, c_vals, w_vals, gamma_vals_fixed,
                      apply_filter=True, search_gamma=False)

    # Histograms / joint scatters — with gamma 
    for cond in conditions_list:
        run_condition(cond, c_vals, w_vals, gamma_vals_grid,
                      apply_filter=True, search_gamma=True)

    # Heatmaps — per condition, per test item, at diagnostic gamma values
    for cond in conditions_list:
        for t_idx in range(len(cond["test_items"])):
            plot_condition_heatmap(cond, c_vals, w_vals,
                                   gamma_val=1.0, apply_filter=True,
                                   test_index=t_idx)
            plot_condition_heatmap(cond, c_vals, w_vals,
                                   gamma_val=4.0, apply_filter=True,
                                   test_index=t_idx)

    print(f"\nAll simulations complete! Check the '{out_dir}' folder.")