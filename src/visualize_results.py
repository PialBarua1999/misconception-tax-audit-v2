"""Generate the 3 publication-grade figures (300 DPI PNG) from uploaded datasets."""

from __future__ import annotations
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import DATA_PROCESSED_DIR, FIGURES_DIR, REPORTS_DIR

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})


def plot_figure1_flow(summary: dict) -> None:
    flow = summary["participant_flow"]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.axis("off")
    boxes = [
        (0.5, 0.84, f"Invited Students\nn = {flow['n_invited']} (3 Colleges)", "#E8F0FE"),
        (0.5, 0.56, f"Excluded (Protocol Criteria)\nBlank >50%: {flow['n_excluded_blank']} | Flatlining >80%: {flow['n_excluded_flatline']} (Total = {flow['n_excluded_total']}, {flow['attrition_rate_pct']}%)", "#FCE8E6"),
        (0.5, 0.30, f"Valid Analyzed Sample\nn = {flow['n_valid_analyzed']}", "#E6F4EA"),
    ]
    for x, y, text, color in boxes:
        ax.text(x, y, text, ha="center", va="center", fontsize=10.5, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.55", facecolor=color, edgecolor="#3C4043", lw=1.2), transform=ax.transAxes)
    for y_start, y_end in ((0.74, 0.66), (0.46, 0.38)):
        ax.annotate("", xy=(0.5, y_end), xytext=(0.5, y_start), arrowprops=dict(arrowstyle="->", lw=1.5, color="#3C4043"), xycoords="axes fraction")
    forms_info = [
        ("Form A", f"n={flow['form_counts'].get('A', 0)}\nB1: Human | B2: Zero | B3: Aware", 0.17),
        ("Form B", f"n={flow['form_counts'].get('B', 0)}\nB1: Zero | B2: Aware | B3: Human", 0.50),
        ("Form C", f"n={flow['form_counts'].get('C', 0)}\nB1: Aware | B2: Human | B3: Zero", 0.83),
    ]
    for title, desc, x in forms_info:
        ax.text(x, 0.09, f"{title}\n{desc}", ha="center", va="center", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.45", facecolor="#FEF7E0", edgecolor="#5F6368", lw=1.0), transform=ax.transAxes)
        ax.annotate("", xy=(x, 0.17), xytext=(0.5, 0.23), arrowprops=dict(arrowstyle="->", lw=1.1, color="#5F6368"), xycoords="axes fraction")
    ax.set_title("Figure 1. Participant Flow & 3-Form Latin Square Counterbalancing", fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "figure1_participant_flow.png", dpi=300)
    plt.close(fig)


def plot_figure2_occ(clean: pd.DataFrame) -> None:
    student_score = clean.groupby("student_id")["is_correct"].sum()
    theta = (student_score - student_score.mean()) / (student_score.std() + 1e-9)
    df = clean.merge(theta.rename("theta"), on="student_id")
    df["theta_bin"] = pd.qcut(df["theta"], q=5, labels=["-1.5", "-0.7", "0.0", "+0.7", "+1.5"], duplicates="drop")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.0), sharey=True)
    for ax, cond in zip(axes, ("Human", "LLM_ZeroShot", "LLM_MisconceptionAware")):
        sub = df[df["source"] == cond]
        grouped = sub.groupby("theta_bin", observed=False)["is_correct"].agg(["mean"]).reset_index()
        x = np.arange(len(grouped))
        p_corr = grouped["mean"].to_numpy()
        ax.plot(x, p_corr, marker="o", lw=2.2, color="#1A73E8", label="Correct Key")
        ax.plot(x, 1.0 - p_corr, marker="s", lw=2.0, ls="--", color="#D93025", label="Combined Distractors")
        ax.set_xticks(x)
        ax.set_xticklabels(grouped["theta_bin"])
        ax.set_xlabel("Latent Ability (theta)")
        ax.set_title(cond.replace("_", " "), fontweight="bold")
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Selection Probability")
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle("Figure 2. Empirical Option Characteristic Curves (OCCs) by Authoring Source", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "figure2_occ_curves.png", dpi=300)
    plt.close(fig)


def plot_figure3_tax(dist_df: pd.DataFrame) -> None:
    grp = dist_df.groupby(["bloom_group", "source"]).agg(
        nfd_pct=("is_nfd", lambda s: 100.0 * s.mean()),
        amb_pct=("is_ambiguous", lambda s: 100.0 * s.mean()),
    ).reset_index()
    bloom_groups = ["Remember/Understand", "Apply/Analyze"]
    x = np.arange(len(bloom_groups))
    width = 0.34
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    for ax, metric, title in zip(axes, ("nfd_pct", "amb_pct"), ("NFD Tax (%pt excess over Human)", "Ambiguity Tax (%pt excess over Human)")):
        base = grp[grp["source"] == "Human"].set_index("bloom_group")[metric]
        zero = grp[grp["source"] == "LLM_ZeroShot"].set_index("bloom_group")[metric] - base
        aware = grp[grp["source"] == "LLM_MisconceptionAware"].set_index("bloom_group")[metric] - base
        ax.bar(x - width / 2, [zero[b] for b in bloom_groups], width, label="LLM Zero-shot", color="#E37400")
        ax.bar(x + width / 2, [aware[b] for b in bloom_groups], width, label="LLM Misconception-aware", color="#1E8E3E")
        ax.axhline(0, color="#3C4043", lw=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels(bloom_groups)
        ax.set_ylabel("Excess Percentage Points (%pt)")
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False)
    fig.suptitle("Figure 3. Misconception Tax Comparison by Bloom's Taxonomy Level", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "figure3_misconception_tax.png", dpi=300)
    plt.close(fig)


def main() -> None:
    with (REPORTS_DIR / "analysis_summary.json").open(encoding="utf-8") as f:
        summary = json.load(f)
    clean = pd.read_csv(DATA_PROCESSED_DIR / "responses_clean.csv")
    dist_df = pd.read_csv(DATA_PROCESSED_DIR / "ctt_distractors.csv")
    plot_figure1_flow(summary)
    plot_figure2_occ(clean)
    plot_figure3_tax(dist_df)
    print(f"[OK] Saved all 3 publication figures to: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
