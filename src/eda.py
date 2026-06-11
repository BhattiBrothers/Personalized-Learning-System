"""
Phase 2 — Exploratory Data Analysis
Generates and saves all EDA plots to reports/figures/
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent))
from config import DATA_RAW, REPORTS, FIGURES

FIGURES.mkdir(parents=True, exist_ok=True)
plt.style.use("seaborn-v0_8-whitegrid")
PALETTE = "Blues_d"

def load():
    df = pd.read_csv(DATA_RAW / "student-mat.csv", sep=None, engine="python")
    df["performance"] = df["G3"].apply(
        lambda v: "Fail" if v<=9 else "Pass" if v<=13 else "Merit" if v<=16 else "Distinction"
    )
    return df

# ── 1. Grade distribution ─────────────────────────────────────────────────────
def plot_grade_distribution(df):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].hist(df["G3"], bins=20, color="#1A73E8", edgecolor="white")
    axes[0].set_title("G3 (Final Grade) Distribution", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Grade (0-20)")
    axes[0].set_ylabel("Number of Students")

    order = ["Fail","Pass","Merit","Distinction"]
    colors = ["#D32F2F","#F57C00","#388E3C","#1565C0"]
    counts = [df["performance"].value_counts()[c] for c in order]
    bars = axes[1].bar(order, counts, color=colors, edgecolor="white")
    for bar, count in zip(bars, counts):
        axes[1].text(bar.get_x()+bar.get_width()/2, bar.get_height()+3,
                     str(count), ha="center", fontsize=10)
    axes[1].set_title("Performance Class Distribution", fontsize=13, fontweight="bold")
    axes[1].set_ylabel("Number of Students")

    plt.tight_layout()
    plt.savefig(FIGURES / "01_grade_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: 01_grade_distribution.png")

# ── 2. Correlation heatmap ────────────────────────────────────────────────────
def plot_correlation(df):
    num_cols = ["age","Medu","Fedu","traveltime","studytime","failures",
                "famrel","freetime","goout","Dalc","Walc","health","absences",
                "G1","G2","G3"]
    corr = df[num_cols].corr()

    fig, ax = plt.subplots(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, cmap="RdYlBu_r", center=0,
                annot=True, fmt=".2f", linewidths=0.5,
                cbar_kws={"shrink":0.8}, ax=ax, annot_kws={"size":8})
    ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold", pad=15)
    plt.tight_layout()
    plt.savefig(FIGURES / "02_correlation_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: 02_correlation_heatmap.png")

# ── 3. Key feature vs Grade ───────────────────────────────────────────────────
def plot_key_features(df):
    features = ["studytime","absences","failures","famrel","Medu"]
    labels   = ["Study Time","Absences","Past Failures","Family Relations","Mother Education"]
    fig, axes = plt.subplots(1, 5, figsize=(18, 4))

    for ax, feat, lbl in zip(axes, features, labels):
        order = ["Fail","Pass","Merit","Distinction"]
        data  = [df.loc[df.performance==cat, feat].values for cat in order]
        bp = ax.boxplot(data, patch_artist=True,
                        boxprops=dict(facecolor="#1A73E8", alpha=0.7),
                        medianprops=dict(color="white", linewidth=2))
        ax.set_xticklabels(order, rotation=30, fontsize=8)
        ax.set_title(lbl, fontsize=11, fontweight="bold")
        ax.set_ylabel(feat)

    plt.suptitle("Key Features vs Performance Class", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(FIGURES / "03_key_features_vs_grade.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: 03_key_features_vs_grade.png")

# ── 4. Absences vs G3 scatter ─────────────────────────────────────────────────
def plot_absences_scatter(df):
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {"Fail":"#D32F2F","Pass":"#F57C00","Merit":"#388E3C","Distinction":"#1565C0"}
    for perf, grp in df.groupby("performance"):
        ax.scatter(grp.absences, grp.G3, label=perf,
                   color=colors[perf], alpha=0.6, s=30)
    ax.set_xlabel("Number of Absences", fontsize=11)
    ax.set_ylabel("Final Grade (G3)", fontsize=11)
    ax.set_title("Absences vs Final Grade", fontsize=13, fontweight="bold")
    ax.legend(title="Performance")
    plt.tight_layout()
    plt.savefig(FIGURES / "04_absences_vs_grade.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: 04_absences_vs_grade.png")

# ── 5. Gender + address breakdown ────────────────────────────────────────────
def plot_demographics(df):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    order = ["Fail","Pass","Merit","Distinction"]

    for ax, col, title in zip(axes, ["sex","address"], ["Sex","Address (U=Urban, R=Rural)"]):
        ct = pd.crosstab(df[col], df["performance"])[order]
        ct.plot(kind="bar", ax=ax, colormap="Blues", edgecolor="white")
        ax.set_title(f"Performance by {title}", fontsize=12, fontweight="bold")
        ax.set_xlabel(col)
        ax.set_ylabel("Count")
        ax.legend(title="Performance", fontsize=8)
        ax.tick_params(axis="x", rotation=0)

    plt.tight_layout()
    plt.savefig(FIGURES / "05_demographics.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: 05_demographics.png")

# ── 6. Study time distribution ────────────────────────────────────────────────
def plot_studytime(df):
    fig, ax = plt.subplots(figsize=(8, 4))
    order  = ["Fail","Pass","Merit","Distinction"]
    colors = ["#D32F2F","#F57C00","#388E3C","#1565C0"]
    means  = [df.loc[df.performance==c,"studytime"].mean() for c in order]
    bars   = ax.bar(order, means, color=colors, edgecolor="white")
    for bar, v in zip(bars, means):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.02,
                f"{v:.2f}", ha="center", fontsize=10)
    ax.set_title("Average Study Time per Performance Class", fontsize=13, fontweight="bold")
    ax.set_ylabel("Average Study Time (1=<2h, 2=2-5h, 3=5-10h, 4=>10h)")
    ax.set_ylim(0, 5)
    plt.tight_layout()
    plt.savefig(FIGURES / "06_studytime_by_class.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: 06_studytime_by_class.png")

def plot_pairplot(df):
    """Pairplot: studytime, absences, failures vs G3."""
    order  = ["Fail","Pass","Merit","Distinction"]
    colors = {"Fail":"#EA4335","Pass":"#FBBC04","Merit":"#1A73E8","Distinction":"#34A853"}
    cols   = ["studytime","absences","failures","G1","G2","G3"]
    fig, axes = plt.subplots(len(cols)-1, len(cols)-1, figsize=(14,12))

    for i, cy in enumerate(cols[1:]):
        for j, cx in enumerate(cols[:-1]):
            ax = axes[i][j]
            if j > i:
                ax.set_visible(False)
                continue
            for grade in order:
                sub = df[df["performance"]==grade]
                ax.scatter(sub[cx], sub[cy], alpha=0.4, s=12,
                           color=colors[grade], label=grade)
            ax.set_xlabel(cx, fontsize=8)
            ax.set_ylabel(cy, fontsize=8)
            ax.tick_params(labelsize=7)

    handles = [plt.Line2D([0],[0], marker='o', color='w',
               markerfacecolor=colors[g], markersize=8, label=g) for g in order]
    fig.legend(handles=handles, loc="upper right", fontsize=9)
    plt.suptitle("Pairplot — Key Academic Features by Grade", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES / "16_pairplot.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: 16_pairplot.png")


def plot_violin(df):
    """Violin plot: engagement_score distribution per grade."""
    order  = ["Fail","Pass","Merit","Distinction"]
    colors = ["#EA4335","#FBBC04","#1A73E8","#34A853"]

    # Compute engagement_score if not present
    if "engagement_score" not in df.columns:
        df = df.copy()
        act = df["activities"].map({"yes":2,"no":0}) if df["activities"].dtype==object else df["activities"]*2
        net = df["internet"].map({"yes":1,"no":0}) if df["internet"].dtype==object else df["internet"]
        df["engagement_score"] = (df["studytime"]*3 - df["absences"]*0.3 + act + net + df["freetime"]*0.5)

    fig, axes = plt.subplots(1, 2, figsize=(13,5))

    # Violin: engagement_score
    data_e = [df[df["performance"]==g]["engagement_score"].dropna().values for g in order]
    parts  = axes[0].violinplot(data_e, positions=range(4), showmedians=True)
    for pc, c in zip(parts["bodies"], colors):
        pc.set_facecolor(c); pc.set_alpha(0.7)
    axes[0].set_xticks(range(4)); axes[0].set_xticklabels(order)
    axes[0].set_title("Engagement Score by Grade", fontweight="bold")
    axes[0].set_ylabel("Engagement Score")

    # Violin: absences
    data_a = [df[df["performance"]==g]["absences"].values for g in order]
    parts2 = axes[1].violinplot(data_a, positions=range(4), showmedians=True)
    for pc, c in zip(parts2["bodies"], colors):
        pc.set_facecolor(c); pc.set_alpha(0.7)
    axes[1].set_xticks(range(4)); axes[1].set_xticklabels(order)
    axes[1].set_title("Absences by Grade", fontweight="bold")
    axes[1].set_ylabel("Number of Absences")

    plt.suptitle("Distribution Analysis — Engagement & Absences per Grade",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES / "17_violin_plots.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: 17_violin_plots.png")


def run():
    df = load()
    print(f"\nDataset: {df.shape[0]} students, {df.shape[1]} columns")
    print("\nPerformance class counts:")
    print(df["performance"].value_counts())
    print("\nGenerating EDA plots...")
    plot_grade_distribution(df)
    plot_correlation(df)
    plot_key_features(df)
    plot_absences_scatter(df)
    plot_demographics(df)
    plot_studytime(df)
    plot_pairplot(df)
    plot_violin(df)
    print(f"\nAll plots saved to: {FIGURES}")
    return df

if __name__ == "__main__":
    run()
