"""
Phase 4 — Unsupervised Learning: Student Clustering
Finds optimal K, trains K-Means, labels clusters,
generates PCA/t-SNE visualisations.
"""
import pandas as pd
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

import sys
sys.path.insert(0, str(Path(__file__).parent))
from config import DATA_PROC, MODELS, FIGURES, RANDOM_STATE, CLUSTER_LABELS

FIGURES.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

# ── Feature selection for clustering (no grade labels!) ───────────────────────
CLUSTER_FEATURES = [
    "studytime", "freetime", "goout", "health", "absences",
    "engagement_score", "consistency_score", "support_index",
    "famrel", "Dalc", "Walc", "traveltime", "activities",
    "internet", "romantic",
]

def load_data():
    train = pd.read_csv(DATA_PROC / "train.csv")
    test  = pd.read_csv(DATA_PROC / "test.csv")
    full  = pd.concat([train, test], ignore_index=True)
    avail = [c for c in CLUSTER_FEATURES if c in full.columns]
    print(f"Clustering features used: {avail}")
    return full, full[avail]

# ── Find optimal K ─────────────────────────────────────────────────────────────
def find_optimal_k(X, k_range=range(2, 10)):
    inertias, silhouettes, dbs = [], [], []

    for k in k_range:
        km = KMeans(n_clusters=k, init="k-means++", n_init=15, random_state=RANDOM_STATE)
        labels = km.fit_predict(X)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X, labels))
        dbs.append(davies_bouldin_score(X, labels))

    # Plot elbow + silhouette
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(list(k_range), inertias, "o-", color="#1A73E8", linewidth=2)
    axes[0].set_title("Elbow Method — Inertia", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("K"); axes[0].set_ylabel("Inertia")

    axes[1].plot(list(k_range), silhouettes, "o-", color="#34A853", linewidth=2)
    axes[1].set_title("Silhouette Score", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("K"); axes[1].set_ylabel("Score")
    best_k = list(k_range)[int(np.argmax(silhouettes))]
    axes[1].axvline(x=best_k, color="red", linestyle="--", label=f"Best K={best_k}")
    axes[1].legend()

    axes[2].plot(list(k_range), dbs, "o-", color="#EA4335", linewidth=2)
    axes[2].set_title("Davies-Bouldin Score (lower=better)", fontsize=12, fontweight="bold")
    axes[2].set_xlabel("K"); axes[2].set_ylabel("Score")

    plt.suptitle("Optimal K Selection", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES / "10_optimal_k_selection.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: 10_optimal_k_selection.png")
    print(f"Silhouette scores: { {k: round(s,3) for k,s in zip(k_range, silhouettes)} }")
    print(f"Best K by silhouette: {best_k}")
    return best_k

# ── Train K-Means ─────────────────────────────────────────────────────────────
def train_kmeans(X, k=4):
    km = KMeans(n_clusters=k, init="k-means++", n_init=20,
                max_iter=500, random_state=RANDOM_STATE)
    labels = km.fit_predict(X)
    sil = silhouette_score(X, labels)
    print(f"K-Means K={k}: Silhouette = {sil:.3f}")
    joblib.dump(km, MODELS / "kmeans_model.pkl")
    print(f"K-Means saved → {MODELS/'kmeans_model.pkl'}")
    return km, labels

# ── Auto-assign meaningful label to each cluster ──────────────────────────────
def assign_cluster_labels(df_full, cluster_col, labels):
    """Sort clusters by mean grade (G1+G2+absences) and assign names."""
    df_full = df_full.copy()
    df_full["_cluster_raw"] = labels

    # Sort by absences ASC + studytime DESC to rank cluster quality
    perf_cols = [c for c in ["studytime","absences","engagement_score"] if c in df_full.columns]
    summary = df_full.groupby("_cluster_raw")[perf_cols].mean()

    # Rank: high studytime + low absences = best cluster
    summary["rank_score"] = (
          summary.get("studytime", 0) * 2
        - summary.get("absences",  0) * 0.5
        + summary.get("engagement_score", 0)
    )
    rank_order = summary["rank_score"].sort_values(ascending=False).index.tolist()

    label_map = {raw_id: CLUSTER_LABELS[new_id]
                 for new_id, raw_id in enumerate(rank_order)}
    df_full[cluster_col] = df_full["_cluster_raw"].map(label_map)
    print("Cluster label mapping:", label_map)
    return df_full, label_map

# ── PCA visualisation ─────────────────────────────────────────────────────────
def plot_pca(X, labels, label_map):
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X)

    cluster_names = [label_map[l] for l in labels]
    unique_labels = list(CLUSTER_LABELS.values())
    colors = ["#1A73E8","#34A853","#EA4335","#FBBC04"]

    fig, ax = plt.subplots(figsize=(9, 6))
    for lbl, col in zip(unique_labels, colors):
        mask = np.array(cluster_names) == lbl
        ax.scatter(coords[mask, 0], coords[mask, 1],
                   label=lbl, color=col, alpha=0.65, s=40)
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
    ax.set_title("Student Clusters — PCA (2D)", fontsize=13, fontweight="bold")
    ax.legend(title="Cluster", fontsize=9)
    plt.tight_layout()
    plt.savefig(FIGURES / "11_pca_clusters.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: 11_pca_clusters.png")
    return coords

# ── t-SNE visualisation ───────────────────────────────────────────────────────
def plot_tsne(X, labels, label_map):
    print("Computing t-SNE (may take ~30 sec)...")
    tsne = TSNE(n_components=2, perplexity=30, max_iter=1000,
                random_state=RANDOM_STATE)
    coords = tsne.fit_transform(X)

    cluster_names = [label_map[l] for l in labels]
    unique_labels = list(CLUSTER_LABELS.values())
    colors = ["#1A73E8","#34A853","#EA4335","#FBBC04"]

    fig, ax = plt.subplots(figsize=(9, 6))
    for lbl, col in zip(unique_labels, colors):
        mask = np.array(cluster_names) == lbl
        ax.scatter(coords[mask, 0], coords[mask, 1],
                   label=lbl, color=col, alpha=0.65, s=40)
    ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")
    ax.set_title("Student Clusters — t-SNE (2D)", fontsize=13, fontweight="bold")
    ax.legend(title="Cluster", fontsize=9)
    plt.tight_layout()
    plt.savefig(FIGURES / "12_tsne_clusters.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: 12_tsne_clusters.png")

# ── Cluster profile summary ───────────────────────────────────────────────────
def plot_cluster_profiles(df_full, cluster_col):
    cols = [c for c in ["studytime","absences","engagement_score","support_index","famrel","health"]
            if c in df_full.columns]
    profile = df_full.groupby(cluster_col)[cols].mean().round(2)
    print("\n=== Cluster Profiles ===")
    print(profile.to_string())

    fig, axes = plt.subplots(1, len(cols), figsize=(16, 4))
    colors = ["#1A73E8","#34A853","#EA4335","#FBBC04"]
    for ax, col in zip(axes, cols):
        vals = [profile.loc[l, col] if l in profile.index else 0
                for l in CLUSTER_LABELS.values()]
        bars = ax.bar(range(4), vals, color=colors, edgecolor="white")
        ax.set_xticks(range(4))
        ax.set_xticklabels([l[:7] for l in CLUSTER_LABELS.values()], rotation=45, fontsize=7)
        ax.set_title(col, fontsize=10, fontweight="bold")
    plt.suptitle("Cluster Profile Comparison", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES / "13_cluster_profiles.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: 13_cluster_profiles.png")
    return profile

def run():
    print("\n=== PHASE 4: Unsupervised Learning — Clustering ===\n")
    df_full, X = load_data()

    # Find optimal K
    best_k = find_optimal_k(X)
    # Force K=4 to match our 4 named clusters
    K = 4
    print(f"Using K={K} for 4 named learning-style clusters\n")

    km, labels = train_kmeans(X, k=K)

    df_full, label_map = assign_cluster_labels(df_full, "cluster", labels)

    # Cluster distribution
    print("\nCluster counts:")
    print(df_full["cluster"].value_counts())
    sil = silhouette_score(X, labels)
    ch  = calinski_harabasz_score(X, labels)
    db  = davies_bouldin_score(X, labels)
    print(f"\nFinal Cluster Evaluation:")
    print(f"  Silhouette Score       : {sil:.3f}  (higher = better, max 1.0)")
    print(f"  Calinski-Harabasz Index: {ch:.1f}   (higher = better)")
    print(f"  Davies-Bouldin Score   : {db:.3f}  (lower = better)")

    # Visualisations
    plot_pca(X.values, labels, label_map)
    plot_tsne(X.values, labels, label_map)
    plot_cluster_profiles(df_full, "cluster")

    # Save cluster labels
    df_full[["cluster"]].to_csv(DATA_PROC / "cluster_labels.csv", index=True)
    print(f"\nCluster labels saved → {DATA_PROC/'cluster_labels.csv'}")

    return km, labels, df_full

if __name__ == "__main__":
    run()
