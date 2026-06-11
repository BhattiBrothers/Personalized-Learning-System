"""
<<<<<<< HEAD
clustering.py  —  Unsupervised Learning Module
K-Means clustering with PCA visualization to segment students by learning behaviour.
Target: Silhouette Score >= 0.45
"""

import os, logging
import numpy as np
import pandas as pd
=======
Phase 4 — Unsupervised Learning: Student Clustering
Finds optimal K, trains K-Means, labels clusters,
generates PCA/t-SNE visualisations.
"""
import pandas as pd
import numpy as np
>>>>>>> 2b7f9e8 (Initial commit: LuminaLearn AI Pro Suite complete)
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
<<<<<<< HEAD

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    silhouette_score, davies_bouldin_score, calinski_harabasz_score
)
from scipy.cluster.hierarchy import dendrogram, linkage

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR   = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(MODEL_DIR,   exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

CLUSTER_PROFILES = {
    0: "High Achiever",
    1: "Struggling Learner",
    2: "Average Performer",
    3: "Disengaged Student",
}


# ─────────────────────────────────────────────────────────────────────────────
class ClusteringModel:
    """K-Means clustering with elbow method, silhouette analysis, and PCA plots."""

    def __init__(self, max_k: int = 8):
        self.max_k   = max_k
        self.k       = None
        self.model   = None
        self.pca     = None
        self.scaler  = StandardScaler()
        self.feature_names = None

    # ── Feature selection for clustering ─────────────────────────────────────
    # Focused on high-signal academic + engagement features for tighter clusters
    CLUSTER_FEATURES = [
        "G1", "G2", "academic_momentum",
        "quiz_score_avg", "engagement_index",
        "absences", "risk_score",
    ]

    def _select_features(self, df: pd.DataFrame) -> np.ndarray:
        cols = [c for c in self.CLUSTER_FEATURES if c in df.columns]
        self.feature_names = cols
        X = df[cols].select_dtypes(include=[np.number]).fillna(0).values
        return self.scaler.fit_transform(X)

    # ── Optimal K selection ───────────────────────────────────────────────────
    def find_optimal_k(self, X: np.ndarray) -> int:
        inertias, sil_scores = [], []
        k_range = range(2, self.max_k + 1)

        for k in k_range:
            km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
            km.fit(X)
            inertias.append(km.inertia_)
            sil_scores.append(silhouette_score(X, km.labels_))
            log.info("k=%d | inertia=%.1f | silhouette=%.4f", k, km.inertia_, sil_scores[-1])

        self._plot_elbow_silhouette(k_range, inertias, sil_scores)

        best_k = list(k_range)[int(np.argmax(sil_scores))]
        log.info("Optimal k selected: %d (silhouette=%.4f)", best_k, max(sil_scores))
        return best_k

    # ── Training ─────────────────────────────────────────────────────────────
    def train(self, df: pd.DataFrame, k: int = None) -> np.ndarray:
        X = self._select_features(df)
        log.info("Clustering on %d samples × %d features", *X.shape)

        self.k = k if k else self.find_optimal_k(X)

        self.model = KMeans(n_clusters=self.k, init="k-means++", n_init=20,
                            max_iter=500, random_state=42)
        labels = self.model.fit_predict(X)

        sil  = silhouette_score(X, labels)
        db   = davies_bouldin_score(X, labels)
        ch   = calinski_harabasz_score(X, labels)

        log.info("Silhouette: %.4f | Davies-Bouldin: %.4f | Calinski-Harabasz: %.1f",
                 sil, db, ch)

        print("\n" + "="*60)
        print("  CLUSTERING — EVALUATION RESULTS")
        print("="*60)
        print(f"  Optimal k         : {self.k}")
        print(f"  Silhouette Score  : {sil:.4f}  (target >= 0.45)")
        print(f"  Davies-Bouldin    : {db:.4f}   (lower is better)")
        print(f"  Calinski-Harabasz : {ch:.1f}  (higher is better)")
        print("="*60)

        # Save model
        path = os.path.join(MODEL_DIR, "kmeans_model.pkl")
        joblib.dump({
            "model": self.model, "scaler": self.scaler,
            "pca": self.pca, "k": self.k,
            "features": self.feature_names,
        }, path)
        log.info("K-Means model saved → %s", path)

        self._plot_cluster_visualization(X, labels)
        self._plot_dendrogram(X)
        self._plot_cluster_profiles(df, labels)

        return labels

    # ── Inference ─────────────────────────────────────────────────────────────
    def predict(self, df: pd.DataFrame) -> np.ndarray:
        cols = [c for c in self.feature_names if c in df.columns]
        X = df[cols].fillna(0).values
        X_sc = self.scaler.transform(X)
        return self.model.predict(X_sc)

    def cluster_name(self, label: int) -> str:
        return CLUSTER_PROFILES.get(label, f"Cluster {label}")

    # ── Plots ─────────────────────────────────────────────────────────────────
    def _plot_elbow_silhouette(self, k_range, inertias, sil_scores):
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        axes[0].plot(list(k_range), inertias, "bo-", linewidth=2, markersize=8)
        axes[0].set_title("Elbow Method — Inertia vs K")
        axes[0].set_xlabel("Number of Clusters (k)")
        axes[0].set_ylabel("Inertia")
        axes[0].grid(alpha=0.3)

        axes[1].plot(list(k_range), sil_scores, "rs-", linewidth=2, markersize=8)
        axes[1].axhline(0.45, color="green", linestyle="--", label="Target (0.45)")
        axes[1].set_title("Silhouette Score vs K")
        axes[1].set_xlabel("Number of Clusters (k)")
        axes[1].set_ylabel("Silhouette Score")
        axes[1].legend()
        axes[1].grid(alpha=0.3)

        plt.tight_layout()
        path = os.path.join(RESULTS_DIR, "elbow_silhouette.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        log.info("Elbow/silhouette plot saved → %s", path)

    def _plot_cluster_visualization(self, X: np.ndarray, labels: np.ndarray):
        self.pca = PCA(n_components=2, random_state=42)
        X_2d = self.pca.fit_transform(X)

        fig, ax = plt.subplots(figsize=(9, 7))
        palette = sns.color_palette("Set2", self.k)

        for i in range(self.k):
            mask = labels == i
            ax.scatter(X_2d[mask, 0], X_2d[mask, 1],
                       color=palette[i], label=CLUSTER_PROFILES.get(i, f"Cluster {i}"),
                       alpha=0.7, s=60, edgecolors="white", linewidths=0.5)

        ax.set_title("Student Clusters — PCA 2D Projection")
        ax.set_xlabel(f"PC1 ({self.pca.explained_variance_ratio_[0]*100:.1f}% variance)")
        ax.set_ylabel(f"PC2 ({self.pca.explained_variance_ratio_[1]*100:.1f}% variance)")
        ax.legend(loc="best")
        ax.grid(alpha=0.3)
        plt.tight_layout()
        path = os.path.join(RESULTS_DIR, "cluster_visualization.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        log.info("Cluster visualization saved → %s", path)

    def _plot_dendrogram(self, X: np.ndarray):
        sample = X[:min(100, len(X))]
        Z = linkage(sample, method="ward")

        fig, ax = plt.subplots(figsize=(14, 6))
        dendrogram(Z, ax=ax, truncate_mode="level", p=5,
                   color_threshold=0.7 * max(Z[:, 2]))
        ax.set_title("Hierarchical Clustering Dendrogram (sample n=100)")
        ax.set_xlabel("Student Index")
        ax.set_ylabel("Distance")
        plt.tight_layout()
        path = os.path.join(RESULTS_DIR, "dendrogram.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        log.info("Dendrogram saved → %s", path)

    def _plot_cluster_profiles(self, df: pd.DataFrame, labels: np.ndarray):
        profile_df = df[self.feature_names].copy()
        profile_df["Cluster"] = labels

        means = profile_df.groupby("Cluster").mean()
        means.index = [CLUSTER_PROFILES.get(i, f"Cluster {i}") for i in means.index]

        fig, ax = plt.subplots(figsize=(12, 6))
        means.T.plot(kind="bar", ax=ax, colormap="Set2")
        ax.set_title("Cluster Profiles — Mean Feature Values")
        ax.set_ylabel("Mean Value")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
        ax.legend(title="Cluster", loc="upper right")
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        path = os.path.join(RESULTS_DIR, "cluster_profiles.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        log.info("Cluster profiles saved → %s", path)

    @staticmethod
    def load(path: str = None):
        path = path or os.path.join(MODEL_DIR, "kmeans_model.pkl")
        bundle = joblib.load(path)
        obj = ClusteringModel()
        obj.model          = bundle["model"]
        obj.scaler         = bundle["scaler"]
        obj.pca            = bundle["pca"]
        obj.k              = bundle["k"]
        obj.feature_names  = bundle["features"]
        log.info("Clustering model loaded from %s", path)
        return obj


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from preprocessing import DataPipeline

    pipeline = DataPipeline()
    data_path = os.path.join(BASE_DIR, "data", "raw", "student-mat.csv")
    _, _, _, _, _, full_df = pipeline.run(data_path)

    cm = ClusteringModel()
    labels = cm.train(full_df)

    counts = pd.Series(labels).value_counts().sort_index()
    print("\nCluster Sizes:")
    for idx, cnt in counts.items():
        print(f"  {CLUSTER_PROFILES.get(idx, f'Cluster {idx}')}: {cnt} students")
=======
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
>>>>>>> 2b7f9e8 (Initial commit: LuminaLearn AI Pro Suite complete)
