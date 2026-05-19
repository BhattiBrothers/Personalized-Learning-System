# Personalized Learning System
**Group 9** — Alishbah Shahid · Adeel Siddique · M. Umer · M. Umer Bhatti

A multi-paradigm ML system that predicts student grades, segments learners by behaviour, and dynamically recommends content difficulty.

---

## Architecture

```
src/
├── preprocessing.py   — Data loading, feature engineering, scaling
├── supervised.py      — Random Forest + XGBoost + GBM ensemble (grade prediction)
├── clustering.py      — K-Means clustering + PCA visualization (student segmentation)
├── rl_agent.py        — Q-Learning agent (adaptive difficulty recommendation)
└── pipeline.py        — Unified integration pipeline
main.py                — Entry point
```

---

## Setup

```bash
# 1. Create virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Place dataset
#    Download student-mat.csv from UCI ML Repository and place at:
#    data/raw/student-mat.csv
#    If absent, synthetic data is generated automatically.
```

---

## Run

```bash
# Full pipeline (preprocessing + train all models + generate plots)
python main.py

# With custom dataset path
python main.py --data path/to/student-mat.csv

# Faster run (fewer RL episodes)
python main.py --episodes 2000

# Skip RL training
python main.py --no-rl
```

---

## Run individual modules

```bash
# Preprocessing only
python src/preprocessing.py

# Supervised learning only
python src/supervised.py

# Clustering only
python src/clustering.py

# RL agent only
python src/rl_agent.py

# Integration pipeline only
python src/pipeline.py
```

---

## Outputs

| Path | Description |
|------|-------------|
| `models/supervised_model.pkl` | Trained ensemble classifier |
| `models/kmeans_model.pkl` | Trained K-Means model |
| `models/rl_agent.npy` | Learned Q-table |
| `models/scaler.pkl` | Fitted StandardScaler |
| `results/grade_distributions.png` | Grade class distribution |
| `results/correlation_heatmap.png` | Feature correlation matrix |
| `results/confusion_matrix.png` | Supervised model confusion matrix |
| `results/feature_importance.png` | Top 15 feature importances |
| `results/elbow_silhouette.png` | Elbow + silhouette analysis |
| `results/cluster_visualization.png` | PCA 2D cluster plot |
| `results/cluster_profiles.png` | Mean feature values per cluster |
| `results/dendrogram.png` | Hierarchical clustering dendrogram |
| `results/rl_training_results.png` | RL training curves + policy heatmap |
| `training.log` | Full training log |

---

## Performance Targets

| Component | Metric | Target |
|-----------|--------|--------|
| Supervised | Accuracy | ≥ 85% |
| Supervised | Weighted F1 | ≥ 0.80 |
| Clustering | Silhouette Score | ≥ 0.45 |
| RL Agent | Avg Reward Improvement | +15 to +25 |
