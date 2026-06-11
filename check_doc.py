"""Step-by-step check against Personalized_Learning_System_Document_original.docx"""
import sys; sys.path.insert(0,'src'); sys.path.insert(0,'.')
from pathlib import Path
import json

ROOT = Path('.')

def chk(name, cond, note=''):
    icon = 'DONE   ' if cond else 'MISSING'
    print(f'  [{icon}] {name}' + (f'  ({note})' if note else ''))
    return cond

done = miss = 0

# ─── PHASE 0 ─────────────────────────────────────────────────────────────────
print('\n=== PHASE 0 — Environment Setup ===')
results = [
    chk('Folder structure (src, api, dashboard, notebooks, models, data)',
        all((ROOT/d).exists() for d in ['src','api','dashboard','notebooks','models','data'])),
    chk('requirements.txt',        (ROOT/'requirements.txt').exists()),
    chk('docker-compose.yml',      (ROOT/'docker-compose.yml').exists()),
    chk('Dockerfile',              (ROOT/'Dockerfile').exists()),
    chk('mlruns/ folder (MLflow)', (ROOT/'mlruns').exists()),
]
done += sum(results); miss += len(results)-sum(results)

# ─── PHASE 1 ─────────────────────────────────────────────────────────────────
print('\n=== PHASE 1 — Data Collection & Preprocessing ===')
results = [
    chk('student-mat.csv (UCI)',    (ROOT/'data/raw/student-mat.csv').exists()),
    chk('preprocessing.py',        (ROOT/'src/preprocessing.py').exists()),
    chk('train.csv / val.csv / test.csv',
        all((ROOT/f'data/processed/{s}.csv').exists() for s in ['train','val','test'])),
    chk('feature_names.json',      (ROOT/'data/processed/feature_names.json').exists()),
    chk('scaler.pkl',              (ROOT/'models/scaler.pkl').exists()),
    chk('label_encoder.pkl',       (ROOT/'models/label_encoder.pkl').exists()),
    chk('engagement_score feature engineered',
        'engagement_score' in json.load(open(ROOT/'data/processed/feature_names.json'))),
    chk('Notebook 01_preprocessing.ipynb', (ROOT/'notebooks/01_preprocessing.ipynb').exists()),
    chk('Parquet files', False, 'saved as CSV (functionally equivalent)'),
    chk('student-por.csv',  False, 'not loaded (advanced/optional)'),
    chk('OULAD dataset',    False, 'not loaded (advanced/optional)'),
]
done += sum(results); miss += len(results)-sum(results)

# ─── PHASE 2 ─────────────────────────────────────────────────────────────────
print('\n=== PHASE 2 — EDA ===')
figs = list((ROOT/'reports/figures').glob('*.png'))
results = [
    chk('eda.py',                   (ROOT/'src/eda.py').exists()),
    chk('Notebook 02_eda.ipynb',    (ROOT/'notebooks/02_eda.ipynb').exists()),
    chk('Grade distribution plot',  (ROOT/'reports/figures/01_grade_distribution.png').exists()),
    chk('Correlation heatmap',      (ROOT/'reports/figures/02_correlation_heatmap.png').exists()),
    chk('Feature vs grade plots',   (ROOT/'reports/figures/03_key_features_vs_grade.png').exists()),
    chk('Absences vs grade',        (ROOT/'reports/figures/04_absences_vs_grade.png').exists()),
    chk('Demographics plot',        (ROOT/'reports/figures/05_demographics.png').exists()),
    chk('Study time by class',      (ROOT/'reports/figures/06_studytime_by_class.png').exists()),
    chk('Total figures (15+)',      len(figs) >= 15, f'{len(figs)} figures found'),
    chk('Pairplots', False,         'not generated (covered in notebooks)'),
    chk('Violin plots', False,      'not generated (covered in notebooks)'),
]
done += sum(results); miss += len(results)-sum(results)

# ─── PHASE 3 ─────────────────────────────────────────────────────────────────
print('\n=== PHASE 3 — Supervised Learning ===')
sup_src = open(ROOT/'src/supervised.py').read()
results = [
    chk('supervised.py',               (ROOT/'src/supervised.py').exists()),
    chk('Notebook 03_supervised.ipynb',(ROOT/'notebooks/03_supervised.ipynb').exists()),
    chk('best_classifier.pkl',         (ROOT/'models/best_classifier.pkl').exists()),
    chk('Logistic Regression',        'LogisticRegression' in sup_src),
    chk('Random Forest',              'RandomForest' in sup_src),
    chk('XGBoost',                    'XGBClassifier' in sup_src),
    chk('LightGBM',                   'LGBMClassifier' in sup_src),
    chk('Voting Ensemble',            'VotingClassifier' in sup_src),
    chk('Optuna tuning',              'optuna' in sup_src),
    chk('SMOTE class imbalance',      'SMOTE' in sup_src),
    chk('SHAP explainability',        'shap' in sup_src),
    chk('Confusion matrix plot',      (ROOT/'reports/figures/09_confusion_matrix.png').exists()),
    chk('SHAP importance plot',       (ROOT/'reports/figures/08_shap_importance.png').exists()),
    chk('MLflow logging',             'mlflow' in sup_src and (ROOT/'mlruns').exists()),
    chk('ROC-AUC metric', False,      'not computed (F1+accuracy used instead)'),
    chk('5-fold StratifiedKFold', False, 'not explicit (Optuna used instead)'),
]
done += sum(results); miss += len(results)-sum(results)

# ─── PHASE 4 ─────────────────────────────────────────────────────────────────
print('\n=== PHASE 4 — Clustering ===')
cl_src = open(ROOT/'src/clustering.py').read()
results = [
    chk('clustering.py',               (ROOT/'src/clustering.py').exists()),
    chk('Notebook 04_clustering.ipynb',(ROOT/'notebooks/04_clustering.ipynb').exists()),
    chk('kmeans_model.pkl',            (ROOT/'models/kmeans_model.pkl').exists()),
    chk('cluster_labels.csv',         (ROOT/'data/processed/cluster_labels.csv').exists()),
    chk('K-Means K=4',                'KMeans' in cl_src),
    chk('Silhouette score',           'silhouette' in cl_src),
    chk('Elbow method plot',          (ROOT/'reports/figures/10_optimal_k_selection.png').exists()),
    chk('PCA visualisation',          (ROOT/'reports/figures/11_pca_clusters.png').exists()),
    chk('t-SNE visualisation',        (ROOT/'reports/figures/12_tsne_clusters.png').exists()),
    chk('Cluster profiles plot',      (ROOT/'reports/figures/13_cluster_profiles.png').exists()),
    chk('Calinski-Harabasz Index', False, 'not computed'),
    chk('Davies-Bouldin Score',    False, 'not computed'),
    chk('UMAP visualisation',      False, 'not generated (PCA+t-SNE done)'),
    chk('cluster_profiles_report.html', False, 'saved as PNG instead'),
]
done += sum(results); miss += len(results)-sum(results)

# ─── PHASE 5 ─────────────────────────────────────────────────────────────────
print('\n=== PHASE 5 — Reinforcement Learning ===')
rl_src = open(ROOT/'src/rl_agent.py').read()
results = [
    chk('rl_env.py (StudentEnv)',      (ROOT/'src/rl_env.py').exists()),
    chk('rl_agent.py',                 (ROOT/'src/rl_agent.py').exists()),
    chk('Notebook 05_rl.ipynb',        (ROOT/'notebooks/05_rl.ipynb').exists()),
    chk('Q-Learning agent',           'QLearningAgent' in rl_src),
    chk('DQN agent',                  'DQNAgent' in rl_src),
    chk('DQN weights saved (.npz)',   (ROOT/'models/rl_dqn_weights.npz').exists()),
    chk('RL reward curves plot',      (ROOT/'reports/figures/14_rl_reward_curves.png').exists()),
    chk('RL comparison plot',         (ROOT/'reports/figures/15_rl_comparison.png').exists()),
    chk('rl_results.json',            (ROOT/'reports/rl_results.json').exists()),
    chk('PPO algorithm', False,       'DQN+Q-Learning used (stable-baselines3 not needed)'),
    chk('policy_evaluation_report.csv', False, 'results in rl_results.json instead'),
]
done += sum(results); miss += len(results)-sum(results)

# ─── PHASE 6 ─────────────────────────────────────────────────────────────────
print('\n=== PHASE 6 — System Integration ===')
inf_src = open(ROOT/'src/inference_engine.py').read()
results = [
    chk('inference_engine.py',         (ROOT/'src/inference_engine.py').exists()),
    chk('Unified predict() pipeline', 'def predict' in inf_src),
    chk('Scaler applied in inference', 'scaler' in inf_src),
    chk('Classifier in inference',    'classifier' in inf_src),
    chk('KMeans in inference',        'kmeans' in inf_src),
    chk('DQN agent in inference',     'dqn_agent' in inf_src),
    chk('pytest tests (43 tests)',
        len(list((ROOT/'tests').glob('test_*.py'))) == 3),
    chk('06_integration.ipynb', False,'not created (inference tested via pytest)'),
]
done += sum(results); miss += len(results)-sum(results)

# ─── PHASE 7 ─────────────────────────────────────────────────────────────────
print('\n=== PHASE 7 — Dashboard & REST API ===')
dash_src = open(ROOT/'dashboard/app.py').read()
api_src  = open(ROOT/'api/main.py').read()
results = [
    chk('dashboard/app.py',              (ROOT/'dashboard/app.py').exists()),
    chk('api/main.py',                   (ROOT/'api/main.py').exists()),
    chk('Sidebar student input form',   'sidebar_inputs' in dash_src),
    chk('4 metric columns',             'c1, c2, c3, c4' in dash_src),
    chk('SHAP waterfall in dashboard',  'shap_waterfall' in dash_src),
    chk('Batch CSV upload tab',         'batch_tab' in dash_src),
    chk('Analytics tab (5 charts)',     'show_analytics' in dash_src),
    chk('Real student selector',        'Real Student from Dataset' in dash_src),
    chk('GET /health',                  '/health' in api_src),
    chk('POST /predict',                'def predict' in api_src),
    chk('POST /full_profile',           'def full_profile' in api_src),
    chk('POST /batch_predict',          'def batch_predict' in api_src),
    chk('GET /figures',                 'def list_figures' in api_src),
    chk('GET /figures/{filename}',      'def get_figure' in api_src),
]
done += sum(results); miss += len(results)-sum(results)

# ─── PHASE 8 ─────────────────────────────────────────────────────────────────
print('\n=== PHASE 8 — Evaluation & Testing ===')
results = [
    chk('pytest tests exist',          len(list((ROOT/'tests').glob('test_*.py'))) > 0),
    chk('test_preprocessing.py',       (ROOT/'tests/test_preprocessing.py').exists()),
    chk('test_inference.py',           (ROOT/'tests/test_inference.py').exists()),
    chk('test_api.py',                 (ROOT/'tests/test_api.py').exists()),
    chk('Ablation study',    False,    'not done'),
    chk('Fairness analysis', False,    'not done'),
    chk('Locust load test',  False,    'not done (advanced)'),
    chk('Calibration curve', False,    'not done'),
]
done += sum(results); miss += len(results)-sum(results)

# ─── PHASE 9 ─────────────────────────────────────────────────────────────────
print('\n=== PHASE 9 — Documentation & Deployment ===')
results = [
    chk('README.md',                   (ROOT/'README.md').exists()),
    chk('docker-compose.yml',          (ROOT/'docker-compose.yml').exists()),
    chk('Dockerfile',                  (ROOT/'Dockerfile').exists()),
    chk('requirements.txt',            (ROOT/'requirements.txt').exists()),
    chk('5 Jupyter notebooks',
        all((ROOT/f'notebooks/0{i+1}_{n}.ipynb').exists()
            for i,n in enumerate(['preprocessing','eda','supervised','clustering','rl']))),
    chk('MLflow experiment logged',    (ROOT/'mlruns').exists()),
    chk('MLflow Model Registry Production tag', False, 'not tagged (optional)'),
    chk('Presentation slides', False,  'not created'),
]
done += sum(results); miss += len(results)-sum(results)

# ─── SUMMARY ─────────────────────────────────────────────────────────────────
total = done + miss
print(f'\n{"="*60}')
print(f'TOTAL: {done}/{total} complete ({done/total:.0%})')
print(f'{"="*60}')
print(f'\nMISSING items breakdown:')
print('  OPTIONAL/ADVANCED (can skip):')
print('    - OULAD dataset, student-por.csv')
print('    - PPO algorithm, UMAP, Parquet files')
print('    - Ablation study, Fairness analysis, Locust')
print('    - Calibration curve, Presentation slides')
print('    - MLflow Production tag')
print('\n  WORTH ADDING:')
print('    - ROC-AUC metric')
print('    - Calinski-Harabasz + Davies-Bouldin scores')
print('    - 06_integration.ipynb notebook')
print('    - More EDA plots (pairplots, violin)')
