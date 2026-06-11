# 🎓 LuminaLearn AI Pro Suite 
### *The Future of Adaptive & Personalized Education Intelligence*

![Python](https://img.shields.io/badge/Python-3.14+-blue?style=for-the-badge&logo=python)
![ML](https://img.shields.io/badge/Machine_Learning-Ensemble-orange?style=for-the-badge)
![RL](https://img.shields.io/badge/RL-DQN_NumPy-red?style=for-the-badge)
![UI](https://img.shields.io/badge/UI-Streamlit_3D-green?style=for-the-badge)

LuminaLearn AI is an advanced, end-to-end educational ecosystem that leverages three major Machine Learning paradigms to create a truly personalized learning experience. It predicts student outcomes, classifies learning behaviors, and adaptively recommends content difficulty in real-time.

---

## 🌟 Project Highlights

- **Hybrid AI Architecture:** Combines Supervised, Unsupervised, and Reinforcement Learning.
- **Pure NumPy RL:** Deep Q-Network (DQN) built from scratch without external deep learning libraries.
- **Explainable AI (XAI):** Integrated SHAP for transparent decision-making.
- **Universal Dashboard:** A high-end, theme-adaptive interface for educators and students.

---

## 🧠 Core AI Modules

### 1. Performance Predictor (Supervised)
Uses a **Voting Ensemble** of Random Forest, XGBoost, and LightGBM to predict final grades into four categories: Fail, Pass, Merit, and Distinction.
- **Optimization:** Hyperparameters tuned via **Optuna** (40 trials).
- **Metric:** Achieved **86.7% accuracy** on the UCI Student Performance dataset.
- **Features:** Custom engineered metrics like *Engagement Score* and *Support Index*.

### 2. Behavioral Classifier (Unsupervised)
Segments students into four distinct learning personas using **K-Means Clustering**.
- **Personas:** Fast Achiever, Steady Learner, Struggling, and Disengaged.
- **Visualization:** Interactive **3D Behavioral Galaxy** powered by PCA for multidimensional insight.

### 3. Adaptive Engine (Reinforcement Learning)
A custom-built RL environment where an agent learns the optimal curriculum path.
- **Agent:** Deep Q-Network (DQN).
- **Reward Logic:** Based on quiz score improvement and student engagement stability.
- **Action:** Dynamically increases or decreases content difficulty.

---

## 💻 Technical Stack

| Component | Technologies |
| :--- | :--- |
| **Language** | Python 3.14+ |
| **Processing** | Pandas, NumPy, Scikit-Learn |
| **Boosting** | XGBoost, LightGBM |
| **Explanation** | SHAP (Shapley Additive Explanations) |
| **Backend** | FastAPI, Uvicorn |
| **Frontend** | Streamlit, Plotly (Interactive 3D) |
| **Deployment** | Docker, Docker-Compose |

---

## 📊 Dashboard Capabilities

The **Universal Master Suite** (Streamlit) provides:
- **Individual Intelligence:** Deep dive into a student's trait radar, grade path, and neural attribution.
- **Manual Simulation:** "What-if" analysis by manually adjusting student parameters.
- **Global Insights:** Class-wide correlation heatmaps and grade distribution analytics.
- **Batch Processing:** Upload a CSV and get bulk predictions instantly.

---

## 📂 Directory Structure

```text
personalized_learning_system/
├── api/                # FastAPI REST Endpoints
├── dashboard/          # Streamlit UI (Master Suite)
├── data/               # Raw & Processed Datasets
│   ├── raw/            # Original UCI student data
│   └── processed/      # Scaled and engineered features
├── models/             # Serialized PKL models & RL weights
├── notebooks/          # Research & EDA Notebooks (Phase 1-6)
├── reports/            # Performance metrics and static figures
├── src/                # Core Python source code
│   ├── preprocessing.py# Data cleaning & SMOTE logic
│   ├── supervised.py   # Ensemble training & Optuna tuning
│   ├── clustering.py   # K-Means & PCA logic
│   ├── rl_agent.py     # Pure NumPy DQN Implementation
│   └── inference_engine.py # Unified prediction pipeline
└── README.md           # Master Documentation
```

---

## ⚡ Setup & Installation

### 1. Clone the Repo
```bash
git clone https://github.com/BhattiBrothers/LuminaLearn-AI-Pro-Suite.git
cd LuminaLearn-AI-Pro-Suite
```

### 2. Environment Setup
```bash
pip install -r requirements.txt
```

### 3. Run the Analytics Suite
```bash
python -m streamlit run dashboard/app.py
```

### 4. Access the API
```bash
python -m uvicorn api.main:app --reload
```

---

## 🛡️ Methodology & Reliability
- **Imbalance Handling:** Utilized **SMOTE** to ensure the model remains robust across rare grade classes (e.g., Distinction).
- **Scale:** All numeric data is normalized using **StandardScaler** to ensure model convergence.
- **Validation:** Cross-validated results across multiple folds to prevent overfitting.

---
**Developed with ❤️ for educational innovation.**
