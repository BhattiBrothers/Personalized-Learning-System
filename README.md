# LuminaLearn AI: Personalized Learning System 🎓

An advanced, end-to-end Machine Learning ecosystem designed to predict student performance, identify learning personas, and recommend adaptive content difficulty using three distinct AI paradigms.

---

## 🚀 Key Features

### 1. **Grade Prediction (Supervised Learning)**
* **Model:** Voting Ensemble (Random Forest + XGBoost + LightGBM).
* **Accuracy:** 86.7% on test data.
* **Explainability:** Integrated **SHAP (SHapley Additive exPlanations)** to provide neural attribution for every prediction.

### 2. **Learning Personas (Unsupervised Learning)**
* **Algorithm:** K-Means Clustering optimized with the Elbow Method.
* **Segments:** Categorizes students into four styles: *Fast Achiever, Steady Learner, Struggling,* and *Disengaged*.
* **Visualization:** Interactive **3D Behavioral Galaxy** using PCA for dimensionality reduction.

### 3. **Adaptive Difficulty (Reinforcement Learning)**
* **Agent:** Deep Q-Network (DQN) implemented from scratch in **Pure NumPy**.
* **Function:** Real-time recommendation of content difficulty based on student state and engagement.

### 4. **Intelligence Hub (Streamlit Dashboard)**
* **Universal UI:** Theme-adaptive (Dark/Light) glassmorphism interface.
* **Live Simulation:** Manual entry mode to simulate "What-if" scenarios for new students.
* **Batch Engine:** Process multiple students simultaneously via CSV upload.
* **Analytics:** Radar benchmarking, Grade progression tracking, and Engagement gauges.

---

## 🛠️ Tech Stack
* **Core:** Python 3.14+, NumPy, Pandas.
* **ML:** Scikit-Learn, XGBoost, LightGBM, Imbalanced-Learn (SMOTE), Optuna.
* **Explainability:** SHAP.
* **Backend:** FastAPI, Uvicorn.
* **Frontend:** Streamlit, Plotly.
* **Deployment:** Docker, Docker-Compose.

---

## 📂 Project Structure
```text
personalized_learning_system/
├── api/                # FastAPI REST Endpoints
├── dashboard/          # Streamlit UI (Universal Master Suite)
├── data/               # Raw & Processed UCI Datasets
├── models/             # Saved PKL & Weights
├── notebooks/          # Exploratory Data Analysis & Research
├── src/                # Core Logic (Preprocessing, RL, Inference)
└── README.md           # Project Documentation
```

---

## ⚡ Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Launch the Intelligence Hub (Dashboard)
```bash
python -m streamlit run dashboard/app.py
```

### 3. Run the REST API
```bash
python -m uvicorn api.main:app --reload
```

---

## 📊 Methodology Highlights
* **Feature Engineering:** Created custom indices like *Engagement Score* and *Consistency Index*.
* **Imbalance Handling:** Used **SMOTE** to ensure the model performs well on rare "Fail" and "Distinction" cases.
* **RL Environment:** A custom-built simulation environment where the agent learns to maximize student potential through rewards.

---
**Developed with ❤️ for the Future of Education.**
