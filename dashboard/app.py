"""
Phase 7 (Universal Master Suite) — LuminaLearn AI
The Complete Definitive Version: Theme-Adaptive UI (Dark/Light) + All Analytics.
Run: streamlit run dashboard/app.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import streamlit as st
import pandas as pd
import numpy as np
import json
import joblib
import plotly.express as px
import plotly.graph_objects as go
from dataclasses import asdict
from io import StringIO
from sklearn.decomposition import PCA

from inference_engine import get_engine
from config import FIGURES, DATA_PROC

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="LuminaLearn Universal | AI Suite",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Universal Adaptive Styling (Glassmorphism) ──────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }

    .main-header {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #1A73E8 0%, #34A853 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }

    /* Universal Glass Card (Adapts to Light/Dark) */
    .metric-card {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(15px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 20px;
        padding: 1.5rem;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.1);
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        height: 100%;
        border-bottom: 4px solid #1A73E8;
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 15px 45px rgba(0, 0, 0, 0.15);
        border-color: #34A853;
    }

    .metric-label { font-size: 0.8rem; font-weight: 600; opacity: 0.7; text-transform: uppercase; letter-spacing: 0.5px; }
    .metric-value { font-size: 1.6rem; font-weight: 800; margin: 0.4rem 0; }
    .metric-badge { 
        display: inline-block; padding: 2px 10px; border-radius: 12px; font-size: 0.7rem; font-weight: 700;
        background: rgba(26, 115, 232, 0.1);
    }
</style>
""", unsafe_allow_html=True)

GRADE_COLORS = {"Distinction": "#027a48", "Merit": "#175cd3", "Pass": "#b54708", "Fail": "#b42318"}

BEAUTIFY_MAP = {
    "G1": "Term 1 Grade", "G2": "Term 2 Grade", "studytime": "Weekly Study Time", 
    "absences": "Total Absences", "failures": "Past Failures", "engagement_score": "Engagement",
    "famrel": "Family Relations", "freetime": "Free Time", "goout": "Socializing",
    "health": "Health Status", "support_index": "Support Level", "age": "Age",
    "Medu": "Mother's Education", "Fedu": "Father's Education", "traveltime": "Travel Time",
    "higher": "Higher Ed", "internet": "Internet"
}

# ── Helpers ──────────────────────────────────────────────────────────────────
@st.cache_data
def load_all_data():
    return pd.concat([pd.read_csv(DATA_PROC / "train.csv"), pd.read_csv(DATA_PROC / "test.csv")], ignore_index=True)

@st.cache_resource
def load_rf():
    return joblib.load(Path(__file__).parent.parent / "models" / "best_classifier.pkl")

# ── Dynamic Charts ───────────────────────────────────────────────────────────
def draw_radar(student_data, df_full):
    categories = ['Study', 'Social', 'Health', 'Engagement', 'Attendance']
    s_vals = [student_data.get('studytime',2)/4, (5-student_data.get('goout',3))/5, student_data.get('health',3)/5, 0.7, 1-(student_data.get('absences',4)/50)]
    a_vals = [df_full['studytime'].mean()/4, (5-df_full['goout'].mean())/5, df_full['health'].mean()/5, 0.6, 1-(df_full['absences'].mean()/50)]
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(r=s_vals, theta=categories, fill='toself', name='Student', line_color='#1A73E8'))
    fig.add_trace(go.Scatterpolar(r=a_vals, theta=categories, fill='toself', name='Global Avg', line_color='#98a2b3', opacity=0.4))
    fig.update_layout(polar=dict(radialaxis=dict(visible=False, range=[0, 1])), paper_bgcolor="rgba(0,0,0,0)", height=350, margin=dict(t=30,b=30,l=30,r=30))
    return fig

def draw_progression(g1, g2, pred_grade):
    g_map = {"Fail": 7, "Pass": 11, "Merit": 15, "Distinction": 18}
    fig = px.line(x=['Term 1', 'Term 2', 'AI Prediction'], y=[g1, g2, g_map.get(pred_grade, 12)], markers=True, title="Grade Path")
    fig.update_traces(line_color='#1A73E8', line_width=3, marker_size=10)
    fig.update_layout(yaxis_range=[0, 20], plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", height=300)
    return fig

def draw_gauge(score):
    fig = go.Figure(go.Indicator(mode="gauge+number", value=score, title={'text': "Engagement"}, gauge={'axis': {'range': [None, 15]}, 'bar': {'color': "#1A73E8"}}))
    fig.update_layout(height=220, paper_bgcolor="rgba(0,0,0,0)", margin=dict(t=0,b=0,l=20,r=20))
    return fig

def draw_3d_galaxy(df_full):
    cl_labels = pd.read_csv(DATA_PROC / "cluster_labels.csv")
    df = df_full.iloc[:len(cl_labels)].copy(); df["cluster"] = cl_labels["cluster"].values
    pca = PCA(n_components=3); X = df.select_dtypes(include=[np.number]).drop(columns=["cluster"], errors='ignore').fillna(0)
    coords = pca.fit_transform(X)
    fig = px.scatter_3d(x=coords[:,0], y=coords[:,1], z=coords[:,2], color=df["cluster"], title="3D Behavioral Galaxy", color_discrete_sequence=px.colors.qualitative.Safe)
    fig.update_layout(height=500, paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=0,r=0,b=0,t=0))
    st.plotly_chart(fig, width="stretch")

# ── TAB 1: STUDENT INTELLIGENCE ──────────────────────────────────────────────
def render_tab_student():
    st.sidebar.markdown("### ⚙️ Engine Control")
    mode = st.sidebar.radio("Input Mode", ["Dataset Search", "Manual Simulation"])
    
    student_data = {}
    if mode == "Dataset Search":
        from config import DATA_RAW
        raw_df = pd.read_csv(DATA_RAW / "student-mat.csv", sep=None, engine="python")
        s_id = st.sidebar.number_input("Enter Student ID", 1, len(raw_df), 1)
        row = raw_df.iloc[s_id - 1]
        st.sidebar.image(f"https://api.dicebear.com/7.x/lorelei/svg?seed={s_id}", width=120)
        student_data = {c: int(row[c]) if isinstance(row[c], (int, np.integer)) else str(row[c]) for c in raw_df.columns}
    else:
        st.sidebar.image(f"https://api.dicebear.com/7.x/lorelei/svg?seed=new-ai", width=120)
        with st.sidebar.expander("🎓 Academic Stats", expanded=True):
            student_data["G1"] = st.slider("Term 1", 0, 20, 12)
            student_data["G2"] = st.slider("Term 2", 0, 20, 13)
            student_data["studytime"] = st.slider("Study Intensity", 1, 4, 2)
            student_data["absences"] = st.slider("Total Absences", 0, 50, 4)
            student_data["failures"] = st.slider("Past Failures", 0, 4, 0)
        with st.sidebar.expander("👤 Personal Context", expanded=True):
            student_data["higher"] = st.selectbox("Wants Higher Ed?", ["yes", "no"])
            student_data["internet"] = st.selectbox("Has Internet?", ["yes", "no"])
            student_data["Medu"] = st.slider("Mother Ed", 0, 4, 2)
            student_data["Fedu"] = st.slider("Father Ed", 0, 4, 2)
            student_data["health"] = st.slider("Health", 1, 5, 3)
            student_data["goout"] = st.slider("Socializing", 1, 5, 3)
        student_data.update({"school":"GP","sex":"F","address":"U","famsize":"GT3","Pstatus":"T","Mjob":"other","Fjob":"other","reason":"course","guardian":"mother","traveltime":1,"activities":"yes","nursery":"yes","romantic":"no","schoolsup":"no","famsup":"yes","paid":"no","famrel":4,"freetime":3,"Dalc":1,"Walc":1,"age":17})

    student_data.update({"current_difficulty": 2, "quiz_avg": 0.6})
    st.sidebar.markdown("---")
    btn = st.sidebar.button("🚀 EXECUTE AI ENGINE", type="primary", use_container_width=True)

    if btn:
        engine = get_engine(); profile = engine.predict(student_data); p = asdict(profile)
        accent = GRADE_COLORS.get(p["predicted_grade"], "#1A73E8")

        # Top Metrics
        c1, c2, c3, c4 = st.columns(4)
        with c1: st.markdown(f'<div class="metric-card"><div class="metric-label">Prediction</div><div class="metric-value" style="color:{accent}">{p["predicted_grade"]}</div><div class="metric-badge">{p["top_confidence"]:.0%} Certainty</div></div>', unsafe_allow_html=True)
        with c2: st.markdown(f'<div class="metric-card"><div class="metric-label">Learning Style</div><div class="metric-value">{p["cluster_label"]}</div><div class="metric-badge">Group {p["cluster_id"]}</div></div>', unsafe_allow_html=True)
        with c3:
            ac_c = {"Increase":"#027a48","Maintain":"#175cd3","Decrease":"#b42318"}.get(p["recommended_action"], "#175cd3")
            st.markdown(f'<div class="metric-card"><div class="metric-label">RL Recommendation</div><div class="metric-value" style="color:{ac_c}">{p["recommended_action"]}</div><div class="metric-badge">Target: {p["difficulty_label"]}</div></div>', unsafe_allow_html=True)
        with c4:
            rk_c = "#b42318" if p["risk_flag"] else "#027a48"
            st.markdown(f'<div class="metric-card"><div class="metric-label">Academic Risk</div><div class="metric-value" style="color:{rk_c}">{"AT RISK" if p["risk_flag"] else "STABLE"}</div><div class="metric-badge">Index: {p["engagement_score"]}</div></div>', unsafe_allow_html=True)

        st.markdown("---")
        # Row 1: Triple Analytics
        col1, col2, col3 = st.columns([1, 1, 1])
        with col1:
            st.subheader("🎯 Probability Spectrum")
            prob_df = pd.DataFrame(p["grade_probabilities"].items(), columns=["Grade", "Probability"])
            fig_p = px.bar(prob_df, x="Grade", y="Probability", color="Grade", color_discrete_map=GRADE_COLORS, text_auto=".1%")
            fig_p.update_layout(showlegend=False, plot_bgcolor="rgba(0,0,0,0)", height=350, margin=dict(t=30,b=30,l=0,r=0))
            st.plotly_chart(fig_p, width="stretch")
        with col2:
            st.subheader("🕸️ Benchmarking Radar")
            st.plotly_chart(draw_radar(student_data, load_all_data()), width="stretch")
        with col3:
            st.subheader("📈 Grade Progression")
            st.plotly_chart(draw_progression(student_data["G1"], student_data["G2"], p["predicted_grade"]), width="stretch")

        st.markdown("---")
        # Row 2: Deep Logic
        col_l, col_r = st.columns([1.5, 1])
        with col_l:
            st.subheader("🧬 Neural Attribution (SHAP)")
            try:
                import shap
                model = load_rf(); feat_names = json.load(open(DATA_PROC / "feature_names.json"))
                X_in = engine._build_feature_vector(student_data); exp = shap.TreeExplainer(model); sv = exp.shap_values(X_in[feat_names].values)
                idx = int(np.argmax(model.predict_proba(X_in[feat_names].values)[0])); vals = sv[idx][0] if isinstance(sv, list) else sv[0, :, idx]
                shap_df = pd.DataFrame({"Feature": [BEAUTIFY_MAP.get(n, n) for n in feat_names], "Impact": vals}).sort_values(by="Impact")
                fig_s = px.bar(shap_df.tail(10), x="Impact", y="Feature", orientation='h', color="Impact", color_continuous_scale='RdYlGn')
                fig_s.update_layout(height=450, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=150)); st.plotly_chart(fig_s, width="stretch")
            except: st.info("Loading Decision Nodes...")
        with col_r:
            st.subheader("💡 AI Strategy")
            st.plotly_chart(draw_gauge(p["engagement_score"]), width="stretch")
            st.info(f"**Persona Logic:** {p['cluster_description']}")
            advice_map = {
                "Fast Achiever": "Top performer. Introduce specialized leadership or advanced algorithmic tasks to maintain peak engagement.",
                "Steady Learner": "Maintaining stability. Focus on Term 3 consistency and active revision to hit the Distinction bracket.",
                "Struggling": "URGENT: High academic pressure detected. Recommend immediate 1-on-1 tutoring and bite-sized learning modules.",
                "Disengaged": "CRITICAL ALERT: Low motivation index. Recommend gamified learning path and immediate parental consultation."
            }
            st.warning(f"**Strategic Advice:** {advice_map.get(p['cluster_label'], 'Standard Monitoring.')}")
            st.download_button("📥 DOWNLOAD FULL DOSSIER", f"REPORT: {p['predicted_grade']}\nStrategy: {advice_map.get(p['cluster_label'], '')}", "AI_Report.txt", use_container_width=True)

        st.markdown("---")
        st.subheader("🌌 Multidimensional Behavioral Map")
        draw_3d_galaxy(load_all_data())
        
    else:
        st.markdown("<div style='text-align:center; padding:150px; opacity:0.3;'><img src='https://cdn-icons-png.flaticon.com/512/2103/2103633.png' width='100'><br><h3>Engine Ready</h3><p>Configure student parameters and click Execute to start AI Analysis.</p></div>", unsafe_allow_html=True)

# ── TAB 2: GLOBAL ANALYTICS ───────────────────────────────────────────────────
def render_tab_global():
    df = load_all_data()
    st.subheader("📊 Global Student Body Insights")
    c1, c2 = st.columns(2)
    with c1: st.plotly_chart(px.pie(df["performance"].value_counts().reset_index(), values='count', names='performance', hole=0.5, color_discrete_map=GRADE_COLORS, title="Class Grades Distribution"), width="stretch")
    with c2: st.plotly_chart(px.imshow(df[["age","studytime","failures","absences","G1","G2"]].corr(), text_auto=".2f", color_continuous_scale='RdBu_r', title="Factor Correlations"), width="stretch")
    st.subheader("🧩 Population Segmentation")
    st.plotly_chart(px.bar(pd.read_csv(DATA_PROC / "cluster_labels.csv")["cluster"].value_counts().reset_index(), x='cluster', y='count', color='cluster', title="Students per Cluster", text_auto=True), width="stretch")

# ── TAB 3: BATCH ENGINE ───────────────────────────────────────────────────────
def render_tab_batch():
    st.subheader("🚀 Bulk Prediction Engine")
    up = st.file_uploader("Upload CSV Profile Data", type="csv")
    if up and st.button("RUN BULK PROTOCOL"):
        engine = get_engine(); res = []; bar = st.progress(0)
        for i, row in pd.read_csv(up).iterrows():
            try: p = engine.predict(row.to_dict()); res.append({"ID": i+1, "Grade": p.predicted_grade, "Persona": p.cluster_label, "Action": p.recommended_action})
            except: pass
            bar.progress((i+1)/len(pd.read_csv(up)))
        st.dataframe(pd.DataFrame(res), use_container_width=True)
        st.download_button("📥 Export Results", pd.DataFrame(res).to_csv(index=False), "batch_results.csv")

# ── MAIN ─────────────────────────────────────────────────────────────────────
def main():
    st.markdown('<h1 class="main-header">LuminaLearn Pro Suite</h1>', unsafe_allow_html=True)
    t1, t2, t3 = st.tabs(["👤 Student Intelligence", "📊 Class Analytics", "⚙️ Batch Engine"])
    with t1: render_tab_student()
    with t2: render_tab_global()
    with t3: render_tab_batch()

if __name__ == "__main__":
    main()
