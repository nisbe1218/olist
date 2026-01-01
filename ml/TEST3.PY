from pathlib import Path
import numpy as np

try:
    import streamlit as st
except ImportError:
    print("Module 'streamlit' non installé. Installez-le avec :\n  pip install streamlit\nou\n  pip install -r requirements.txt\n\nPuis lancez l'application avec :\n  streamlit run ml/strem.py")
    import sys
    sys.exit(1)

import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go

# Configuration de la page
st.set_page_config(
    page_title="Olist RFM Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS personnalisé dark mode ultra-moderne
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    
    * {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        letter-spacing: -0.01em;
    }
    
    /* Dark Background */
    .stApp {
        background: linear-gradient(135deg, #1e1f2b 0%, #2d2f3a 100%);
    }
    
    /* Header dark mode */
    .main-header {
        font-size: 2.75rem;
        font-weight: 800;
        color: #ffffff;
        text-align: center;
        padding: 2rem 0 0.5rem 0;
        margin: 0;
        line-height: 1.2;
    }
    
    .sub-header {
        font-size: 1rem;
        font-weight: 400;
        color: #9ca3af;
        text-align: center;
        margin-top: 0;
        margin-bottom: 2rem;
    }
    
    /* Dark KPI Cards */
    .stMetric {
        background: rgba(45, 47, 58, 0.6);
        border: 1px solid rgba(124, 58, 237, 0.2);
        border-radius: 14px;
        padding: 1.5rem 1.25rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
        transition: all 0.3s ease;
    }
    
    .stMetric:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 16px rgba(124, 58, 237, 0.3);
        border-color: rgba(124, 58, 237, 0.5);
        background: rgba(45, 47, 58, 0.8);
    }
    
    .stMetric label {
        color: #9ca3af !important;
        font-weight: 500 !important;
        font-size: 0.8rem !important;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    .stMetric [data-testid="stMetricValue"] {
        color: #ffffff !important;
        font-size: 2rem !important;
        font-weight: 700 !important;
    }
    
    .stMetric [data-testid="stMetricDelta"] {
        font-size: 0.85rem !important;
        font-weight: 500 !important;
    }
    
    /* Dark Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        background: rgba(45, 47, 58, 0.5);
        padding: 6px;
        border-radius: 12px;
        border: 1px solid rgba(124, 58, 237, 0.2);
    }
    
    .stTabs [data-baseweb="tab"] {
        height: 45px;
        padding: 0 24px;
        background: transparent;
        border-radius: 8px;
        color: #9ca3af;
        font-weight: 600;
        font-size: 0.9rem;
        transition: all 0.2s ease;
        border: none;
    }
    
    .stTabs [data-baseweb="tab"]:hover {
        background: rgba(124, 58, 237, 0.15);
        color: #c4b5fd;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #7c3aed 0%, #6d28d9 100%) !important;
        color: white !important;
        box-shadow: 0 4px 12px rgba(124, 58, 237, 0.4);
    }
    
    /* Dark DataFrames */
    .stDataFrame {
        border: 1px solid rgba(124, 58, 237, 0.2) !important;
        border-radius: 12px !important;
        overflow: hidden;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
        background: rgba(45, 47, 58, 0.5);
    }
    
    /* Titres dark */
    h1, h2, h3 {
        color: #ffffff !important;
        font-weight: 700 !important;
    }
    
    h2 {
        font-size: 1.4rem !important;
        margin-top: 1.5rem !important;
        margin-bottom: 1rem !important;
    }
    
    h3 {
        font-size: 1.15rem !important;
        margin-top: 1.25rem !important;
    }
    
    .stMarkdown {
        color: #d1d5db !important;
    }
    
    /* Dark Sidebar - Modern avec icônes */
    div[data-testid="stSidebar"] {
        background: #2d2f3a;
        border-right: none;
        box-shadow: 4px 0 20px rgba(0, 0, 0, 0.3);
        width: 80px;
    }
    
    div[data-testid="stSidebar"] > div:first-child {
        padding: 1rem 0.5rem;
    }
    
    div[data-testid="stSidebar"] h1,
    div[data-testid="stSidebar"] h2,
    div[data-testid="stSidebar"] h3 {
        color: #ffffff !important;
        font-size: 0.7rem !important;
        text-align: center;
        margin: 0.3rem 0 !important;
    }
    
    div[data-testid="stSidebar"] label {
        color: #d1d5db !important;
        font-weight: 500 !important;
        font-size: 0.7rem !important;
        text-align: center;
    }
    
    div[data-testid="stSidebar"] .stSubheader {
        color: #ffffff !important;
        font-weight: 600 !important;
        font-size: 0.75rem !important;
        margin-top: 1rem !important;
        text-align: center;
    }
    
    /* Sidebar navigation items */
    .sidebar-nav-item {
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        padding: 1rem 0.5rem;
        margin: 0.5rem 0;
        border-radius: 12px;
        cursor: pointer;
        transition: all 0.2s ease;
        background: rgba(124, 58, 237, 0.05);
    }
    
    .sidebar-nav-item:hover {
        background: rgba(124, 58, 237, 0.2);
        transform: translateX(5px);
    }
    
    .sidebar-nav-item.active {
        background: linear-gradient(135deg, #7c3aed 0%, #6d28d9 100%);
        box-shadow: 0 4px 12px rgba(124, 58, 237, 0.4);
    }
    
    /* Purple Buttons */
    .stButton button {
        background: linear-gradient(135deg, #7c3aed 0%, #6d28d9 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.65rem 1.8rem;
        font-weight: 600;
        font-size: 0.95rem;
        transition: all 0.2s ease;
        box-shadow: 0 4px 12px rgba(124, 58, 237, 0.3);
    }
    
    .stButton button:hover {
        background: linear-gradient(135deg, #8b5cf6 0%, #7c3aed 100%);
        transform: translateY(-2px);
        box-shadow: 0 6px 16px rgba(124, 58, 237, 0.5);
    }
    
    /* Download buttons dark */
    .stDownloadButton button {
        background: rgba(124, 58, 237, 0.15);
        color: #a78bfa;
        border: 2px solid rgba(124, 58, 237, 0.4);
        border-radius: 10px;
        padding: 0.65rem 1.8rem;
        font-weight: 600;
        transition: all 0.2s ease;
    }
    
    .stDownloadButton button:hover {
        background: linear-gradient(135deg, #7c3aed 0%, #6d28d9 100%);
        color: white;
        border-color: #7c3aed;
        transform: translateY(-2px);
    }
    
    /* Purple Sliders */
    .stSlider > div > div > div > div {
        background: linear-gradient(90deg, #7c3aed 0%, #a78bfa 100%) !important;
    }
    
    .stSlider > div > div > div > div > div {
        background-color: white !important;
        border: 3px solid #7c3aed !important;
        box-shadow: 0 2px 8px rgba(124, 58, 237, 0.4);
    }
    
    /* Purple Multiselect */
    .stMultiSelect div[data-baseweb="tag"] {
        background: linear-gradient(135deg, #7c3aed 0%, #6d28d9 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 6px !important;
        padding: 5px 11px !important;
        font-weight: 500 !important;
    }
    
    .stMultiSelect div[data-baseweb="tag"] button {
        color: white !important;
        opacity: 0.9;
    }
    
    .stMultiSelect div[data-baseweb="tag"] button:hover {
        opacity: 1;
    }
    
    /* Dark Checkboxes */
    .stCheckbox > label > div[data-testid="stMarkdownContainer"] > p {
        color: #d1d5db !important;
        font-weight: 500 !important;
    }
    
    input[type="checkbox"]:checked {
        background-color: #7c3aed !important;
        border-color: #7c3aed !important;
    }
    
    /* Dark Inputs */
    .stTextInput > div > div > input,
    .stSelectbox > div > div > div,
    .stMultiSelect > div > div > div {
        background-color: rgba(45, 47, 58, 0.5) !important;
        border: 1px solid rgba(124, 58, 237, 0.3) !important;
        border-radius: 8px !important;
        color: #ffffff !important;
        font-weight: 500;
        transition: all 0.2s ease;
    }
    
    .stTextInput > div > div > input:focus,
    .stSelectbox > div > div > div:focus,
    .stMultiSelect > div > div > div:focus {
        border-color: #7c3aed !important;
        box-shadow: 0 0 0 3px rgba(124, 58, 237, 0.2) !important;
    }
    
    /* Dark Info boxes */
    .stInfo {
        background: rgba(124, 58, 237, 0.15) !important;
        border-left: 4px solid #7c3aed !important;
        border-radius: 8px !important;
        color: #c4b5fd !important;
    }
    
    /* Dark Dividers */
    hr {
        margin: 2rem 0 !important;
        border: none !important;
        height: 1px !important;
        background: rgba(124, 58, 237, 0.2) !important;
    }
    
    /* Dark Scrollbar */
    ::-webkit-scrollbar {
        width: 10px;
        height: 10px;
    }
    
    ::-webkit-scrollbar-track {
        background: #1a1b26;
    }
    
    ::-webkit-scrollbar-thumb {
        background: rgba(124, 58, 237, 0.4);
        border-radius: 5px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: rgba(124, 58, 237, 0.6);
    }
    
    /* Optimisation performance */
    * {
        -webkit-font-smoothing: antialiased;
        -moz-osx-font-smoothing: grayscale;
    }
    
    /* Dark Footer */
    .footer-card {
        background: rgba(45, 47, 58, 0.5);
        border: 1px solid rgba(124, 58, 237, 0.2);
        border-radius: 12px;
        padding: 2rem;
        margin-top: 3rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
    }
    
    .badge-pro {
        display: inline-block;
        background: linear-gradient(135deg, #7c3aed 0%, #6d28d9 100%);
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 8px;
        font-weight: 600;
        font-size: 0.85rem;
        box-shadow: 0 2px 8px rgba(124, 58, 237, 0.3);
    }
</style>
""", unsafe_allow_html=True)

# Déterminer dossier du script et charger pkl depuis ce dossier
HERE = Path(__file__).resolve().parent
model_path = HERE / "rfm_rf_model.pkl"
scaler_path = HERE / "rfm_scaler.pkl"

if not model_path.exists() or not scaler_path.exists():
    st.error(f"⚠️ Fichiers modèles introuvables: {model_path} ou {scaler_path}")
    st.stop()

# Cache pour optimiser les performances
@st.cache_resource
def load_models():
    rf_model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    return rf_model, scaler

@st.cache_data
def load_data():
    rfm_csv = Path("data/processed/rfm_scores.csv")
    if not rfm_csv.exists():
        st.error(f"⚠️ Fichier RFM introuvable: {rfm_csv}")
        st.stop()
    return pd.read_csv(rfm_csv)

rf_model, scaler = load_models()
rfm_df = load_data()

# Préparer les données pour la prédiction de cluster
features = rfm_df[["R_score", "F_score", "M_score"]]
features_scaled = scaler.transform(features)
rfm_df["Segment"] = rf_model.predict(features_scaled)

# Mapping des segments avec palette dark purple
segment_names = {
    0: "Clients VIP",
    1: "Clients à risque",
    2: "Clients fidèles",
    3: "Nouveaux clients"
}
segment_colors = {
    0: "#8b5cf6",  # Violet clair (VIP)
    1: "#ef4444",  # Rouge vif (à risque)
    2: "#10b981",  # Vert émeraude (fidèles)
    3: "#6366f1"   # Indigo (nouveaux)
}

rfm_df["Segment_Label"] = rfm_df["Segment"].map(segment_names)

# Header dark mode
st.markdown('<h1 class="main-header">Olist RFM Analytics</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Plateforme d\'analyse intelligente • Segmentation ML • Dashboard Analytics</p>', unsafe_allow_html=True)

# Sidebar moderne avec navigation iconique
with st.sidebar:
    # Logo/Header centré
    st.markdown("""
    <div style="text-align: center; padding: 1rem 0; margin-bottom: 1.5rem;">
        <div style="width: 50px; height: 50px; margin: 0 auto; background: linear-gradient(135deg, #7c3aed 0%, #6d28d9 100%); border-radius: 12px; display: flex; align-items: center; justify-content: center; box-shadow: 0 4px 12px rgba(124, 58, 237, 0.4);">
            <span style="font-size: 1.5rem;">📊</span>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Navigation avec icônes
    st.markdown("""
    <div class="sidebar-nav-item active">
        <span style="font-size: 1.5rem; margin-bottom: 0.3rem;">🏠</span>
        <span style="font-size: 0.65rem; color: white; font-weight: 600;">Dashboard</span>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<div style='height: 1.5rem;'></div>", unsafe_allow_html=True)
    
    # Section Filtres avec icône
    st.markdown("""
    <div style="text-align: center; margin: 1.5rem 0 1rem 0;">
        <span style="font-size: 1.2rem;">🎛️</span>
        <p style="font-size: 0.7rem; color: #9ca3af; margin: 0.3rem 0 0 0; font-weight: 600;">FILTRES</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Filtre par segment - version compacte
    selected_segments = st.multiselect(
        "",
        options=list(segment_names.values()),
        default=list(segment_names.values()),
        label_visibility="collapsed"
    )
    
    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)
    
    # Filtres RFM avec icônes
    st.markdown("""
    <div style="text-align: center; margin: 1rem 0 0.5rem 0;">
        <span style="font-size: 1rem;">📈</span>
        <p style="font-size: 0.65rem; color: #9ca3af; margin: 0.2rem 0 0 0;">RFM</p>
    </div>
    """, unsafe_allow_html=True)
    
    r_filter = st.slider("R", 1, 5, (1, 5), label_visibility="collapsed")
    f_filter = st.slider("F", 1, 5, (1, 5), label_visibility="collapsed")
    m_filter = st.slider("M", 1, 5, (1, 5), label_visibility="collapsed")
    
    st.markdown("<div style='height: 1.5rem;'></div>", unsafe_allow_html=True)
    
    # Options avec icône
    st.markdown("""
    <div style="text-align: center; margin: 1rem 0 0.5rem 0;">
        <span style="font-size: 1rem;">⚙️</span>
    </div>
    """, unsafe_allow_html=True)
    
    show_3d = st.checkbox("3D", value=True)
    show_distribution = st.checkbox("Dist", value=True)
    
    # Boutons navigation en bas
    st.markdown("<div style='position: fixed; bottom: 2rem; width: 70px;'>", unsafe_allow_html=True)
    st.markdown("""
    <div class="sidebar-nav-item" style="margin: 0.3rem 0;">
        <span style="font-size: 1.3rem;">💰</span>
        <span style="font-size: 0.55rem; color: #9ca3af;">Revenus</span>
    </div>
    <div class="sidebar-nav-item" style="margin: 0.3rem 0;">
        <span style="font-size: 1.3rem;">⚙️</span>
        <span style="font-size: 0.55rem; color: #9ca3af;">Réglages</span>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

# Filtrer les données
filtered_df = rfm_df[
    (rfm_df["Segment_Label"].isin(selected_segments)) &
    (rfm_df["R_score"].between(r_filter[0], r_filter[1])) &
    (rfm_df["F_score"].between(f_filter[0], f_filter[1])) &
    (rfm_df["M_score"].between(m_filter[0], m_filter[1]))
]

# KPIs en haut avec mini-graphiques
col1, col2, col3, col4 = st.columns(4)

with col1:
    # Total Clients avec mini bar chart
    total_clients = len(filtered_df)
    delta_clients = len(filtered_df) - len(rfm_df)
    segment_counts = filtered_df.groupby('Segment').size().values
    
    fig_mini1 = go.Figure(data=[go.Bar(
        x=list(range(len(segment_counts))),
        y=segment_counts,
        marker=dict(color=['#8b5cf6', '#ef4444', '#10b981', '#6366f1']),
        showlegend=False
    )])
    fig_mini1.update_layout(
        height=60,
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        xaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
        yaxis=dict(showgrid=False, showticklabels=False, zeroline=False)
    )
    
    st.markdown(f"""
    <div style="background: rgba(45, 47, 58, 0.6); padding: 1.2rem; border-radius: 12px; border: 1px solid rgba(124, 58, 237, 0.2);">
        <p style="color: #9ca3af; font-size: 0.75rem; margin: 0; text-transform: uppercase; letter-spacing: 0.5px;">Total Clients</p>
        <h2 style="color: #ffffff; font-size: 1.8rem; margin: 0.3rem 0; font-weight: 700;">{total_clients:,}</h2>
        <p style="color: {'#10b981' if delta_clients >= 0 else '#ef4444'}; font-size: 0.8rem; margin: 0;">{'▲' if delta_clients >= 0 else '▼'} {abs(delta_clients)} depuis filtre</p>
    </div>
    """, unsafe_allow_html=True)
    st.plotly_chart(fig_mini1, use_container_width=True, config={'displayModeBar': False})

with col2:
    # Récence avec mini line chart
    avg_r = filtered_df["R_score"].mean()
    delta_r = avg_r - rfm_df['R_score'].mean()
    r_trend = filtered_df.groupby('Segment')['R_score'].mean().values
    
    fig_mini2 = go.Figure(data=[go.Scatter(
        x=list(range(len(r_trend))),
        y=r_trend,
        mode='lines',
        line=dict(color='#8b5cf6', width=2),
        fill='tozeroy',
        fillcolor='rgba(139, 92, 246, 0.3)',
        showlegend=False
    )])
    fig_mini2.update_layout(
        height=60,
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        xaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
        yaxis=dict(showgrid=False, showticklabels=False, zeroline=False)
    )
    
    st.markdown(f"""
    <div style="background: rgba(45, 47, 58, 0.6); padding: 1.2rem; border-radius: 12px; border: 1px solid rgba(124, 58, 237, 0.2);">
        <p style="color: #9ca3af; font-size: 0.75rem; margin: 0; text-transform: uppercase; letter-spacing: 0.5px;">Récence Moyenne</p>
        <h2 style="color: #ffffff; font-size: 1.8rem; margin: 0.3rem 0; font-weight: 700;">{avg_r:.2f}</h2>
        <p style="color: {'#10b981' if delta_r >= 0 else '#ef4444'}; font-size: 0.8rem; margin: 0;">{'▲' if delta_r >= 0 else '▼'} {abs(delta_r):.2f} vs total</p>
    </div>
    """, unsafe_allow_html=True)
    st.plotly_chart(fig_mini2, use_container_width=True, config={'displayModeBar': False})

with col3:
    # Fréquence avec mini area chart
    avg_f = filtered_df["F_score"].mean()
    delta_f = avg_f - rfm_df['F_score'].mean()
    f_trend = filtered_df.groupby('Segment')['F_score'].mean().values
    
    fig_mini3 = go.Figure(data=[go.Scatter(
        x=list(range(len(f_trend))),
        y=f_trend,
        mode='lines',
        line=dict(color='#10b981', width=2),
        fill='tozeroy',
        fillcolor='rgba(16, 185, 129, 0.3)',
        showlegend=False
    )])
    fig_mini3.update_layout(
        height=60,
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        xaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
        yaxis=dict(showgrid=False, showticklabels=False, zeroline=False)
    )
    
    st.markdown(f"""
    <div style="background: rgba(45, 47, 58, 0.6); padding: 1.2rem; border-radius: 12px; border: 1px solid rgba(124, 58, 237, 0.2);">
        <p style="color: #9ca3af; font-size: 0.75rem; margin: 0; text-transform: uppercase; letter-spacing: 0.5px;">Fréquence Moyenne</p>
        <h2 style="color: #ffffff; font-size: 1.8rem; margin: 0.3rem 0; font-weight: 700;">{avg_f:.2f}</h2>
        <p style="color: {'#10b981' if delta_f >= 0 else '#ef4444'}; font-size: 0.8rem; margin: 0;">{'▲' if delta_f >= 0 else '▼'} {abs(delta_f):.2f} vs total</p>
    </div>
    """, unsafe_allow_html=True)
    st.plotly_chart(fig_mini3, use_container_width=True, config={'displayModeBar': False})

with col4:
    # Montant avec mini bar chart
    avg_m = filtered_df["M_score"].mean()
    delta_m = avg_m - rfm_df['M_score'].mean()
    m_trend = filtered_df.groupby('Segment')['M_score'].mean().values
    
    fig_mini4 = go.Figure(data=[go.Bar(
        x=list(range(len(m_trend))),
        y=m_trend,
        marker=dict(color=['#6366f1', '#8b5cf6', '#10b981', '#ef4444']),
        showlegend=False
    )])
    fig_mini4.update_layout(
        height=60,
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        xaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
        yaxis=dict(showgrid=False, showticklabels=False, zeroline=False)
    )
    
    st.markdown(f"""
    <div style="background: rgba(45, 47, 58, 0.6); padding: 1.2rem; border-radius: 12px; border: 1px solid rgba(124, 58, 237, 0.2);">
        <p style="color: #9ca3af; font-size: 0.75rem; margin: 0; text-transform: uppercase; letter-spacing: 0.5px;">Montant Moyen</p>
        <h2 style="color: #ffffff; font-size: 1.8rem; margin: 0.3rem 0; font-weight: 700;">{avg_m:.2f}</h2>
        <p style="color: {'#10b981' if delta_m >= 0 else '#ef4444'}; font-size: 0.8rem; margin: 0;">{'▲' if delta_m >= 0 else '▼'} {abs(delta_m):.2f} vs total</p>
    </div>
    """, unsafe_allow_html=True)
    st.plotly_chart(fig_mini4, use_container_width=True, config={'displayModeBar': False})

st.markdown("---")

# Tabs pour organisation
tab1, tab2, tab3, tab4 = st.tabs(["Vue d'ensemble", "Analyse Détaillée", "Prédiction", "Export"])

with tab1:
    # Row 1: Graphique principal et segments cards
    col1, col2 = st.columns([2.5, 1])
    
    with col1:
        # Graphique de tendance RFM
        fig_performance = go.Figure()
        
        for seg_id, seg_name in segment_names.items():
            seg_data = filtered_df[filtered_df['Segment'] == seg_id]
            if len(seg_data) > 0:
                # Créer une courbe pour chaque segment
                x_vals = seg_data.groupby('R_score')['F_score'].mean().index
                y_vals = seg_data.groupby('R_score')['F_score'].mean().values
                
                fig_performance.add_trace(go.Scatter(
                    x=x_vals,
                    y=y_vals,
                    mode='lines+markers',
                    name=seg_name,
                    line=dict(color=segment_colors[seg_id], width=3),
                    marker=dict(size=8)
                ))
        
        fig_performance.update_layout(
            title="Performance par Segment",
            height=300,
            paper_bgcolor='rgba(45, 47, 58, 0.5)',
            plot_bgcolor='rgba(45, 47, 58, 0.5)',
            font=dict(color='white'),
            xaxis=dict(title="Récence Score", gridcolor='rgba(124, 58, 237, 0.1)'),
            yaxis=dict(title="Fréquence Moyenne", gridcolor='rgba(124, 58, 237, 0.1)'),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=40, r=20, t=60, b=40)
        )
        st.plotly_chart(fig_performance, use_container_width=True, config={'displayModeBar': False})
    
    with col2:
        # Cards segments colorées
        for seg_id, seg_name in segment_names.items():
            seg_count = len(filtered_df[filtered_df['Segment'] == seg_id])
            seg_pct = (seg_count / len(filtered_df) * 100) if len(filtered_df) > 0 else 0
            
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, {segment_colors[seg_id]}30 0%, {segment_colors[seg_id]}10 100%); 
                        padding: 1rem; border-radius: 10px; margin-bottom: 0.8rem; 
                        border-left: 4px solid {segment_colors[seg_id]};">
                <p style="color: #9ca3af; font-size: 0.7rem; margin: 0; text-transform: uppercase;">{seg_name}</p>
                <h3 style="color: #ffffff; font-size: 1.5rem; margin: 0.2rem 0; font-weight: 700;">{seg_count:,}</h3>
                <p style="color: {segment_colors[seg_id]}; font-size: 0.85rem; margin: 0; font-weight: 600;">{seg_pct:.1f}%</p>
            </div>
            """, unsafe_allow_html=True)
    
    st.markdown("<div style='margin: 1.5rem 0;'></div>", unsafe_allow_html=True)
    
    # Row 2: Scatter et Liste
    col3, col4 = st.columns([1.5, 1])
    
    with col3:
        # Scatter plot plus compact
        fig_scatter = px.scatter(
            filtered_df.sample(min(500, len(filtered_df))),
            x='R_score',
            y='M_score',
            color='Segment_Label',
            size='F_score',
            hover_data=['customer_unique_id'],
            color_discrete_map={v: segment_colors[k] for k, v in segment_names.items()}
        )
        fig_scatter.update_layout(
            title="Analyse RFM",
            height=280,
            paper_bgcolor='rgba(45, 47, 58, 0.5)',
            plot_bgcolor='rgba(45, 47, 58, 0.5)',
            font=dict(color='white', size=10),
            xaxis=dict(gridcolor='rgba(124, 58, 237, 0.1)'),
            yaxis=dict(gridcolor='rgba(124, 58, 237, 0.1)'),
            legend=dict(font=dict(size=9)),
            margin=dict(l=40, r=20, t=40, b=40)
        )
        st.plotly_chart(fig_scatter, use_container_width=True, config={'displayModeBar': False})
    
    with col4:
        # Top clients par segment
        st.markdown("""
        <div style="background: rgba(45, 47, 58, 0.5); padding: 1rem; border-radius: 10px; border: 1px solid rgba(124, 58, 237, 0.2);">
            <h4 style="color: #ffffff; margin: 0 0 1rem 0; font-size: 0.95rem;">Top Segments</h4>
        </div>
        """, unsafe_allow_html=True)
        
        # Résumé compact
        summary_data = []
        for seg_id, seg_name in segment_names.items():
            seg_df = filtered_df[filtered_df['Segment'] == seg_id]
            if len(seg_df) > 0:
                summary_data.append({
                    'Segment': seg_name,
                    'Clients': len(seg_df),
                    'R': f"{seg_df['R_score'].mean():.1f}",
                    'F': f"{seg_df['F_score'].mean():.1f}",
                    'M': f"{seg_df['M_score'].mean():.1f}"
                })
        
        summary_df = pd.DataFrame(summary_data)
        st.dataframe(
            summary_df,
            hide_index=True,
            use_container_width=True,
            height=220
        )

with tab2:
    if show_3d:
        st.subheader("Visualisation 3D des Segments")
        fig_3d = px.scatter_3d(
            filtered_df.sample(min(1000, len(filtered_df))),  # Limiter pour performance
            x='R_score',
            y='F_score',
            z='M_score',
            color='Segment_Label',
            color_discrete_map={v: segment_colors[k] for k, v in segment_names.items()},
            hover_data=['customer_unique_id'],
            title="Espace RFM 3D"
        )
        fig_3d.update_layout(height=600)
        st.plotly_chart(fig_3d, use_container_width=True)
    
    if show_distribution:
        st.subheader("Distributions des Scores par Segment")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            fig_r = px.box(filtered_df, x='Segment_Label', y='R_score', color='Segment_Label',
                          color_discrete_map={v: segment_colors[k] for k, v in segment_names.items()},
                          title="Distribution Récence")
            fig_r.update_layout(
                height=280,
                paper_bgcolor='rgba(45, 47, 58, 0.5)',
                plot_bgcolor='rgba(45, 47, 58, 0.5)',
                font=dict(color='white', size=10),
                xaxis=dict(gridcolor='rgba(124, 58, 237, 0.1)', showticklabels=False),
                yaxis=dict(gridcolor='rgba(124, 58, 237, 0.1)'),
                showlegend=False,
                margin=dict(l=40, r=20, t=40, b=20)
            )
            st.plotly_chart(fig_r, use_container_width=True, config={'displayModeBar': False})
        
        with col2:
            fig_f = px.box(filtered_df, x='Segment_Label', y='F_score', color='Segment_Label',
                          color_discrete_map={v: segment_colors[k] for k, v in segment_names.items()},
                          title="Distribution Fréquence")
            fig_f.update_layout(
                height=280,
                paper_bgcolor='rgba(45, 47, 58, 0.5)',
                plot_bgcolor='rgba(45, 47, 58, 0.5)',
                font=dict(color='white', size=10),
                xaxis=dict(gridcolor='rgba(124, 58, 237, 0.1)', showticklabels=False),
                yaxis=dict(gridcolor='rgba(124, 58, 237, 0.1)'),
                showlegend=False,
                margin=dict(l=40, r=20, t=40, b=20)
            )
            st.plotly_chart(fig_f, use_container_width=True, config={'displayModeBar': False})
        
        with col3:
            fig_m = px.box(filtered_df, x='Segment_Label', y='M_score', color='Segment_Label',
                          color_discrete_map={v: segment_colors[k] for k, v in segment_names.items()},
                          title="Distribution Montant")
            fig_m.update_layout(
                height=280,
                paper_bgcolor='rgba(45, 47, 58, 0.5)',
                plot_bgcolor='rgba(45, 47, 58, 0.5)',
                font=dict(color='white', size=10),
                xaxis=dict(gridcolor='rgba(124, 58, 237, 0.1)', showticklabels=False),
                yaxis=dict(gridcolor='rgba(124, 58, 237, 0.1)'),
                showlegend=False,
                margin=dict(l=40, r=20, t=40, b=20)
            )
            st.plotly_chart(fig_m, use_container_width=True, config={'displayModeBar': False})
    
    # Heatmap de corrélation
    st.subheader("Heatmap de Corrélation")
    corr_matrix = filtered_df[["R_score", "F_score", "M_score", "Segment"]].corr()
    fig_heatmap = px.imshow(
        corr_matrix,
        text_auto='.2f',
        color_continuous_scale='RdBu_r',
        title="Matrice de corrélation RFM"
    )
    fig_heatmap.update_layout(height=400)
    st.plotly_chart(fig_heatmap, use_container_width=True)

with tab3:
    st.subheader("Prédiction de Segment pour Nouveau Client")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("### Entrez les scores RFM")
        
        with st.form("prediction_form"):
            R = st.slider("Récence (R_score)", 1, 5, 3, 
                         help="1 = très récent, 5 = ancien")
            F = st.slider("Fréquence (F_score)", 1, 5, 3,
                         help="1 = peu fréquent, 5 = très fréquent")
            M = st.slider("Montant (M_score)", 1, 5, 3,
                         help="1 = faible montant, 5 = montant élevé")
            
            submitted = st.form_submit_button("Prédire le Segment", use_container_width=True)
        
        if submitted:
            nouveau_client = [[R, F, M]]
            nouveau_scaled = scaler.transform(nouveau_client)
            cluster_pred = rf_model.predict(nouveau_scaled)[0]
            proba = rf_model.predict_proba(nouveau_scaled)[0]
            
            segment_label = segment_names[cluster_pred]
            segment_color = segment_colors[cluster_pred]
            
            st.markdown(f"""
            <div style="background-color: {segment_color}; padding: 2rem; border-radius: 15px; text-align: center; margin-top: 1rem;">
                <h2 style="color: white; margin: 0;">Segment Prédit</h2>
                <h1 style="color: white; margin: 0.5rem 0; font-size: 3rem;">{segment_label}</h1>
                <p style="color: white; font-size: 1.2rem;">Confiance: {proba[cluster_pred]*100:.1f}%</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Afficher les probabilités pour tous les segments
            st.markdown("### Probabilités par segment")
            prob_df = pd.DataFrame({
                'Segment': [segment_names[i] for i in range(len(proba))],
                'Probabilité': proba
            })
            fig_prob = px.bar(
                prob_df,
                x='Probabilité',
                y='Segment',
                orientation='h',
                color='Probabilité',
                color_continuous_scale='Viridis'
            )
            fig_prob.update_layout(height=300)
            st.plotly_chart(fig_prob, use_container_width=True)
    
    with col2:
        st.markdown("### Recommandations par Segment")
        
        recommendations = {
            0: {
                "icon": "",
                "title": "Clients VIP",
                "desc": "Vos meilleurs clients !",
                "actions": [
                    "Programme de fidélité exclusif",
                    "Offres personnalisées premium",
                    "Service client prioritaire",
                    "Événements VIP"
                ]
            },
            1: {
                "icon": "",
                "title": "Clients à risque",
                "desc": "Attention, risque de churn",
                "actions": [
                    "Offres de réactivation",
                    "Campagne email ciblée",
                    "Enquête de satisfaction",
                    "Promotions attractives"
                ]
            },
            2: {
                "icon": "",
                "title": "Clients fidèles",
                "desc": "Fidèles et réguliers",
                "actions": [
                    "Programme de parrainage",
                    "Récompenses de fidélité",
                    "Newsletter exclusive",
                    "Bonus anniversaire"
                ]
            },
            3: {
                "icon": "",
                "title": "Nouveaux clients",
                "desc": "Bienvenue !",
                "actions": [
                    "Email de bienvenue",
                    "Offre premier achat",
                    "Guides d'utilisation",
                    "Onboarding personnalisé"
                ]
            }
        }
        
        if submitted:
            rec = recommendations[cluster_pred]
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, {segment_color}20 0%, {segment_color}40 100%); 
                        padding: 1.5rem; border-radius: 10px; border-left: 5px solid {segment_color};">
                <h3>{rec['icon']} {rec['title']}</h3>
                <p><em>{rec['desc']}</em></p>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("#### Actions recommandées:")
            for action in rec['actions']:
                st.markdown(f"- {action}")

with tab4:
    st.subheader("Export des Données")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### Télécharger les données filtrées")
        
        # Préparer les données pour export
        export_df = filtered_df[["customer_unique_id", "R_score", "F_score", "M_score", "Segment", "Segment_Label"]]
        
        csv = export_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="Télécharger CSV",
            data=csv,
            file_name=f"rfm_segments_export_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            use_container_width=True
        )
        
        # Export Excel
        try:
            from io import BytesIO
            buffer = BytesIO()
            with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
                export_df.to_excel(writer, index=False, sheet_name='RFM_Segments')
            
            st.download_button(
                label="Télécharger Excel",
                data=buffer.getvalue(),
                file_name=f"rfm_segments_export_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
                mime="application/vnd.ms-excel",
                use_container_width=True
            )
        except ImportError:
            st.info("Installez 'openpyxl' pour exporter en Excel: pip install openpyxl")
    
    with col2:
        st.markdown("### Statistiques d'Export")
        st.metric("Nombre de lignes", len(export_df))
        st.metric("Nombre de colonnes", len(export_df.columns))
        st.metric("Segments inclus", len(export_df["Segment"].unique()))
        
        st.info(f"""
        📋 **Résumé:**
        - {len(export_df):,} clients exportés
        - Filtres appliqués: {len(selected_segments)} segments
        - Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
        """)

# Footer dark mode
st.markdown("""
<div class="footer-card">
    <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 1.5rem;">
        <div>
            <h3 style="margin: 0; color: #ffffff; font-size: 1.2rem;">Olist RFM Analytics Platform</h3>
            <p style="margin: 0.5rem 0 0 0; color: #9ca3af; font-size: 0.9rem;">Version 3.0 • Enterprise Edition • Dark Mode</p>
        </div>
        <div style="display: flex; gap: 0.8rem; flex-wrap: wrap;">
            <span class="badge-pro">Random Forest ML</span>
            <span class="badge-pro">""" + f"{len(rfm_df):,}" + """ Clients</span>
            <span class="badge-pro">4 Segments</span>
        </div>
    </div>
    <hr style="margin: 1.5rem 0; border-color: rgba(124, 58, 237, 0.2);">
    <p style="text-align: center; color: #6b7280; font-size: 0.85rem; margin: 0;">
        © 2025 Olist Analytics • Powered by Streamlit, Plotly & Scikit-learn
    </p>
</div>
""", unsafe_allow_html=True)
