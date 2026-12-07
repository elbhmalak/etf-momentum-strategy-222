import streamlit as st


# ============================================================
# CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="ETF Momentum | Portfolio Analytics",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# PALETTE GRAPHIQUE
# ============================================================

COLORS = {
    "background": "#0B0718",
    "card": "#17112B",
    "border": "#302447",
    "purple": "#8B5CF6",
    "pink": "#EC4899",
    "mauve": "#C084FC",
    "cyan": "#22D3EE",
    "white": "#F8FAFC",
    "grey": "#A1A1AA",
}

STRATEGY_COLORS = {
    "Equal Weight": COLORS["cyan"],
    "Momentum classique": COLORS["purple"],
    "Momentum dynamique": COLORS["pink"],
    "MSCI Europe": "#94A3B8",
}


# ============================================================
# CSS — IDENTITÉ VISUELLE
# ============================================================

st.markdown("""
<style>

.stApp {
    background:
        radial-gradient(ellipse at 10% 0%, #21113D 0%, transparent 35%),
        radial-gradient(ellipse at 90% 15%, #30102E 0%, transparent 30%),
        #0B0718;
    color: #F8FAFC;
}

[data-testid="stSidebar"] {
    background: #100B20;
    border-right: 1px solid #302447;
}

.block-container {
    padding-top: 2.5rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

h1, h2, h3 {
    color: #F8FAFC !important;
}

[data-testid="stMetric"] {
    background: #17112B;
    border: 1px solid #302447;
    border-radius: 15px;
    padding: 18px;
}

[data-testid="stMetricLabel"] {
    color: #A1A1AA !important;
}

[data-testid="stMetricValue"] {
    color: #F8FAFC !important;
}

.demo-banner {
    background: linear-gradient(90deg, #35142F, #24183D);
    border: 1px solid #EC4899;
    border-left: 4px solid #EC4899;
    border-radius: 10px;
    padding: 13px 20px;
    margin: 20px 0 30px 0;
    color: #FBCFE8;
    font-size: 13px;
    letter-spacing: 0.5px;
}

.header-label {
    color: #C084FC;
    text-transform: uppercase;
    font-size: 11px;
    letter-spacing: 2px;
    font-weight: 700;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    letter-spacing: -1.5px;
    margin-bottom: 0;
}

.subtitle {
    color: #A1A1AA;
    font-size: 15px;
    margin-top: 5px;
}

.section-label {
    color: #C084FC;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 5px;
}

.kpi-card {
    background: linear-gradient(145deg, #1D1534, #151024);
    border: 1px solid #302447;
    border-radius: 15px;
    padding: 20px;
    min-height: 125px;
    position: relative;
    overflow: hidden;
}

.kpi-card:before {
    content: "";
    position: absolute;
    top: 0;
    left: 0;
    width: 100%;
    height: 3px;
    background: linear-gradient(90deg, #8B5CF6, #EC4899);
}

.kpi-label {
    color: #A1A1AA;
    font-size: 12px;
}

.kpi-value {
    color: #FFFFFF;
    font-size: 25px;
    font-weight: 750;
    margin-top: 12px;
}

.kpi-caption {
    color: #C084FC;
    font-size: 10px;
    margin-top: 7px;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #302447;
    border-radius: 12px;
}

hr {
    border-color: #302447;
}

/* ============================================================
   AMÉLIORATION DU CONTRASTE ET DE LA LISIBILITÉ
   ============================================================ */

[data-testid="stHeader"] {
    background: #0B0718;
}

/* Textes du menu latéral */
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label {
    color: #E8E2F2 !important;
    font-size: 14px;
}

/* Menus déroulants */
[data-baseweb="select"] > div {
    background-color: #251B38 !important;
    border-color: #49365F !important;
    border-radius: 9px;
    color: #F8FAFC !important;
}

/* Textes secondaires */
.subtitle {
    color: #C4BDD3 !important;
    line-height: 1.6;
}

.kpi-label {
    color: #D1C9E0 !important;
    font-size: 13px;
}

.kpi-caption {
    color: #D8B4FE !important;
    font-size: 11px;
}

.section-label {
    color: #D8B4FE !important;
    margin-top: 20px;
    margin-bottom: 12px;
}

/* Cartes KPI */
.kpi-card {
    border: 1px solid #49365F;
    transition: transform 0.2s ease,
                border-color 0.2s ease;
}

.kpi-card:hover {
    transform: translateY(-3px);
    border-color: #C084FC;
}

/* Séparateurs */
hr {
    border-color: #49365F !important;
}

/* Boutons */
.stButton > button,
.stDownloadButton > button {
    background: #251B38;
    color: #F8FAFC;
    border: 1px solid #8B5CF6;
    border-radius: 9px;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #43265F;
    border-color: #EC4899;
    color: #FFFFFF;
}

/* BARRE LATÉRALE FIXE */

[data-testid="stSidebarCollapseButton"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"] {
    display: none !important;
}

/* Largeur de la barre latérale */

[data-testid="stSidebar"] {
    min-width: 310px !important;
    max-width: 310px !important;
}

[data-testid="stSidebar"] > div:first-child {
    width: 310px !important;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# NAVIGATION ET PARAMÈTRES COMMUNS
# ============================================================

from datetime import date

from portfolio_allocation import render_portfolio_allocation
from overview import render_overview
from strategy_comparison import render_strategy_comparison
from momentum_parameters import render_momentum_parameters
from risk_costs import render_risk_costs
from ml_research import render_ml_research


st.sidebar.markdown("## ✦ Navigation")

page = st.sidebar.radio(
    "Sélectionner une page",
    [
        "Overview",
        "Portfolio Allocation",
        "Strategy Comparison",
        "Momentum & Parameters",
        "Risk & Transaction Costs",
        "Machine Learning Research",
    ],
    label_visibility="collapsed",
)

st.sidebar.markdown("---")

st.sidebar.markdown("## ✦ Configuration")

st.sidebar.caption("Paramètres de simulation historique")


def reset_parameters():

    keys = [
        "capital",
        "start",
        "end",
        "momentum_window",
        "momentum_lambda",
        "momentum_top_n",
        "frequency",
        "transaction_fees",
        "sensitivity_results",
        "sensitivity_signature",
    ]

    for key in keys:
        st.session_state.pop(key, None)


st.sidebar.button(
    "Réinitialiser les paramètres",
    on_click=reset_parameters,
    width="stretch",
)

initial_capital = st.sidebar.number_input(
    "Capital initial (USD)",
    min_value=1000,
    max_value=10000000,
    value=100000,
    step=10000,
    key="capital",
)

start_date = st.sidebar.date_input(
    "Date de début",
    value=date(2004, 1, 1),
    min_value=date(2004, 1, 1),
    max_value=date(2025, 12, 31),
    key="start",
)

end_date = st.sidebar.date_input(
    "Date de fin",
    value=date(2025, 12, 31),
    min_value=date(2004, 1, 1),
    max_value=date(2025, 12, 31),
    key="end",
)

st.sidebar.markdown("---")

lookback = st.sidebar.selectbox(
    "Fenêtre Momentum (mois)",
    [1, 3, 6, 12],
    index=3,
    key="momentum_window",
)

lambda_value = st.sidebar.slider(
    "Sensibilité Momentum — λ",
    min_value=0.0,
    max_value=2.0,
    value=0.5,
    step=0.05,
    key="momentum_lambda",
)

top_n = st.sidebar.slider(
    "Nombre d'ETF — Momentum classique",
    min_value=1,
    max_value=10,
    value=5,
    key="momentum_top_n",
)

frequency = st.sidebar.selectbox(
    "Rebalancement",
    ["Mensuel", "Trimestriel", "Semestriel"],
    key="frequency",
)

fees_bps = st.sidebar.slider(
    "Frais de transaction (bps)",
    min_value=0,
    max_value=50,
    value=10,
    step=1,
    key="transaction_fees",
    help=(
        "Coût proportionnel au montant acheté ou vendu. "
        "10 bps correspondent à 0,10 %."
    ),
)

st.sidebar.markdown("---")

st.sidebar.markdown(
    """
    <div style="
        background:#25152F;
        border:1px solid #8B5CF6;
        border-radius:10px;
        padding:15px;
        color:#E8E2F2;
        font-size:12px;
        line-height:1.6;
    ">
        ✦ HISTORICAL SIMULATION<br><br>
        10 European ETFs<br>
        USD · Long-only<br>
        MSCI Europe Net Total Return
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# VALIDATION DES PARAMÈTRES
# ============================================================

if page != "Machine Learning Research" and start_date >= end_date:

    st.error(
        "La date de début doit être antérieure "
        "à la date de fin."
    )

    st.stop()


# ============================================================
# CONFIGURATION COMMUNE
# ============================================================

settings = {
    "initial_capital": initial_capital,
    "start_date": start_date,
    "end_date": end_date,
    "lookback": lookback,
    "lambda_value": lambda_value,
    "top_n": top_n,
    "frequency": frequency,
    "fees_bps": fees_bps,
}


# ============================================================
# GLOSSAIRE FINANCIER
# ============================================================

with st.sidebar.expander("ⓘ Glossaire financier"):

    st.markdown("""
    **Rendement annualisé**  
    Taux de croissance annuel composé du portefeuille.

    **Volatilité annualisée**  
    Mesure de la dispersion des rendements.

    **Sharpe ratio**  
    Rendement excédentaire rapporté à la volatilité.

    **Maximum drawdown**  
    Perte maximale depuis un précédent sommet.

    **Tracking error**  
    Volatilité des écarts de rendement au benchmark.

    **Information ratio**  
    Rendement actif rapporté au risque actif.

    **Turnover**  
    Mesure de la rotation du portefeuille.

    **Nombre effectif d'ETF**  
    Indicateur de diversification tenant compte
    des pondérations.

    **Lambda (λ)**  
    Intensité de l'exposition au signal Momentum.

    **Basis points (bps)**  
    1 bps = 0,01 %.  
    10 bps = 0,10 %.

    **Rank IC**  
    Corrélation de rang entre les prédictions
    et les rendements futurs observés.
    """)

# ============================================================
# AFFICHAGE DES PAGES
# ============================================================

if page == "Overview":

    render_overview(settings)

elif page == "Portfolio Allocation":

    render_portfolio_allocation(settings)

elif page == "Strategy Comparison":

    render_strategy_comparison(settings)

elif page == "Momentum & Parameters":

    render_momentum_parameters(settings)

elif page == "Risk & Transaction Costs":

    render_risk_costs(settings)

elif page == "Machine Learning Research":

    render_ml_research()