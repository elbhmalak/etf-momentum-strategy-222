import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go


# ============================================================
# CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="ETF Momentum | Portfolio Analytics",
    page_icon="✦",
    layout="wide"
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

</style>
""", unsafe_allow_html=True)

# ============================================================
# NAVIGATION DU DASHBOARD
# ============================================================

from portfolio_allocation import render_portfolio_allocation

st.sidebar.markdown("## ✦ Navigation")

page = st.sidebar.radio(
    "Sélectionner une page",
    [
        "Overview",
        "Portfolio Allocation",
    ],
    label_visibility="collapsed",
)

st.sidebar.markdown("---")

if page == "Portfolio Allocation":

    render_portfolio_allocation()

    st.stop()
# ============================================================
# DONNÉES FICTIVES — NE PAS UTILISER POUR L'ANALYSE FINANCIÈRE
# ============================================================

def generate_demo_data(
    start_date,
    end_date,
    initial_capital,
    lambda_value
):
    """
    DONNÉES 100 % FICTIVES.

    Générées uniquement pour tester l'interface.

    À remplacer par les résultats du véritable backtesting.
    """

    dates = pd.bdate_range(start_date, end_date)
    rng = np.random.default_rng(42)

    returns = pd.DataFrame(index=dates)

    returns["Equal Weight"] = rng.normal(
        0.00025, 0.008, len(dates)
    )

    returns["Momentum classique"] = rng.normal(
        0.00032, 0.009, len(dates)
    )

    returns["Momentum dynamique"] = rng.normal(
        0.00030 + lambda_value * 0.00002,
        0.009 + lambda_value * 0.0005,
        len(dates)
    )

    returns["MSCI Europe"] = rng.normal(
        0.00028, 0.0085, len(dates)
    )

    portfolio_values = initial_capital * (1 + returns).cumprod()

    return returns, portfolio_values


# ============================================================
# MÉTRIQUES FICTIVES
# ============================================================

def calculate_metrics(values, returns):

    years = len(values) / 252

    annual_return = (
        (values.iloc[-1] / values.iloc[0]) ** (1 / years) - 1
        if years > 0 else np.nan
    )

    volatility = returns.std() * np.sqrt(252)

    sharpe = (
        returns.mean() / returns.std() * np.sqrt(252)
        if returns.std() != 0 else np.nan
    )

    drawdown = values / values.cummax() - 1

    max_drawdown = drawdown.min()

    return annual_return, volatility, sharpe, max_drawdown


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.markdown("## ✦ Configuration")

st.sidebar.caption("Paramètres de démonstration")

initial_capital = st.sidebar.number_input(
    "Capital initial (€)",
    min_value=1000,
    max_value=10000000,
    value=100000,
    step=10000
)

start_date = st.sidebar.date_input(
    "Date de début",
    value=pd.Timestamp("2018-01-01")
)

end_date = st.sidebar.date_input(
    "Date de fin",
    value=pd.Timestamp("2025-12-31")
)

st.sidebar.markdown("---")

lambda_value = st.sidebar.slider(
    "Sensibilité Momentum — λ",
    min_value=0.0,
    max_value=2.0,
    value=0.5,
    step=0.1
)

rebalancing = st.sidebar.selectbox(
    "Rebalancement",
    ["Mensuel", "Trimestriel", "Semestriel"]
)

st.sidebar.markdown("---")

st.sidebar.markdown(
    """
    <div style="
        background:#25152F;
        border:1px solid #EC4899;
        border-radius:10px;
        padding:13px;
        color:#FBCFE8;
        font-size:12px;
    ">
    ✦ MODE DÉMONSTRATION<br><br>
    Les résultats affichés sont entièrement fictifs.
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# VÉRIFICATION DES DATES
# ============================================================

if start_date >= end_date:
    st.error("La date de début doit être antérieure à la date de fin.")
    st.stop()


# ============================================================
# GÉNÉRATION DES DONNÉES
# ============================================================

returns, portfolio_values = generate_demo_data(
    start_date,
    end_date,
    initial_capital,
    lambda_value
)


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="header-label">PORTFOLIO ANALYTICS PLATFORM</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="main-title">ETF Momentum Strategy</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Performance monitoring · Strategy comparison · Portfolio analytics'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="demo-banner">
    ✦ &nbsp; DEMO ENVIRONMENT &nbsp; | &nbsp;
    100 % DONNÉES FICTIVES — RÉSULTATS NON EXPLOITABLES
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# KPI
# ============================================================

st.markdown(
    '<div class="section-label">01 — Performance overview</div>',
    unsafe_allow_html=True
)

st.subheader("Vue d'ensemble")

selected_strategy = "Momentum dynamique"

annual_return, volatility, sharpe, max_drawdown = calculate_metrics(
    portfolio_values[selected_strategy],
    returns[selected_strategy]
)

final_value = portfolio_values[selected_strategy].iloc[-1]

kpis = [
    ("Portfolio value", f"{final_value:,.0f} €"),
    ("Annualized return", f"{annual_return:.2%}"),
    ("Annualized volatility", f"{volatility:.2%}"),
    ("Sharpe ratio", f"{sharpe:.2f}"),
    ("Maximum drawdown", f"{max_drawdown:.2%}")
]

cols = st.columns(5)

for col, (label, value) in zip(cols, kpis):

    with col:

        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">{label}</div>
                <div class="kpi-value">{value}</div>
                <div class="kpi-caption">DEMO DATA ONLY</div>
            </div>
            """,
            unsafe_allow_html=True
        )


# ============================================================
# GRAPHIQUE PLOTLY
# ============================================================

st.markdown("<br>", unsafe_allow_html=True)

st.markdown(
    '<div class="section-label">02 — Strategy performance</div>',
    unsafe_allow_html=True
)

st.subheader("Performance comparative")

st.caption(
    "Évolution d'un investissement initial normalisé à 100. "
    "Toutes les séries sont fictives."
)

normalized_values = (
    portfolio_values / portfolio_values.iloc[0] * 100
)

fig = go.Figure()

for strategy in normalized_values.columns:

    fig.add_trace(
        go.Scatter(
            x=normalized_values.index,
            y=normalized_values[strategy],
            name=strategy,
            mode="lines",
            line=dict(
                color=STRATEGY_COLORS[strategy],
                width=2.5
            ),
            hovertemplate=(
                "<b>%{fullData.name}</b><br>"
                "Date : %{x|%d/%m/%Y}<br>"
                "Indice : %{y:.2f}<extra></extra>"
            )
        )
    )

fig.update_layout(
    template="plotly_dark",
    height=470,
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(
        family="Arial",
        color="#A1A1AA",
        size=12
    ),
    margin=dict(l=15, r=15, t=25, b=15),
    hovermode="x unified",
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="right",
        x=1
    ),
    xaxis=dict(
        showgrid=False,
        zeroline=False
    ),
    yaxis=dict(
        title="Base 100",
        gridcolor="#302447",
        zeroline=False
    )
)

st.plotly_chart(
    fig,
    use_container_width=True
)


# ============================================================
# TABLEAU COMPARATIF
# ============================================================

st.markdown("<br>", unsafe_allow_html=True)

st.markdown(
    '<div class="section-label">03 — Strategy breakdown</div>',
    unsafe_allow_html=True
)

st.subheader("Comparaison des stratégies")

comparison = []

for strategy in portfolio_values.columns:

    ann_ret, vol, strategy_sharpe, mdd = calculate_metrics(
        portfolio_values[strategy],
        returns[strategy]
    )

    comparison.append({
        "Strategy": strategy,
        "Annualized return": ann_ret,
        "Volatility": vol,
        "Sharpe ratio": strategy_sharpe,
        "Maximum drawdown": mdd,
        "Final value (€)": portfolio_values[strategy].iloc[-1]
    })

comparison_df = pd.DataFrame(comparison)

st.dataframe(
    comparison_df.style.format({
        "Annualized return": "{:.2%}",
        "Volatility": "{:.2%}",
        "Sharpe ratio": "{:.2f}",
        "Maximum drawdown": "{:.2%}",
        "Final value (€)": "{:,.0f} €"
    }),
    use_container_width=True,
    hide_index=True
)


# ============================================================
# RAPPEL SUR LES DONNÉES
# ============================================================

st.markdown("<br>", unsafe_allow_html=True)

with st.expander("ⓘ Informations sur les données de démonstration"):

    st.error(
        """
        ATTENTION — DONNÉES FICTIVES

        Les rendements, valeurs de portefeuille, métriques
        et performances du benchmark sont générés artificiellement.

        Ils ne proviennent ni des données historiques du projet,
        ni du véritable moteur de backtesting.

        Cette version sert exclusivement à développer l'interface.
        """
    )

    st.write("Capital initial :", f"{initial_capital:,.0f} €")
    st.write("Lambda :", lambda_value)
    st.write("Rebalancement sélectionné :", rebalancing)