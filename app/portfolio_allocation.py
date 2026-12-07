
"""
Onglet de visualisation des allocations du portefeuille.
Utilise les stratégies existantes et les données historiques.
"""

import sys
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Accès aux modules du projet.
ROOT_DIR = Path(__file__).resolve().parents[1]

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data import INVESTMENT_UNIVERSE, ETF_COUNTRY_LABELS
from src.strategies import (
    equal_weight_strategy,
    classical_momentum_strategy,
    dynamic_momentum_strategy,
)


# ============================================================
# PALETTE GRAPHIQUE
# ============================================================

COUNTRY_COLORS = [
    "#8B5CF6",
    "#EC4899",
    "#C084FC",
    "#22D3EE",
    "#6366F1",
    "#D946EF",
    "#A78BFA",
    "#818CF8",
    "#F0ABFC",
    "#7C3AED",
]

TICKERS = sorted(INVESTMENT_UNIVERSE)

COLOR_MAP = dict(zip(TICKERS, COUNTRY_COLORS))


# ============================================================
# CHARGEMENT DES DONNÉES
# ============================================================

@st.cache_data
def load_etf_data():

    path = ROOT_DIR / "data" / "raw" / "etf_prices_daily.csv"

    data = pd.read_csv(path, parse_dates=["Date"])

    return data


# ============================================================
# CALCUL DES ALLOCATIONS
# ============================================================

@st.cache_data
def calculate_allocations(
    data,
    strategy,
    lookback,
    lambda_value,
    top_n,
    frequency,
):

    if strategy == "Equal Weight":

        weights = equal_weight_strategy(data)

    elif strategy == "Momentum classique":

        weights = classical_momentum_strategy(
            data,
            lookback=lookback,
            top_n=top_n,
        )

    else:

        weights = dynamic_momentum_strategy(
            data,
            lookback=lookback,
            lambda_value=lambda_value,
        )

    weights = weights.copy()

    weights["Date"] = pd.to_datetime(weights["Date"])

    # Harmoniser la période des stratégies.
    weights = weights.loc[
        weights["Date"] >= pd.Timestamp("2003-12-01")
    ]

    # Sélectionner les dates de rebalancement.
    if frequency == "Trimestriel":

        weights = weights.loc[
            weights["Date"].dt.month.isin([3, 6, 9, 12])
        ]

    elif frequency == "Semestriel":

        weights = weights.loc[
            weights["Date"].dt.month.isin([6, 12])
        ]

    return weights.sort_values("Date").reset_index(drop=True)


# ============================================================
# STYLE DES GRAPHIQUES
# ============================================================

def style_chart(fig, height=400):

    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="Arial",
            color="#E8E2F2",
            size=13,
        ),
        margin=dict(l=20, r=20, t=40, b=30),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            font=dict(
                color="#E8E2F2",
                size=12,
            ),
        ),
        hoverlabel=dict(
            bgcolor="#251B38",
            bordercolor="#8B5CF6",
            font_color="#FFFFFF",
            font_size=13,
        ),
    )

    fig.update_xaxes(
        gridcolor="#302447",
        tickfont=dict(color="#D1C9E0", size=12),
        title_font=dict(color="#E8E2F2"),
    )

    fig.update_yaxes(
        gridcolor="#302447",
        tickfont=dict(color="#D1C9E0", size=12),
        title_font=dict(color="#E8E2F2"),
    )

    return fig


# ============================================================
# AFFICHAGE DE L'ONGLET
# ============================================================

def render_portfolio_allocation():

    st.markdown(
        '<div class="header-label">PORTFOLIO ANALYTICS</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="main-title">Portfolio Allocation</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="subtitle">'
        'Geographic exposure · Portfolio weights · Diversification'
        '</div>',
        unsafe_allow_html=True,
    )

    # --------------------------------------------------------
    # PARAMÈTRES INTERACTIFS
    # --------------------------------------------------------

    st.sidebar.markdown("## ✦ Configuration")

    strategy = st.sidebar.selectbox(
        "Stratégie",
        [
            "Equal Weight",
            "Momentum classique",
            "Momentum dynamique",
        ],
        index=2,
    )

    lookback = 12
    lambda_value = 0.5
    top_n = 10

    if strategy != "Equal Weight":

        lookback = st.sidebar.selectbox(
            "Fenêtre Momentum (mois)",
            [1, 3, 6, 12],
            index=3,
        )

    if strategy == "Momentum dynamique":

        lambda_value = st.sidebar.slider(
            "Sensibilité Momentum — λ",
            min_value=0.0,
            max_value=2.0,
            value=0.5,
            step=0.05,
        )

    if strategy == "Momentum classique":

        top_n = st.sidebar.slider(
            "Nombre d'ETF sélectionnés",
            min_value=1,
            max_value=10,
            value=5,
        )

    frequency = st.sidebar.selectbox(
        "Rebalancement",
        ["Mensuel", "Trimestriel", "Semestriel"],
    )

    # --------------------------------------------------------
    # CALCUL DES POIDS
    # --------------------------------------------------------

    try:

        data = load_etf_data()

        weights = calculate_allocations(
            data,
            strategy,
            lookback,
            lambda_value,
            top_n,
            frequency,
        )

    except (OSError, ValueError, KeyError) as error:

        st.error(f"Impossible de calculer les allocations : {error}")
        return

    if weights.empty:

        st.warning("Aucune allocation disponible.")
        return

    # Sélection d'une date réelle de rebalancement.
    selected_date = st.sidebar.selectbox(
        "Date d'allocation",
        weights["Date"].tolist(),
        index=len(weights) - 1,
        format_func=lambda date: date.strftime("%d/%m/%Y"),
    )

    current_weights = (
        weights.set_index("Date")
        .loc[selected_date, TICKERS]
        .astype(float)
    )

    allocation = pd.DataFrame({
        "Ticker": TICKERS,
        "Pays": [
            INVESTMENT_UNIVERSE[ticker]["country"]
            for ticker in TICKERS
        ],
        "Code pays": [
            ETF_COUNTRY_LABELS[ticker]
            for ticker in TICKERS
        ],
        "Pondération": current_weights.values,
    })

    allocation = allocation.sort_values(
        "Pondération",
        ascending=False,
    )

    allocation["Weight (%)"] = allocation["Pondération"] * 100

    # --------------------------------------------------------
    # INDICATEURS CLÉS
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-label">01 — Allocation overview</div>',
        unsafe_allow_html=True,
    )

    active_etfs = int((current_weights > 0).sum())

    max_weight = current_weights.max()

    effective_etfs = 1 / (current_weights ** 2).sum()

    top_three = current_weights.nlargest(3).sum()

    kpis = [
        ("ETF sélectionnés", f"{active_etfs}/10"),
        ("Pondération maximale", f"{max_weight:.2%}"),
        ("Nombre effectif d'ETF", f"{effective_etfs:.2f}"),
        ("Poids des 3 premiers ETF", f"{top_three:.2%}"),
    ]

    cols = st.columns(4)

    for col, (label, value) in zip(cols, kpis):

        with col:

            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">{label}</div>
                    <div class="kpi-value">{value}</div>
                    <div class="kpi-caption">
                        {selected_date:%d/%m/%Y}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)

    # --------------------------------------------------------
    # RÉPARTITION GÉOGRAPHIQUE
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-label">02 — Geographic exposure</div>',
        unsafe_allow_html=True,
    )

    st.subheader("Répartition du portefeuille")

    col1, col2 = st.columns(2)

    with col1:

        fig = px.pie(
            allocation.loc[allocation["Pondération"] > 0],
            names="Pays",
            values="Pondération",
            color="Ticker",
            color_discrete_map=COLOR_MAP,
            hole=0.65,
        )

        fig.update_traces(
            textposition="inside",
            textinfo="percent",
        )

        fig.add_annotation(
            text=f"{active_etfs}/10<br>ETF",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=22, color="#F8FAFC"),
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True,
            theme=None,
        )

    with col2:

        fig = px.bar(
            allocation.sort_values("Pondération"),
            x="Weight (%)",
            y="Pays",
            color="Ticker",
            color_discrete_map=COLOR_MAP,
            orientation="h",
            text_auto=".1f",
        )

        fig.update_layout(showlegend=False)

        fig.update_xaxes(
            title="Pondération (%)",
            ticksuffix=" %",
        )

        fig.update_yaxes(title=None)

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True,
            theme=None,
        )

    # --------------------------------------------------------
    # HISTORIQUE DES ALLOCATIONS
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-label">03 — Historical allocation</div>',
        unsafe_allow_html=True,
    )

    st.subheader("Évolution historique des pondérations")

    fig = go.Figure()

    for ticker in TICKERS:

        fig.add_trace(
            go.Scatter(
                x=weights["Date"],
                y=weights[ticker] * 100,
                name=ETF_COUNTRY_LABELS[ticker],
                mode="lines",
                stackgroup="one",
                line=dict(
                    color=COLOR_MAP[ticker],
                    width=0.5,
                    shape="hv",
                ),
                hovertemplate=(
                    "%{fullData.name} : %{y:.2f}%"
                    "<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        hovermode="x unified",
        yaxis=dict(
            title="Pondération",
            ticksuffix="%",
            range=[0, 100],
        ),
    )

    st.plotly_chart(
        style_chart(fig, height=470),
        use_container_width=True,
        theme=None,
    )

    st.caption(
        "Les graphiques représentent les poids cibles aux dates "
        "de rebalancement, et non les poids réels après variation "
        "des prix entre deux rebalancements."
    )

    # --------------------------------------------------------
    # TABLEAU DÉTAILLÉ
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-label">04 — ETF breakdown</div>',
        unsafe_allow_html=True,
    )

    st.subheader("Détail des allocations par ETF")

    table = allocation[
        ["Ticker", "Pays", "Code pays", "Pondération"]
    ]

    st.dataframe(
        table.style
        .format({"Pondération": "{:.2%}"})
        .bar(
            subset=["Pondération"],
            color="#8B5CF6",
            vmin=0,
            vmax=1,
        ),
        use_container_width=True,
        hide_index=True,
    )

    # Export des allocations.
    st.download_button(
        label="Télécharger les allocations historiques",
        data=weights.to_csv(index=False).encode("utf-8"),
        file_name="portfolio_allocations.csv",
        mime="text/csv",
    )

    # --------------------------------------------------------
    # MÉTHODOLOGIE
    # --------------------------------------------------------

    with st.expander("ⓘ Méthodologie des allocations"):

        st.write(
            "Les allocations sont calculées à partir des prix "
            "historiques ajustés des dix ETF européens."
        )

        st.write(
            "Les stratégies respectent une contrainte long-only "
            "et les poids cibles totalisent 100 %."
        )

        st.write(
            "Le nombre effectif d'ETF correspond à l'inverse "
            "de la somme des pondérations au carré."
        )

        st.write(
            "Les performances et les coûts de transaction "
            "seront calculés séparément par le backtesting."
        )
