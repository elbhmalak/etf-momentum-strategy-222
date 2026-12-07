
"""
Page de synthèse des performances historiques.
Les résultats sont recalculés selon les paramètres utilisateur.
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from portfolio_allocation import (
    load_etf_data,
    calculate_allocations,
    style_chart,
)

from src.backtest import run_backtest, run_benchmark
from src.benchmark_data import load_benchmark_data
from src.metrics import calculate_metrics


STRATEGY_COLORS = {
    "Equal Weight": "#22D3EE",
    "Momentum classique": "#8B5CF6",
    "Momentum dynamique": "#EC4899",
    "MSCI Europe": "#CBD5E1",
}


# ============================================================
# CALCUL DES PERFORMANCES
# ============================================================

@st.cache_data(show_spinner=False)
def calculate_simulation(
    data,
    strategy,
    lookback,
    lambda_value,
    top_n,
    frequency,
    start_date,
    end_date,
    initial_capital,
    fees_bps,
):

    weights = calculate_allocations(
        data,
        strategy,
        lookback,
        lambda_value,
        top_n,
        frequency,
    )

    return run_backtest(
        data,
        weights,
        start_date=start_date,
        end_date=end_date,
        initial_capital=initial_capital,
        transaction_cost_bps=fees_bps,
    )


@st.cache_data
def get_benchmark():

    return load_benchmark_data()


# ============================================================
# PAGE OVERVIEW
# ============================================================

def render_overview(settings):

    initial_capital = settings["initial_capital"]
    start_date = settings["start_date"]
    end_date = settings["end_date"]
    lookback = settings["lookback"]
    lambda_value = settings["lambda_value"]
    top_n = settings["top_n"]
    frequency = settings["frequency"]
    fees_bps = settings["fees_bps"]

    st.markdown(
        '<div class="header-label">'
        'PORTFOLIO ANALYTICS PLATFORM</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="main-title">'
        'ETF Momentum Strategy</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="subtitle">'
        'Historical backtesting · Strategy comparison '
        '· Portfolio analytics</div>',
        unsafe_allow_html=True,
    )

    st.markdown("<br>", unsafe_allow_html=True)

    # --------------------------------------------------------
    # DONNÉES ET BACKTESTING
    # --------------------------------------------------------

    try:

        with st.spinner("Calcul des performances historiques..."):

            data = load_etf_data()

            results = {}

            for strategy in [
                "Equal Weight",
                "Momentum classique",
                "Momentum dynamique",
            ]:

                results[strategy], _ = calculate_simulation(
                    data,
                    strategy,
                    lookback,
                    lambda_value if strategy == "Momentum dynamique" else 0,
                    top_n if strategy == "Momentum classique" else 10,
                    frequency,
                    start_date,
                    end_date,
                    initial_capital,
                    fees_bps,
                )

            benchmark = get_benchmark()

            results["MSCI Europe"] = run_benchmark(
                benchmark,
                results["Equal Weight"].index,
                initial_capital=initial_capital,
            )

            benchmark_returns = results["MSCI Europe"]["Return"]

            metrics = {
                strategy: calculate_metrics(
                    result,
                    initial_capital=initial_capital,
                    benchmark_returns=benchmark_returns,
                )
                for strategy, result in results.items()
            }

    except (OSError, ValueError, KeyError) as error:

        st.error(f"Impossible de réaliser la simulation : {error}")

        return

    # --------------------------------------------------------
    # INFORMATIONS SUR LA SIMULATION
    # --------------------------------------------------------

    first_date = results["Equal Weight"].index.min()
    last_date = results["Equal Weight"].index.max()

    st.markdown(
        f"""
        <div class="demo-banner">
            ✦ &nbsp; HISTORICAL BACKTEST &nbsp; | &nbsp;
            {first_date:%d/%m/%Y} — {last_date:%d/%m/%Y}
            &nbsp; | &nbsp; USD
            &nbsp; | &nbsp; {fees_bps} bps
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --------------------------------------------------------
    # KPI
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-label">'
        '01 — Performance overview</div>',
        unsafe_allow_html=True,
    )

    st.subheader("Vue d'ensemble")

    selected_strategy = st.selectbox(
        "Stratégie analysée",
        list(results.keys()),
        index=2,
        key="overview_strategy",
    )

    selected_metrics = metrics[selected_strategy]

    kpis = [
        (
            "Portfolio value",
            f"${selected_metrics['Final value']:,.0f}",
        ),
        (
            "Annualized return",
            f"{selected_metrics['Annualized return']:.2%}",
        ),
        (
            "Annualized volatility",
            f"{selected_metrics['Annualized volatility']:.2%}",
        ),
        (
            "Sharpe ratio",
            f"{selected_metrics['Sharpe ratio']:.2f}",
        ),
        (
            "Maximum drawdown",
            f"{selected_metrics['Maximum drawdown']:.2%}",
        ),
    ]

    cols = st.columns(5)

    for col, (label, value) in zip(cols, kpis):

        with col:

            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">{label}</div>
                    <div class="kpi-value">{value}</div>
                    <div class="kpi-caption">
                        {selected_strategy}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # --------------------------------------------------------
    # GRAPHIQUE DE PERFORMANCE
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-label">'
        '02 — Strategy performance</div>',
        unsafe_allow_html=True,
    )

    st.subheader("Performance comparative")

    st.caption(
        "Évolution historique en base 100, nette des coûts "
        "de transaction pour les stratégies ETF."
    )

    display_strategies = st.multiselect(
        "Stratégies à afficher",
        options=list(results.keys()),
        default=list(results.keys()),
    )

    fig = go.Figure()

    for strategy in display_strategies:

        result = results[strategy]

        fig.add_trace(
            go.Scatter(
                x=result.index,
                y=result["Base_100"],
                name=strategy,
                mode="lines",
                line=dict(
                    color=STRATEGY_COLORS[strategy],
                    width=2.7,
                    dash=(
                        "dash"
                        if strategy == "MSCI Europe"
                        else "solid"
                    ),
                ),
                hovertemplate=(
                    "<b>%{fullData.name}</b><br>"
                    "Date : %{x|%d/%m/%Y}<br>"
                    "Indice : %{y:.2f}"
                    "<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        hovermode="x unified",
        yaxis_title="Base 100",
    )

    st.plotly_chart(
        style_chart(fig, height=500),
        use_container_width=True,
        theme=None,
    )

    # --------------------------------------------------------
    # TABLEAU COMPARATIF
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-label">'
        '03 — Strategy breakdown</div>',
        unsafe_allow_html=True,
    )

    st.subheader("Comparaison des stratégies")

    comparison = pd.DataFrame(metrics).T

    comparison.index.name = "Strategy"

    comparison = comparison.reset_index()

    display_columns = [
        "Strategy",
        "Annualized return",
        "Annualized volatility",
        "Sharpe ratio",
        "Maximum drawdown",
        "Final value",
    ]

    table = comparison[display_columns]

    st.dataframe(
        table.style
        .format({
            "Annualized return": "{:.2%}",
            "Annualized volatility": "{:.2%}",
            "Sharpe ratio": "{:.2f}",
            "Maximum drawdown": "{:.2%}",
            "Final value": "${:,.0f}",
        }, na_rep="—")
        .highlight_max(
            subset=[
                "Annualized return",
                "Sharpe ratio",
                "Final value",
            ],
            color="#43265F",
        )
        .highlight_min(
            subset=["Annualized volatility"],
            color="#43265F",
        )
        .highlight_max(
            subset=["Maximum drawdown"],
            color="#43265F",
        ),
        use_container_width=True,
        hide_index=True,
    )

    # --------------------------------------------------------
    # COÛTS ET RISQUES
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-label">'
        '04 — Risk & implementation</div>',
        unsafe_allow_html=True,
    )

    st.subheader("Coûts et indicateurs complémentaires")

    additional_metrics = [
        (
            "Transaction costs",
            f"${selected_metrics['Total transaction costs']:,.0f}",
        ),
        (
            "Annualized turnover",
            f"{selected_metrics['Annualized turnover']:.2%}",
        ),
        (
            "Tracking error",
            f"{selected_metrics['Tracking error']:.2%}",
        ),
        (
            "Information ratio",
            f"{selected_metrics['Information ratio']:.2f}"
            if selected_strategy != "MSCI Europe"
            else "—",
        ),
    ]

    cols = st.columns(4)

    for col, (label, value) in zip(cols, additional_metrics):

        with col:

            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">{label}</div>
                    <div class="kpi-value">{value}</div>
                    <div class="kpi-caption">
                        {selected_strategy}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.caption(
        "Le MSCI Europe est un indice de référence : "
        "aucun coût d'exécution supplémentaire ne lui est appliqué."
    )

    # --------------------------------------------------------
    # EXPORT DES RÉSULTATS
    # --------------------------------------------------------

    st.download_button(
        label="Télécharger les indicateurs de performance",
        data=comparison.to_csv(index=False).encode("utf-8"),
        file_name="strategy_comparison.csv",
        mime="text/csv",
    )

    # --------------------------------------------------------
    # MÉTHODOLOGIE
    # --------------------------------------------------------

    with st.expander("ⓘ Sources et méthodologie"):

        st.markdown(
            """
            **Sources**

            - ETF : prix historiques ajustés, Yahoo Finance.
            - Benchmark : MSCI Europe Net Total Return USD,
              Bloomberg.

            **Hypothèses**

            - Portefeuille long-only, entièrement investi
              après déduction des frais.
            - Signaux calculés avant l'exécution des ordres.
            - Valorisation quotidienne.
            - Frais proportionnels aux montants achetés et vendus.
            - Ratio de Sharpe avec un taux sans risque de 0 %.
            - Absence de liquidation finale.

            **Limites**

            Les performances historiques ne garantissent pas
            les performances futures. Les coûts de transaction
            sont des hypothèses de simulation. La modification
            interactive des paramètres constitue une analyse
            exploratoire et non une validation hors échantillon.
            """
        )

