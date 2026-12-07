
"""
Analyse comparative des stratégies d'investissement.

Comparaison des performances historiques, rendements annuels
et performances relatives au benchmark MSCI Europe.
"""

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from portfolio_allocation import (
    load_etf_data,
    style_chart,
)

from overview import (
    calculate_simulation,
    get_benchmark,
    STRATEGY_COLORS,
)

from src.backtest import run_benchmark
from src.metrics import calculate_metrics


# ============================================================
# PARAMÈTRES GÉNÉRAUX
# ============================================================

STRATEGIES = [
    "Equal Weight",
    "Momentum classique",
    "Momentum dynamique",
]

BENCHMARK = "MSCI Europe"


# ============================================================
# RÉCUPÉRATION DES SIMULATIONS
# ============================================================

def get_comparison_results(settings):

    data = load_etf_data()

    results = {}

    for strategy in STRATEGIES:

        results[strategy], _ = calculate_simulation(
            data,
            strategy,
            settings["lookback"],
            (
                settings["lambda_value"]
                if strategy == "Momentum dynamique"
                else 0
            ),
            (
                settings["top_n"]
                if strategy == "Momentum classique"
                else 10
            ),
            settings["frequency"],
            settings["start_date"],
            settings["end_date"],
            settings["initial_capital"],
            settings["fees_bps"],
        )

    results[BENCHMARK] = run_benchmark(
        get_benchmark(),
        results["Equal Weight"].index,
        initial_capital=settings["initial_capital"],
    )

    return results


# ============================================================
# RENDEMENTS ANNUELS
# ============================================================

def calculate_annual_returns(results):

    annual_returns = {}

    for strategy, result in results.items():

        returns = result["Return"]

        annual_returns[strategy] = (
            (1 + returns)
            .groupby(returns.index.year)
            .prod()
            - 1
        )

    annual_returns = pd.DataFrame(annual_returns)

    annual_returns.index.name = "Year"

    return annual_returns


# ============================================================
# PAGE STRATEGY COMPARISON
# ============================================================

def render_strategy_comparison(settings):

    st.markdown(
        '<div class="header-label">'
        'PORTFOLIO ANALYTICS</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="main-title">'
        'Strategy Comparison</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="subtitle">'
        'Relative performance · Annual returns '
        '· Benchmark analysis</div>',
        unsafe_allow_html=True,
    )

    # --------------------------------------------------------
    # SIMULATIONS
    # --------------------------------------------------------

    try:

        with st.spinner("Analyse comparative des stratégies..."):

            results = get_comparison_results(settings)

            metrics = {
                strategy: calculate_metrics(
                    result,
                    initial_capital=settings["initial_capital"],
                    benchmark_returns=results[BENCHMARK]["Return"],
                )
                for strategy, result in results.items()
            }

    except (OSError, ValueError, KeyError) as error:

        st.error(f"Impossible de comparer les stratégies : {error}")
        return

    annual_returns = calculate_annual_returns(results)

    first_date = results[BENCHMARK].index.min()
    last_date = results[BENCHMARK].index.max()

    st.caption(
        f"Période effective : {first_date:%d/%m/%Y} "
        f"— {last_date:%d/%m/%Y} | "
        f"Rebalancement : {settings['frequency']} | "
        f"Frais : {settings['fees_bps']} bps"
    )

    # --------------------------------------------------------
    # FILTRE DES STRATÉGIES
    # --------------------------------------------------------

    selected = st.multiselect(
        "Stratégies à comparer",
        options=list(results.keys()),
        default=list(results.keys()),
        key="comparison_selection",
    )

    if not selected:

        st.info("Sélectionne au moins une stratégie.")
        return

    # --------------------------------------------------------
    # 01 — PERFORMANCE ANNUALISÉE
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-label">'
        '01 — Annualized performance</div>',
        unsafe_allow_html=True,
    )

    st.subheader("Rendements annualisés")

    annualized = [
        metrics[strategy]["Annualized return"] * 100
        for strategy in selected
    ]

    fig = go.Figure(
        go.Bar(
            x=annualized,
            y=selected,
            orientation="h",
            marker_color=[
                STRATEGY_COLORS[strategy]
                for strategy in selected
            ],
            text=[
                f"{value:.2f}%"
                for value in annualized
            ],
            textposition="auto",
            hovertemplate="%{y} : %{x:.2f}%<extra></extra>",
        )
    )

    fig.update_xaxes(
        title="Rendement annualisé",
        ticksuffix="%",
    )

    fig.update_yaxes(autorange="reversed")

    fig.add_vline(
        x=0,
        line_color="#CBD5E1",
        line_width=1,
    )

    st.plotly_chart(
        style_chart(fig, height=350),
        use_container_width=True,
        theme=None,
    )

    # --------------------------------------------------------
    # 02 — RENDEMENTS PAR ANNÉE
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-label">'
        '02 — Calendar year returns</div>',
        unsafe_allow_html=True,
    )

    st.subheader("Performance par année civile")

    fig = go.Figure()

    for strategy in selected:

        fig.add_trace(
            go.Bar(
                x=annual_returns.index.astype(str),
                y=annual_returns[strategy] * 100,
                name=strategy,
                marker_color=STRATEGY_COLORS[strategy],
                hovertemplate=(
                    "%{fullData.name}<br>"
                    "%{x} : %{y:.2f}%"
                    "<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        barmode="group",
        hovermode="x unified",
    )

    fig.update_yaxes(
        title="Rendement annuel",
        ticksuffix="%",
    )

    st.plotly_chart(
        style_chart(fig, height=480),
        use_container_width=True,
        theme=None,
    )

    st.caption(
        "Les première et dernière années peuvent être "
        "partielles selon les dates sélectionnées. "
        "Les frais du premier investissement sont inclus."
    )

    # --------------------------------------------------------
    # 03 — HEATMAP
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-label">'
        '03 — Performance heatmap</div>',
        unsafe_allow_html=True,
    )

    st.subheader("Cartographie des performances annuelles")

    heatmap = annual_returns[selected] * 100

    limit = max(
        float(np.nanmax(np.abs(heatmap.to_numpy()))),
        1.0,
    )

    fig = go.Figure(
        go.Heatmap(
            z=heatmap.to_numpy(),
            x=heatmap.columns.tolist(),
            y=heatmap.index.astype(str).tolist(),
            zmin=-limit,
            zmax=limit,
            colorscale=[
                [0.0, "#475569"],
                [0.25, "#384050"],
                [0.5, "#211831"],
                [0.75, "#8B5CF6"],
                [1.0, "#EC4899"],
            ],
            texttemplate="%{z:.1f}%",
            textfont=dict(
                color="#FFFFFF",
                size=12,
            ),
            xgap=3,
            ygap=3,
            colorbar=dict(
                title="Return",
                ticksuffix="%",
            ),
            hovertemplate=(
                "%{x}<br>"
                "%{y} : %{z:.2f}%"
                "<extra></extra>"
            ),
        )
    )

    fig.update_yaxes(
        autorange="reversed",
        title=None,
    )

    fig.update_xaxes(
        side="top",
        title=None,
    )

    st.plotly_chart(
        style_chart(
            fig,
            height=max(350, len(heatmap) * 28 + 100),
        ),
        use_container_width=True,
        theme=None,
    )

    st.caption(
        "Gris : rendements négatifs. "
        "Violet et rose : rendements positifs. "
        "La couleur centrale correspond à 0 %."
    )

    # --------------------------------------------------------
    # 04 — PERFORMANCE RELATIVE
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-label">'
        '04 — Relative performance</div>',
        unsafe_allow_html=True,
    )

    st.subheader("Performance relative au MSCI Europe")

    fig = go.Figure()

    benchmark_value = results[BENCHMARK]["Portfolio_Value"]

    relative_strategies = [
        strategy
        for strategy in selected
        if strategy != BENCHMARK
    ]

    for strategy in relative_strategies:

        portfolio_value = results[strategy]["Portfolio_Value"]

        relative = (
            portfolio_value / benchmark_value - 1
        ) * 100

        fig.add_trace(
            go.Scatter(
                x=relative.index,
                y=relative,
                name=strategy,
                mode="lines",
                line=dict(
                    color=STRATEGY_COLORS[strategy],
                    width=2.5,
                ),
                hovertemplate=(
                    "%{fullData.name}<br>"
                    "%{x|%d/%m/%Y}<br>"
                    "%{y:.2f}%"
                    "<extra></extra>"
                ),
            )
        )

    fig.add_hline(
        y=0,
        line_dash="dash",
        line_color="#CBD5E1",
        annotation_text="MSCI Europe",
    )

    fig.update_layout(hovermode="x unified")

    fig.update_yaxes(
        title="Performance relative",
        ticksuffix="%",
    )

    st.plotly_chart(
        style_chart(fig, height=470),
        use_container_width=True,
        theme=None,
    )

    st.caption(
        "Une valeur positive indique que le portefeuille "
        "possède une valeur cumulée supérieure au benchmark. "
        "Une valeur négative indique une sous-performance."
    )

    # --------------------------------------------------------
    # 05 — FRÉQUENCE DE SURPERFORMANCE
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-label">'
        '05 — Benchmark outperformance</div>',
        unsafe_allow_html=True,
    )

    st.subheader("Fréquence de surperformance")

    st.caption(
        "Proportion des années observées pendant lesquelles "
        "la stratégie a strictement dépassé le MSCI Europe. "
        "Les années partielles sont incluses."
    )

    if relative_strategies:

        cols = st.columns(len(relative_strategies))

        for col, strategy in zip(cols, relative_strategies):

            outperform = (
                annual_returns[strategy]
                > annual_returns[BENCHMARK]
            )

            wins = int(outperform.sum())

            total = len(outperform)

            win_rate = wins / total

            with col:

                st.markdown(
                    f"""
                    <div class="kpi-card">
                        <div class="kpi-label">
                            {strategy}
                        </div>
                        <div class="kpi-value">
                            {win_rate:.1%}
                        </div>
                        <div class="kpi-caption">
                            {wins} / {total} années observées
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    else:

        st.info(
            "Sélectionne une stratégie ETF pour "
            "mesurer sa surperformance."
        )

    # --------------------------------------------------------
    # 06 — EXPORT
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-label">'
        '06 — Detailed results</div>',
        unsafe_allow_html=True,
    )

    st.subheader("Tableau des rendements annuels")

    st.dataframe(
        annual_returns[selected].style
        .format("{:.2%}")
        .highlight_max(
            axis=1,
            color="#43265F",
        ),
        use_container_width=True,
    )

    st.download_button(
        label="Télécharger les rendements annuels",
        data=annual_returns[selected]
        .to_csv()
        .encode("utf-8"),
        file_name="annual_strategy_comparison.csv",
        mime="text/csv",
    )

    with st.expander("ⓘ Méthodologie et interprétation"):

        st.markdown(
            """
            - Les performances des ETF sont nettes des
              coûts de transaction sélectionnés.

            - Les rendements annuels sont obtenus par
              capitalisation des rendements successifs.

            - La performance relative correspond au
              ratio de la valeur du portefeuille sur
              la valeur du benchmark, diminué de 1.

            - Une année de surperformance est une année
              où le rendement de la stratégie dépasse
              strictement celui du MSCI Europe.

            - Les années partielles ne constituent pas
              des années civiles complètes.

            - Les résultats historiques sont exploratoires
              et ne garantissent pas les performances futures.
            """
        )
