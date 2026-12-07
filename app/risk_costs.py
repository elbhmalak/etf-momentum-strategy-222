
"""
Analyse des risques et des coûts de transaction.

Étude du drawdown, de la volatilité, du turnover,
des frais et de la résistance aux crises financières.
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
    STRATEGY_COLORS,
)

from strategy_comparison import get_comparison_results

from src.metrics import (
    calculate_metrics,
    calculate_drawdown,
)


# ============================================================
# PARAMÈTRES GÉNÉRAUX
# ============================================================

BENCHMARK = "MSCI Europe"

STRESS_PERIODS = {
    "Crise financière mondiale": (
        "2007-10-01", "2009-03-31"
    ),
    "Crise des dettes souveraines": (
        "2011-07-01", "2012-07-31"
    ),
    "Crise du Covid-19": (
        "2020-02-19", "2020-03-23"
    ),
    "Inflation et hausse des taux": (
        "2022-01-01", "2022-12-31"
    ),
}


# ============================================================
# FONCTIONS D'AFFICHAGE
# ============================================================

def section_title(number, english, french):

    st.markdown(
        f'<div class="section-label">'
        f'{number} — {english}</div>',
        unsafe_allow_html=True,
    )

    st.subheader(french)


def show_kpis(kpis, caption):

    cols = st.columns(len(kpis))

    for col, (label, value) in zip(cols, kpis):

        with col:

            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">{label}</div>
                    <div class="kpi-value">{value}</div>
                    <div class="kpi-caption">
                        {caption}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def show_chart(fig, height=430):

    st.plotly_chart(
        style_chart(fig, height=height),
        use_container_width=True,
        theme=None,
    )


# ============================================================
# ANALYSE DE LA RÉCUPÉRATION
# ============================================================

def calculate_recovery(values, initial_capital):

    drawdown = calculate_drawdown(
        values,
        initial_capital,
    )

    trough_date = drawdown.idxmin()

    before_trough = values.loc[:trough_date]

    peak_value = max(
        initial_capital,
        before_trough.max(),
    )

    if drawdown.min() >= 0:

        return {
            "Peak date": values.index[0],
            "Trough date": values.index[0],
            "Recovery date": values.index[0],
            "Maximum drawdown": 0.0,
            "Recovery days": 0,
            "Status": "Aucun drawdown",
        }

    if before_trough.max() >= initial_capital:

        peak_date = before_trough.idxmax()

    else:

        peak_date = values.index[0]

    after_trough = values.loc[
        values.index > trough_date
    ]

    recovered = after_trough.loc[
        after_trough >= peak_value
    ]

    if recovered.empty:

        recovery_date = pd.NaT
        recovery_days = np.nan
        status = "Non récupéré"

    else:

        recovery_date = recovered.index[0]

        recovery_days = (
            recovery_date - trough_date
        ).days

        status = "Récupéré"

    return {
        "Peak date": peak_date,
        "Trough date": trough_date,
        "Recovery date": recovery_date,
        "Maximum drawdown": drawdown.min(),
        "Recovery days": recovery_days,
        "Status": status,
    }


# ============================================================
# PAGE RISK & TRANSACTION COSTS
# ============================================================

def render_risk_costs(settings):

    st.markdown(
        '<div class="header-label">'
        'PORTFOLIO RISK ANALYTICS</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="main-title">'
        'Risk & Transaction Costs</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="subtitle">'
        'Risk monitoring · Trading costs '
        '· Portfolio resilience</div>',
        unsafe_allow_html=True,
    )

    capital = settings["initial_capital"]

    # --------------------------------------------------------
    # RÉCUPÉRATION DES SIMULATIONS
    # --------------------------------------------------------

    try:

        with st.spinner("Analyse des risques et des coûts..."):

            results = get_comparison_results(settings)

            metrics = {
                strategy: calculate_metrics(
                    result,
                    initial_capital=capital,
                    benchmark_returns=results[BENCHMARK]["Return"],
                )
                for strategy, result in results.items()
            }

    except (OSError, ValueError, KeyError) as error:

        st.error(f"Impossible de réaliser l'analyse : {error}")
        return

    strategy = st.selectbox(
        "Stratégie analysée",
        [
            "Equal Weight",
            "Momentum classique",
            "Momentum dynamique",
        ],
        index=2,
        key="risk_strategy",
    )

    selected = results[strategy]
    selected_metrics = metrics[strategy]

    st.caption(
        f"Période effective : "
        f"{selected.index[0]:%d/%m/%Y} — "
        f"{selected.index[-1]:%d/%m/%Y} | "
        f"{settings['frequency']} | "
        f"{settings['fees_bps']} bps"
    )

    # --------------------------------------------------------
    # 01 — INDICATEURS DE RISQUE
    # --------------------------------------------------------

    section_title(
        "01",
        "Risk overview",
        "Synthèse des risques",
    )

    show_kpis(
        [
            (
                "Annualized volatility",
                f"{selected_metrics['Annualized volatility']:.2%}",
            ),
            (
                "Maximum drawdown",
                f"{selected_metrics['Maximum drawdown']:.2%}",
            ),
            (
                "Sharpe ratio",
                f"{selected_metrics['Sharpe ratio']:.2f}",
            ),
            (
                "Tracking error",
                f"{selected_metrics['Tracking error']:.2%}",
            ),
        ],
        strategy,
    )

    # --------------------------------------------------------
    # 02 — DRAWDOWN HISTORIQUE
    # --------------------------------------------------------

    section_title(
        "02",
        "Historical drawdown",
        "Évolution du drawdown",
    )

    fig = go.Figure()

    for name in [strategy, BENCHMARK]:

        drawdown = calculate_drawdown(
            results[name]["Portfolio_Value"],
            capital,
        )

        fig.add_trace(
            go.Scatter(
                x=drawdown.index,
                y=drawdown * 100,
                name=name,
                mode="lines",
                line=dict(
                    color=STRATEGY_COLORS[name],
                    width=2,
                ),
                fill=(
                    "tozeroy"
                    if name == strategy
                    else None
                ),
                fillcolor="rgba(139,92,246,0.15)",
                hovertemplate=(
                    "%{fullData.name}<br>"
                    "%{x|%d/%m/%Y}<br>"
                    "Drawdown : %{y:.2f}%"
                    "<extra></extra>"
                ),
            )
        )

    fig.update_layout(hovermode="x unified")

    fig.update_yaxes(
        title="Drawdown",
        ticksuffix="%",
    )

    show_chart(fig, height=450)

    st.caption(
        "Le drawdown mesure la perte relative du portefeuille "
        "par rapport à son précédent sommet historique."
    )

    # --------------------------------------------------------
    # 03 — VOLATILITÉ GLISSANTE
    # --------------------------------------------------------

    section_title(
        "03",
        "Rolling volatility",
        "Évolution de la volatilité",
    )

    window = st.selectbox(
        "Fenêtre de calcul",
        [21, 63, 126, 252],
        index=1,
        format_func=lambda value: f"{value} séances",
        key="rolling_vol_window",
    )

    fig = go.Figure()

    for name in [strategy, BENCHMARK]:

        returns = results[name]["Return"].iloc[1:]

        rolling_vol = (
            returns.rolling(window).std()
            * np.sqrt(252)
            * 100
        )

        fig.add_trace(
            go.Scatter(
                x=rolling_vol.index,
                y=rolling_vol,
                name=name,
                mode="lines",
                line=dict(
                    color=STRATEGY_COLORS[name],
                    width=2,
                ),
            )
        )

    fig.update_layout(hovermode="x unified")

    fig.update_yaxes(
        title="Volatilité annualisée",
        ticksuffix="%",
        rangemode="tozero",
    )

    if len(selected) <= window:

        st.info(
            "La période sélectionnée est trop courte "
            "pour cette fenêtre de volatilité."
        )

    else:

        show_chart(fig)

    st.caption(
        "La volatilité glissante permet d'identifier "
        "les périodes de forte incertitude sur les marchés."
    )

    # --------------------------------------------------------
    # 04 — COMPARAISON RENDEMENT-RISQUE
    # --------------------------------------------------------

    section_title(
        "04",
        "Risk-return profile",
        "Comparaison rendement-risque",
    )

    fig = go.Figure()

    for name, indicators in metrics.items():

        fig.add_trace(
            go.Scatter(
                x=[
                    indicators["Annualized volatility"]
                    * 100
                ],
                y=[
                    indicators["Annualized return"]
                    * 100
                ],
                name=name,
                mode="markers",
                marker=dict(
                    size=19,
                    color=STRATEGY_COLORS[name],
                    line=dict(
                        color="#F8FAFC",
                        width=1,
                    ),
                ),
                hovertemplate=(
                    "%{fullData.name}<br>"
                    "Volatilité : %{x:.2f}%<br>"
                    "Rendement : %{y:.2f}%"
                    "<extra></extra>"
                ),
            )
        )

    fig.update_xaxes(
        title="Volatilité annualisée",
        ticksuffix="%",
    )

    fig.update_yaxes(
        title="Rendement annualisé",
        ticksuffix="%",
    )

    show_chart(fig)

    st.caption(
        "Plus un point est situé à gauche, plus sa "
        "volatilité est faible. Plus il est situé en haut, "
        "plus son rendement historique est élevé."
    )

    # --------------------------------------------------------
    # 05 — FRAIS DE TRANSACTION
    # --------------------------------------------------------

    section_title(
        "05",
        "Transaction costs",
        "Impact des frais de transaction",
    )

    try:

        gross, _ = calculate_simulation(
            load_etf_data(),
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
            capital,
            0,
        )

    except (OSError, ValueError, KeyError) as error:

        st.error(
            f"Simulation sans frais indisponible : {error}"
        )

        return

    gross_final = gross["Portfolio_Value"].iloc[-1]

    net_final = selected["Portfolio_Value"].iloc[-1]

    total_fees = selected["Transaction_Cost"].sum()

    cost_drag = gross_final - net_final

    show_kpis(
        [
            ("Gross value", f"${gross_final:,.0f}"),
            ("Net value", f"${net_final:,.0f}"),
            ("Direct costs", f"${total_fees:,.0f}"),
            ("Final wealth impact", f"${cost_drag:,.0f}"),
        ],
        strategy,
    )

    st.markdown("<br>", unsafe_allow_html=True)

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=gross.index,
            y=gross["Portfolio_Value"],
            name="Sans frais de transaction",
            mode="lines",
            line=dict(
                color="#22D3EE",
                width=2.5,
            ),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=selected.index,
            y=selected["Portfolio_Value"],
            name="Avec frais de transaction",
            mode="lines",
            line=dict(
                color="#EC4899",
                width=2.5,
            ),
            fill="tonexty",
            fillcolor="rgba(192,132,252,0.15)",
        )
    )

    fig.update_layout(hovermode="x unified")

    fig.update_yaxes(
        title="Valeur du portefeuille",
        tickprefix="$",
    )

    show_chart(fig, height=460)

    st.caption(
        "La différence entre le capital final sans frais "
        "et le capital final avec frais tient compte des "
        "coûts directement payés et de leur effet sur "
        "la capitalisation."
    )

    # Frais cumulés.

    st.subheader("Frais de transaction cumulés")

    fig = go.Figure()

    for name in results:

        if name == BENCHMARK:
            continue

        fig.add_trace(
            go.Scatter(
                x=results[name].index,
                y=results[name]["Cumulative_Cost"],
                name=name,
                mode="lines",
                line=dict(
                    color=STRATEGY_COLORS[name],
                    width=2.5,
                ),
            )
        )

    fig.update_layout(hovermode="x unified")

    fig.update_yaxes(
        title="Frais cumulés",
        tickprefix="$",
    )

    show_chart(fig)

    # --------------------------------------------------------
    # 06 — TURNOVER
    # --------------------------------------------------------

    section_title(
        "06",
        "Portfolio turnover",
        "Rotation du portefeuille",
    )

    annual_turnover = {}

    for name in results:

        if name == BENCHMARK:
            continue

        turnover = results[name]["Turnover"]

        annual_turnover[name] = (
            turnover.groupby(
                turnover.index.year
            ).sum()
        )

    annual_turnover = pd.DataFrame(annual_turnover)

    show_kpis(
        [
            (
                "Annualized turnover",
                f"{selected_metrics['Annualized turnover']:.2%}",
            ),
            (
                "Total traded amount",
                f"${selected['Traded_Amount'].sum():,.0f}",
            ),
            (
                "Rebalancing operations",
                f"{int(selected['Rebalanced'].sum()) - 1}",
            ),
        ],
        strategy,
    )

    fig = go.Figure()

    for name in annual_turnover.columns:

        fig.add_trace(
            go.Bar(
                x=annual_turnover.index.astype(str),
                y=annual_turnover[name] * 100,
                name=name,
                marker_color=STRATEGY_COLORS[name],
            )
        )

    fig.update_layout(
        barmode="group",
        hovermode="x unified",
    )

    fig.update_yaxes(
        title="Turnover par année",
        ticksuffix="%",
    )

    show_chart(fig, height=450)

    st.caption(
        "Le turnover correspond à la moitié du montant "
        "total acheté et vendu, rapportée à la valeur "
        "du portefeuille avant rebalancement. "
        "L'investissement initial est exclu du turnover. "
        "Les années partielles ne sont pas annualisées "
        "dans ce graphique."
    )

    st.subheader("Turnover à chaque rebalancement")

    operations = selected.loc[
        selected["Rebalanced"]
    ].iloc[1:]

    fig = go.Figure(
        go.Bar(
            x=operations.index,
            y=operations["Turnover"] * 100,
            marker_color="#C084FC",
            hovertemplate=(
                "%{x|%d/%m/%Y}<br>"
                "Turnover : %{y:.2f}%"
                "<extra></extra>"
            ),
        )
    )

    fig.update_yaxes(
        title="Turnover",
        ticksuffix="%",
    )

    show_chart(fig, height=350)

    # --------------------------------------------------------
    # 07 — PÉRIODES DE CRISE
    # --------------------------------------------------------

    section_title(
        "07",
        "Stress periods",
        "Comportement pendant les crises",
    )

    stress_records = []

    for crisis, (start, end) in STRESS_PERIODS.items():

        start = pd.Timestamp(start)
        end = pd.Timestamp(end)

        effective_start = max(
            start,
            selected.index[0],
        )

        effective_end = min(
            end,
            selected.index[-1],
        )

        if effective_start >= effective_end:

            continue

        common_dates = selected.loc[
            effective_start:effective_end
        ].index

        if len(common_dates) < 2:

            continue

        record = {
            "Période": crisis,
            "Début": common_dates[0].strftime("%d/%m/%Y"),
            "Fin": common_dates[-1].strftime("%d/%m/%Y"),
        }

        for name, result in results.items():

            returns = result.loc[
                common_dates, "Return"
            ]

            record[name] = (
                (1 + returns).prod() - 1
            )

        stress_records.append(record)

    if stress_records:

        stress_table = pd.DataFrame(stress_records)

        fig = go.Figure()

        for name in results:

            fig.add_trace(
                go.Bar(
                    x=stress_table["Période"],
                    y=stress_table[name] * 100,
                    name=name,
                    marker_color=STRATEGY_COLORS[name],
                )
            )

        fig.update_layout(barmode="group")

        fig.update_yaxes(
            title="Rendement sur la période",
            ticksuffix="%",
        )

        show_chart(fig, height=440)

        st.dataframe(
            stress_table.style.format({
                name: "{:.2%}"
                for name in results
            }),
            use_container_width=True,
            hide_index=True,
        )

        st.caption(
            "Les fenêtres de crise sont définies à titre "
            "illustratif. Seules les dates comprises "
            "dans la période de simulation sont utilisées."
        )

    else:

        st.info(
            "Aucune des périodes de crise prédéfinies "
            "n'est comprise dans la simulation actuelle."
        )

    # --------------------------------------------------------
    # 08 — DURÉE DE RÉCUPÉRATION
    # --------------------------------------------------------

    section_title(
        "08",
        "Recovery analysis",
        "Récupération après le drawdown maximal",
    )

    recovery_records = []

    for name, result in results.items():

        recovery_records.append({
            "Strategy": name,
            **calculate_recovery(
                result["Portfolio_Value"],
                capital,
            ),
        })

    recovery_table = pd.DataFrame(recovery_records)

    st.dataframe(
        recovery_table.style.format(
            {
                "Maximum drawdown": "{:.2%}",
                "Recovery days": "{:.0f}",
                "Peak date": "{:%d/%m/%Y}",
                "Trough date": "{:%d/%m/%Y}",
                "Recovery date": "{:%d/%m/%Y}",
            },
            na_rep="—",
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "La durée de récupération est mesurée en jours "
        "calendaires, entre le point le plus bas du "
        "drawdown maximal et le retour au sommet précédent. "
        "Une stratégie non récupérée n'a pas retrouvé "
        "ce sommet avant la fin de la simulation."
    )

    # --------------------------------------------------------
    # EXPORT
    # --------------------------------------------------------

    export = pd.DataFrame(metrics).T

    export.index.name = "Strategy"

    st.download_button(
        label="Télécharger les indicateurs de risque",
        data=export.to_csv().encode("utf-8"),
        file_name="risk_and_costs_metrics.csv",
        mime="text/csv",
    )

    st.download_button(
        label="Télécharger les frais et le turnover quotidiens",
        data=selected[
            [
                "Portfolio_Value",
                "Turnover",
                "Transaction_Cost",
                "Cumulative_Cost",
                "Traded_Amount",
                "Rebalanced",
            ]
        ].to_csv().encode("utf-8"),
        file_name="daily_transaction_costs.csv",
        mime="text/csv",
    )

    # --------------------------------------------------------
    # MÉTHODOLOGIE
    # --------------------------------------------------------

    with st.expander("ⓘ Méthodologie et limites"):

        st.markdown(
            """
            **Risques**

            - Volatilité annualisée sur 252 séances.
            - Drawdown mesuré depuis le sommet historique.
            - Ratio de Sharpe avec un taux sans risque de 0 %.
            - Tracking error calculée relativement au MSCI Europe.

            **Coûts**

            - Frais proportionnels aux montants achetés et vendus.
            - Frais du premier investissement inclus.
            - Aucune liquidation finale simulée.
            - Frais internes des ETF déjà reflétés dans
              les prix historiques.

            **Limites**

            Les frais simulés ne reproduisent pas
            nécessairement l'ensemble des coûts réels
            d'exécution, notamment le slippage et
            l'impact de marché.

            Les performances historiques ne garantissent
            pas les performances futures.
            """
        )
