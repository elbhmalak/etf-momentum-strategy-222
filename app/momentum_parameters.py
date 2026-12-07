
"""
Analyse de sensibilité des paramètres Momentum.

Étude de l'influence du coefficient lambda, des horizons
Momentum et des fréquences de rebalancement.
"""

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from portfolio_allocation import (
    load_etf_data,
    style_chart,
)

from overview import calculate_simulation
from src.metrics import calculate_metrics


# ============================================================
# PARAMÈTRES DE L'ANALYSE
# ============================================================

LAMBDA_VALUES = [
    0.0, 0.25, 0.5, 0.75, 1.0,
    1.25, 1.5, 1.75, 2.0,
]

MOMENTUM_WINDOWS = [1, 3, 6, 12]

FREQUENCIES = [
    "Mensuel",
    "Trimestriel",
    "Semestriel",
]

METRIC_OPTIONS = {
    "Rendement annualisé": "Annualized return",
    "Volatilité annualisée": "Annualized volatility",
    "Ratio de Sharpe": "Sharpe ratio",
    "Maximum drawdown": "Maximum drawdown",
    "Turnover annualisé": "Annualized turnover",
    "Frais de transaction": "Total transaction costs",
    "Nombre effectif d'ETF": "Effective ETFs",
}

PERCENT_METRICS = [
    "Annualized return",
    "Annualized volatility",
    "Maximum drawdown",
    "Annualized turnover",
]

COLORSCALE = [
    [0.0, "#302447"],
    [0.25, "#51347D"],
    [0.5, "#8B5CF6"],
    [0.75, "#C084FC"],
    [1.0, "#EC4899"],
]


# ============================================================
# SIMULATION D'UNE CONFIGURATION
# ============================================================

def evaluate_configuration(
    data,
    settings,
    lookback,
    lambda_value,
    frequency,
):

    results, allocations = calculate_simulation(
        data,
        "Momentum dynamique",
        lookback,
        lambda_value,
        10,
        frequency,
        settings["start_date"],
        settings["end_date"],
        settings["initial_capital"],
        settings["fees_bps"],
    )

    metrics = calculate_metrics(
        results,
        initial_capital=settings["initial_capital"],
    )

    # Nombre effectif d'ETF détenus quotidiennement.
    effective_etfs = (
        1 / allocations.pow(2).sum(axis=1)
    )

    return {
        "Lambda": lambda_value,
        "Lookback": lookback,
        "Frequency": frequency,
        **metrics,
        "Effective ETFs": effective_etfs.mean(),
        "Average maximum weight": (
            allocations.max(axis=1).mean()
        ),
    }


# ============================================================
# ANALYSE DE SENSIBILITÉ
# ============================================================

def run_sensitivity_analysis(settings):

    data = load_etf_data()

    records = []

    # Inclure également le lambda actuellement sélectionné.
    lambda_values = sorted(
        set(
            LAMBDA_VALUES
            + [round(settings["lambda_value"], 4)]
        )
    )

    configurations = [
        (
            lookback,
            lambda_value,
            settings["frequency"],
        )
        for lookback in MOMENTUM_WINDOWS
        for lambda_value in lambda_values
    ]

    # Comparaison des fréquences à paramètres constants.
    configurations += [
        (
            settings["lookback"],
            settings["lambda_value"],
            frequency,
        )
        for frequency in FREQUENCIES
    ]

    # Supprimer les configurations dupliquées.
    configurations = list(
        dict.fromkeys(configurations)
    )

    progress = st.progress(
        0.0,
        text="Initialisation des simulations...",
    )

    total = len(configurations)

    for i, configuration in enumerate(configurations):

        lookback, lambda_value, frequency = configuration

        record = evaluate_configuration(
            data,
            settings,
            lookback,
            lambda_value,
            frequency,
        )

        records.append(record)

        progress.progress(
            (i + 1) / total,
            text=(
                f"Simulation {i + 1}/{total} — "
                f"λ = {lambda_value:.2f} | "
                f"{lookback} mois | {frequency}"
            ),
        )

    progress.empty()

    return pd.DataFrame(records)


# ============================================================
# FORMATAGE DES INDICATEURS
# ============================================================

def metric_values(series, metric):

    if metric in PERCENT_METRICS:

        return series * 100

    return series


def metric_suffix(metric):

    if metric in PERCENT_METRICS:

        return "%"

    if metric == "Total transaction costs":

        return " $"

    return ""


# ============================================================
# PAGE MOMENTUM & PARAMETERS
# ============================================================

def render_momentum_parameters(settings):

    st.markdown(
        '<div class="header-label">'
        'QUANTITATIVE RESEARCH</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="main-title">'
        'Momentum & Parameters</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="subtitle">'
        'Sensitivity analysis · Parameter exploration '
        '· Portfolio robustness</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        Cette analyse mesure l'influence des paramètres
        sur les performances historiques de la stratégie
        Momentum dynamique.
        """
    )

    # --------------------------------------------------------
    # CONFIGURATION ACTUELLE
    # --------------------------------------------------------

    cols = st.columns(4)

    configuration_kpis = [
        (
            "Current lambda",
            f"{settings['lambda_value']:.2f}",
        ),
        (
            "Momentum window",
            f"{settings['lookback']} M",
        ),
        (
            "Rebalancing",
            settings["frequency"],
        ),
        (
            "Transaction costs",
            f"{settings['fees_bps']} bps",
        ),
    ]

    for col, (label, value) in zip(
        cols, configuration_kpis
    ):

        with col:

            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">{label}</div>
                    <div class="kpi-value">{value}</div>
                    <div class="kpi-caption">
                        Current configuration
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.caption(
        f"Période : {settings['start_date']:%d/%m/%Y} "
        f"— {settings['end_date']:%d/%m/%Y}"
    )

    # Identifier les paramètres utilisés lors du calcul.
    signature = tuple(
        settings[key]
        for key in [
            "initial_capital",
            "start_date",
            "end_date",
            "lookback",
            "lambda_value",
            "frequency",
            "fees_bps",
        ]
    )

    st.markdown("<br>", unsafe_allow_html=True)

    if st.button(
        "✦ Run sensitivity analysis",
        type="primary",
        use_container_width=True,
    ):

        # Invalider les anciens résultats avant le calcul.
        st.session_state.pop(
            "sensitivity_results", None
        )

        st.session_state.pop(
            "sensitivity_signature", None
        )

        try:

            analysis = run_sensitivity_analysis(
                settings
            )

            st.session_state[
                "sensitivity_results"
            ] = analysis

            st.session_state[
                "sensitivity_signature"
            ] = signature

        except (OSError, ValueError, KeyError) as error:

            st.error(
                f"Impossible de réaliser l'analyse : "
                f"{error}"
            )

            return

    if "sensitivity_results" not in st.session_state:

        st.info(
            "Clique sur le bouton pour lancer "
            "les simulations."
        )

        return

    if (
        st.session_state.get("sensitivity_signature")
        != signature
    ):

        st.warning(
            "Les paramètres ont été modifiés. "
            "Relance l'analyse pour actualiser "
            "les résultats."
        )

        return

    analysis = st.session_state[
        "sensitivity_results"
    ].copy()

    st.caption(
        f"{len(analysis)} configurations simulées."
    )

    # Résultats à fréquence de rebalancement constante.
    grid = analysis.loc[
        analysis["Frequency"] == settings["frequency"]
    ].copy()

    lambda_analysis = grid.loc[
        grid["Lookback"] == settings["lookback"]
    ].sort_values("Lambda")

    # --------------------------------------------------------
    # 01 — SENSIBILITÉ À LAMBDA
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-label">'
        '01 — Lambda sensitivity</div>',
        unsafe_allow_html=True,
    )

    st.subheader("Influence du coefficient λ")

    selected_label = st.selectbox(
        "Indicateur à analyser",
        list(METRIC_OPTIONS.keys()),
        key="lambda_metric",
    )

    metric = METRIC_OPTIONS[selected_label]

    suffix = metric_suffix(metric)

    values = metric_values(
        lambda_analysis[metric],
        metric,
    )

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=lambda_analysis["Lambda"],
            y=values,
            mode="lines+markers",
            name=selected_label,
            line=dict(
                color="#C084FC",
                width=3,
            ),
            marker=dict(
                size=9,
                color="#EC4899",
            ),
            hovertemplate=(
                "λ = %{x:.2f}<br>"
                "%{y:.2f}" + suffix
                + "<extra></extra>"
            ),
        )
    )

    fig.add_vline(
        x=settings["lambda_value"],
        line_dash="dash",
        line_color="#22D3EE",
        annotation_text="λ sélectionné",
    )

    fig.update_xaxes(
        title="Coefficient λ",
        range=[-0.05, 2.05],
        dtick=0.25,
    )

    fig.update_yaxes(
        title=selected_label,
        ticksuffix=suffix,
    )

    st.plotly_chart(
        style_chart(fig, height=440),
        use_container_width=True,
        theme=None,
    )

    st.caption(
        "Lorsque λ = 0, les poids cibles correspondent "
        "à une allocation équipondérée. Une augmentation "
        "de λ renforce l'influence des scores Momentum."
    )

    # --------------------------------------------------------
    # 02 — HEATMAP DES PARAMÈTRES
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-label">'
        '02 — Parameter sensitivity heatmap</div>',
        unsafe_allow_html=True,
    )

    st.subheader("Sensibilité croisée : λ × Momentum")

    heatmap_label = st.selectbox(
        "Indicateur de la heatmap",
        list(METRIC_OPTIONS.keys()),
        index=2,
        key="heatmap_metric",
    )

    heatmap_metric = METRIC_OPTIONS[
        heatmap_label
    ]

    heatmap_suffix = metric_suffix(
        heatmap_metric
    )

    matrix = grid.pivot(
        index="Lookback",
        columns="Lambda",
        values=heatmap_metric,
    ).sort_index().sort_index(axis=1)

    matrix = metric_values(
        matrix,
        heatmap_metric,
    )

    fig = go.Figure(
        go.Heatmap(
            z=matrix.to_numpy(),
            x=[
                f"{value:g}"
                for value in matrix.columns
            ],
            y=[
                f"{value} mois"
                for value in matrix.index
            ],
            colorscale=COLORSCALE,
            texttemplate=(
                "%{z:.2f}" + heatmap_suffix
            ),
            textfont=dict(
                color="#FFFFFF",
                size=12,
            ),
            xgap=3,
            ygap=3,
            colorbar=dict(
                title=heatmap_label,
                ticksuffix=heatmap_suffix,
            ),
            hovertemplate=(
                "λ = %{x}<br>"
                "Momentum : %{y}<br>"
                "%{z:.2f}" + heatmap_suffix
                + "<extra></extra>"
            ),
        )
    )

    fig.update_xaxes(
        title="Coefficient λ",
        side="top",
        type="category",
    )

    fig.update_yaxes(
        title="Fenêtre Momentum",
        autorange="reversed",
    )

    st.plotly_chart(
        style_chart(fig, height=380),
        use_container_width=True,
        theme=None,
    )

    st.caption(
        "Les couleurs roses représentent les valeurs "
        "les plus élevées de l'indicateur, et non "
        "nécessairement les configurations préférables."
    )

    # --------------------------------------------------------
    # 03 — CONCENTRATION DU PORTEFEUILLE
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-label">'
        '03 — Portfolio concentration</div>',
        unsafe_allow_html=True,
    )

    st.subheader("Impact de λ sur la diversification")

    col1, col2 = st.columns(2)

    with col1:

        fig = go.Figure(
            go.Scatter(
                x=lambda_analysis["Lambda"],
                y=lambda_analysis["Effective ETFs"],
                mode="lines+markers",
                line=dict(
                    color="#C084FC",
                    width=3,
                ),
                marker=dict(size=8),
                fill="tozeroy",
                fillcolor="rgba(139,92,246,0.12)",
            )
        )

        fig.update_xaxes(title="Coefficient λ")

        fig.update_yaxes(
            title="Nombre effectif moyen d'ETF",
            range=[0, 10.5],
        )

        st.plotly_chart(
            style_chart(fig, height=360),
            use_container_width=True,
            theme=None,
        )

    with col2:

        fig = go.Figure(
            go.Scatter(
                x=lambda_analysis["Lambda"],
                y=(
                    lambda_analysis[
                        "Average maximum weight"
                    ] * 100
                ),
                mode="lines+markers",
                line=dict(
                    color="#EC4899",
                    width=3,
                ),
                marker=dict(size=8),
                fill="tozeroy",
                fillcolor="rgba(236,72,153,0.12)",
            )
        )

        fig.update_xaxes(title="Coefficient λ")

        fig.update_yaxes(
            title="Pondération maximale moyenne",
            ticksuffix="%",
            rangemode="tozero",
        )

        st.plotly_chart(
            style_chart(fig, height=360),
            use_container_width=True,
            theme=None,
        )

    st.caption(
        "Ces indicateurs sont calculés sur les poids "
        "réels quotidiens du portefeuille, y compris "
        "leur évolution entre deux rebalancements."
    )

    # --------------------------------------------------------
    # 04 — FRÉQUENCE DE REBALANCEMENT
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-label">'
        '04 — Rebalancing frequency</div>',
        unsafe_allow_html=True,
    )

    st.subheader(
        "Impact de la fréquence de rebalancement"
    )

    frequency_analysis = analysis.loc[
        np.isclose(
            analysis["Lambda"],
            settings["lambda_value"],
        )
        & (
            analysis["Lookback"]
            == settings["lookback"]
        )
    ].copy()

    frequency_analysis = (
        frequency_analysis
        .set_index("Frequency")
        .reindex(FREQUENCIES)
        .reset_index()
    )

    frequency_label = st.selectbox(
        "Indicateur de comparaison",
        list(METRIC_OPTIONS.keys()),
        key="frequency_metric",
    )

    frequency_metric = METRIC_OPTIONS[
        frequency_label
    ]

    frequency_suffix = metric_suffix(
        frequency_metric
    )

    values = metric_values(
        frequency_analysis[frequency_metric],
        frequency_metric,
    )

    fig = go.Figure(
        go.Bar(
            x=frequency_analysis["Frequency"],
            y=values,
            marker_color=[
                "#8B5CF6",
                "#EC4899",
                "#C084FC",
            ],
            text=[
                f"{value:.2f}{frequency_suffix}"
                for value in values
            ],
            textposition="auto",
        )
    )

    fig.update_yaxes(
        title=frequency_label,
        ticksuffix=frequency_suffix,
    )

    st.plotly_chart(
        style_chart(fig, height=400),
        use_container_width=True,
        theme=None,
    )

    st.caption(
        "Les fréquences sont comparées en conservant "
        "les mêmes valeurs de λ, d'horizon Momentum, "
        "de capital et de frais."
    )

    # --------------------------------------------------------
    # 05 — TABLEAU DÉTAILLÉ
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-label">'
        '05 — Detailed sensitivity results</div>',
        unsafe_allow_html=True,
    )

    st.subheader("Résultats des simulations")

    display_columns = [
        "Lambda",
        "Lookback",
        "Frequency",
        "Annualized return",
        "Annualized volatility",
        "Sharpe ratio",
        "Maximum drawdown",
        "Annualized turnover",
        "Total transaction costs",
        "Effective ETFs",
    ]

    table = analysis[display_columns].sort_values(
        ["Frequency", "Lookback", "Lambda"]
    )

    st.dataframe(
        table.style.format({
            "Lambda": "{:.2f}",
            "Annualized return": "{:.2%}",
            "Annualized volatility": "{:.2%}",
            "Sharpe ratio": "{:.2f}",
            "Maximum drawdown": "{:.2%}",
            "Annualized turnover": "{:.2%}",
            "Total transaction costs": "${:,.2f}",
            "Effective ETFs": "{:.2f}",
        }, na_rep="—"),
        use_container_width=True,
        hide_index=True,
    )

    st.download_button(
        label="Télécharger l'analyse de sensibilité",
        data=analysis.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="momentum_sensitivity.csv",
        mime="text/csv",
    )

    # --------------------------------------------------------
    # MÉTHODOLOGIE
    # --------------------------------------------------------

    with st.expander("ⓘ Méthodologie et limites"):

        st.markdown(
            """
            **Objectif**

            Évaluer la sensibilité de la stratégie
            Momentum dynamique à ses paramètres.

            **Méthode**

            - Utilisation du moteur de backtesting commun.
            - Comparaison des horizons de 1, 3, 6 et 12 mois.
            - Exploration de λ entre 0 et 2.
            - Comparaison des trois fréquences de
              rebalancement.
            - Prise en compte des coûts de transaction.

            **Limites**

            Cette analyse est exploratoire. Les paramètres
            présentant les meilleures performances
            historiques ne constituent pas nécessairement
            les meilleurs paramètres pour l'avenir.

            Une validation indépendante hors échantillon
            est nécessaire pour évaluer leur robustesse.
            """
        )
