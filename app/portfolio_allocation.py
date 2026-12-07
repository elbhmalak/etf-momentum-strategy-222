
"""
Onglet de visualisation des allocations du portefeuille.
Utilise les stratégies existantes et les données historiques.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from simulation import load_etf_data, calculate_simulation
from dashboard_utils import style_chart
from src.data import INVESTMENT_UNIVERSE, ETF_COUNTRY_LABELS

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

# Libellés descriptifs des fonds du portefeuille.
ETF_NAMES = {
    "EWD": "iShares MSCI Sweden ETF",
    "EWG": "iShares MSCI Germany ETF",
    "EWI": "iShares MSCI Italy ETF",
    "EWK": "iShares MSCI Belgium ETF",
    "EWL": "iShares MSCI Switzerland ETF",
    "EWN": "iShares MSCI Netherlands ETF",
    "EWO": "iShares MSCI Austria ETF",
    "EWP": "iShares MSCI Spain ETF",
    "EWQ": "iShares MSCI France ETF",
    "EWU": "iShares MSCI United Kingdom ETF",
}


# ============================================================
# AFFICHAGE DE L'ONGLET
# ============================================================

def render_portfolio_allocation(settings):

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

    st.sidebar.markdown("---")

    st.sidebar.markdown("## ✦ Allocation")

    strategy = st.sidebar.selectbox(
        "Stratégie",
        [
            "Equal Weight",
            "Momentum classique",
            "Momentum dynamique",
        ],
        index=2,
        key="allocation_strategy",
    )

    lookback = settings["lookback"]
    lambda_value = settings["lambda_value"]
    top_n = settings["top_n"]
    frequency = settings["frequency"]

    # --------------------------------------------------------
    # CALCUL DES POIDS
    # --------------------------------------------------------

    mode = st.radio(
        "Type de pondération",
        ["Poids réels simulés", "Poids cibles appliqués"],
        horizontal=True,
        key="allocation_weight_mode",
    )

    try:
        data = load_etf_data()
        with st.spinner("Calcul des allocations historiques..."):
            results, actual = calculate_simulation(
                data,
                strategy,
                lookback,
                lambda_value if strategy == "Momentum dynamique" else 0,
                top_n if strategy == "Momentum classique" else 10,
                frequency,
                settings["start_date"],
                settings["end_date"],
                settings["initial_capital"],
                settings["fees_bps"],
            )
    except (OSError, ValueError, KeyError) as error:
        st.error(f"Impossible de calculer les allocations : {error}")
        return

    # À la clôture des séances d'exécution, les poids détenus
    # correspondent aux cibles appliquées par le moteur.
    # Conserver cette dernière cible jusqu'à la prochaine exécution.
    actual = actual.loc[:, TICKERS].sort_index()
    executed_dates = results.index[results["Rebalanced"]]
    targets = actual.loc[executed_dates].reindex(actual.index).ffill()
    displayed = actual if mode == "Poids réels simulés" else targets

    selected_day = st.date_input(
        "Date de consultation",
        value=actual.index[-1].date(),
        min_value=actual.index[0].date(),
        max_value=actual.index[-1].date(),
        key="allocation_day_" + str(actual.index[0].date()) + "_" + str(actual.index[-1].date()),
        help="Si la date n'est pas une séance disponible, le dernier jour de cotation précédent est utilisé.",
    )
    selected_date = actual.index.asof(pd.Timestamp(selected_day))
    if pd.isna(selected_date):
        st.warning("Aucune séance disponible à cette date.")
        return

    current_weights = displayed.loc[selected_date]
    current_actual = actual.loc[selected_date]
    current_target = targets.loc[selected_date]
    portfolio_value = results.loc[selected_date, "Portfolio_Value"]
    last_execution = executed_dates.asof(selected_date)
    st.caption(
        f"Séance : {selected_date:%d/%m/%Y} | Dernière exécution : "
        f"{last_execution:%d/%m/%Y} | Valeur du portefeuille : {portfolio_value:,.2f} USD"
    )

    allocation = pd.DataFrame({
        "Ticker": TICKERS,
        "Pays": [INVESTMENT_UNIVERSE[t]["country"] for t in TICKERS],
        "ETF": [ETF_NAMES[t] for t in TICKERS],
        "Code pays": [ETF_COUNTRY_LABELS[t] for t in TICKERS],
        "Pondération": current_weights.values,
        "Poids cible": current_target.values,
        "Poids réel": current_actual.values,
        "Écart (pts)": (current_actual - current_target).values * 100,
        "Montant détenu (USD)": current_actual.values * portfolio_value,
    })
    weights = displayed.rename_axis("Date").reset_index()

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
            width="stretch",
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
            width="stretch",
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
                    shape="hv" if mode == "Poids cibles appliqués" else "linear",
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
        width="stretch",
        theme=None,
    )

    st.caption(
        "Les cibles restent constantes entre les exécutions. "
        "Les poids réels simulés évoluent avec les prix entre deux rebalancements."
    )

    # --------------------------------------------------------
    # TABLEAU DÉTAILLÉ
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-label">04 — ETF breakdown</div>',
        unsafe_allow_html=True,
    )

    st.subheader("Détail des allocations par ETF")

    table = allocation[[
        "Ticker", "ETF", "Pays", "Poids cible", "Poids réel",
        "Écart (pts)", "Montant détenu (USD)",
    ]]
    st.dataframe(
        table.style.format({
            "Poids cible": "{:.2%}", "Poids réel": "{:.2%}",
            "Écart (pts)": "{:+.2f}", "Montant détenu (USD)": "{:,.2f} $",
        }).bar(subset=["Poids réel"], color="#8B5CF6", vmin=0, vmax=1),
        width="stretch", hide_index=True,
    )
    st.caption("Les montants détenus correspondent toujours aux poids réels simulés, après frais.")

    # Export quotidien : une observation par ETF et par séance.
    export = pd.concat({
        "Target_Weight": targets.stack(),
        "Actual_Weight": actual.stack(),
        "Holding_USD": actual.mul(results["Portfolio_Value"], axis=0).stack(),
        "Deviation_pp": (actual - targets).stack() * 100,
    }, axis=1).rename_axis(["Date", "Ticker"]).reset_index()
    export["ETF"] = export["Ticker"].map(ETF_NAMES)
    export["Country"] = export["Ticker"].map({t: INVESTMENT_UNIVERSE[t]["country"] for t in TICKERS})
    export["Strategy"] = strategy
    for key, value in settings.items():
        export[key] = value
    st.download_button(
        "Télécharger les allocations quotidiennes (CSV)",
        data=export.to_csv(index=False).encode("utf-8-sig"),
        file_name="portfolio_allocations_daily.csv",
        mime="text/csv", width="stretch",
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
            "Les poids cibles affichés sont ceux effectivement appliqués "
            "à la dernière exécution, et non un signal futur. "
            "Les poids réels sont des positions historiques simulées, "
            "pas des positions détenues sur un compte réel."
        )
