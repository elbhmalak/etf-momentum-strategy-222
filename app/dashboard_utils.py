"""Palette et style graphique communs aux pages Streamlit."""

STRATEGY_COLORS = {
    "Equal Weight": "#22D3EE",
    "Momentum classique": "#8B5CF6",
    "Momentum dynamique": "#EC4899",
    "MSCI Europe": "#CBD5E1",
}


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
