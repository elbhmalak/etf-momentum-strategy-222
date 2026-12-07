"""Résultats archivés des notebooks 03, 04 et 05, sans entraînement."""
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from portfolio_allocation import style_chart

FIXED = pd.DataFrame([
    ('Zéro (EW)', 2.8199, 0, None, None),
    ('Ridge Macro', 2.8200, -.0001, -.0050, -.0069),
    ('Ridge Finance', 2.8237, -.0027, -.0225, .0061),
    ('Ridge Macro + Finance', 2.8240, -.0029, -.0055, .0039),
    ('XGBoost Macro', 2.8450, -.0178, -.0311, -.0466),
    ('XGBoost Finance', 2.8624, -.0304, .0259, .0149),
    ('XGBoost Macro + Finance', 2.8465, -.0190, .0362, -.0142),
    ('Momentum 12 mois', None, None, -.0334, -.0118),
], columns=['Modèle', 'RMSE (points)', 'R² vs zéro', 'Pearson IC', 'Rank IC'])

REGULARIZATION = pd.DataFrame([
    ('Macro', 2.8450, 2.8331, -.0466, -.0558),
    ('Finance', 2.8624, 2.8350, .0149, -.0131),
    ('Macro + Finance', 2.8465, 2.8257, -.0142, -.0075),
], columns=['Famille', 'RMSE fixe', 'RMSE optimisé', 'Rank IC fixe', 'Rank IC optimisé'])

RANKERS = pd.DataFrame([
    ('Ranker Macro', -.1036, -.0780, -.0909, .361, -.4954, -.1419, -.0149),
    ('Ranker Finance', -.0371, -.0244, -.0492, .470, -.2437, -.0973, .0503),
    ('Ranker Macro + Finance', -.0651, -.0626, -.1030, .446, -.3299, -.1233, -.0021),
    ('Ridge Macro + Finance', -.0055, .0039, -.0303, .458, -.0424, None, None),
    ('XGBoost Finance fixe', .0259, .0149, -.0123, .494, -.0719, None, None),
    ('XGBoost Macro + Finance optimisé', -.0077, -.0075, -.0347, .494, -.0395, None, None),
    ('Momentum 12 mois', -.0334, -.0118, -.0061, .494, .0639, None, None),
], columns=['Modèle', 'Pearson IC', 'Rank IC', 'Rank IC médian', 'Mois positifs', 'Spread (points/mois)', 'IC95 bas', 'IC95 haut'])

VALIDATION_04 = pd.DataFrame([
    ('XGBoost Macro', .2195, -.0225),
    ('XGBoost Finance', .2061, .0861),
    ('XGBoost Macro + Finance', .2390, .0043),
    ('Ridge Macro + Finance', .0407, .0734),
], columns=['Modèle', 'Apprentissage', 'Validation'])

FEATURES = pd.DataFrame([
    ('Macro', 'PIB', 'Croissance annuelle'),
    ('Macro', 'Production industrielle', 'Croissance annuelle'),
    ('Macro', 'Inflation', 'Variation annuelle HICP/CPI'),
    ('Macro', 'Chômage', 'Variation de l’information disponible sur 1 mois'),
    ('Macro', 'Taux directeur', 'Variation de l’information disponible sur 1 mois'),
    ('Macro', 'Taux long', 'Variation de l’information disponible sur 1 mois'),
    ('Macro', 'Change', 'Rendement sur 1 mois de la valeur disponible'),
    ('Macro', 'VSTOXX', 'Variation sur 1 mois'),
    ('Finance', 'Return_1M', 'Rendement passé à 1 mois'),
    ('Finance', 'Return_3M', 'Rendement passé à 3 mois'),
    ('Finance', 'Momentum_12M', 'Rendement passé à 12 mois'),
    ('Finance', 'Volatility_3M', 'Écart-type de 3 rendements mensuels × √12'),
    ('Finance', 'Drawdown_12M', 'Écart au maximum des 12 dernières clôtures mensuelles'),
    ('Finance', 'Relative_Volume_1M', 'Volume moyen du mois / moyenne des 12 mois précédents − 1'),
], columns=['Famille', 'Variable', 'Transformation de référence'])


def chart(fig, height=420):
    st.plotly_chart(style_chart(fig, height=height), use_container_width=True, theme=None)


def table(df):
    formats = {c: ('{:.1%}' if c == 'Mois positifs' else '{:.4f}')
               for c in df.select_dtypes(include='number').columns}
    st.dataframe(df.style.format(formats, na_rep='—'), hide_index=True, use_container_width=True)


def section(number, label, title):
    st.markdown(f'<div class="section-label">{number} — {label}</div>', unsafe_allow_html=True)
    st.subheader(title)


def render_ml_research():
    st.markdown('<div class="header-label">QUANTITATIVE RESEARCH LAB</div>', unsafe_allow_html=True)
    st.markdown('<div class="main-title">Machine Learning Research</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Macroeconomic signals · Predictive modeling · Temporal validation</div>', unsafe_allow_html=True)
    st.info('Résultats archivés des notebooks 03–05. Les paramètres du simulateur ne modifient pas ces expériences. Aucun modèle final ni allocation ML validée.')
    for col, (label, value) in zip(st.columns(4), [('ETF étudiés', '10'), ('Features de référence', '14'), ('Folds externes', '7'), ('Mois externes (05)', '83')]):
        col.markdown(f'<div class="kpi-card"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div><div class="kpi-caption">Research snapshot</div></div>', unsafe_allow_html=True)

    section('01', 'Data & feature engineering', 'Construction des variables')
    family = st.radio('Famille de variables', ['Toutes', 'Macro', 'Finance'], horizontal=True)
    table(FEATURES if family == 'Toutes' else FEATURES[FEATURES['Famille'] == family])
    st.caption('Sources : notebooks 03, 04 (§8–13) et 05. Les huit variables macro initiales ont évolué vers trois croissances annuelles et cinq variations mensuelles. Standardisation historique ajustée sur le train ; Z-scores transversaux testés séparément. Les accélérations ne font pas partie des 14 features de référence documentées.')
    with st.expander('Disponibilité des données et limites'):
        st.write('Délais supposés : un mois pour les séries mensuelles, un trimestre pour les séries trimestrielles, VSTOXX courant après clôture. Les variations utilisent les informations disponibles à chaque décision. Pas de vintages historiques ni de dates effectives de publication. Les six features financières sont calculées sur le passé.')

    section('02', 'Research journey', 'Des premières hypothèses aux modèles non linéaires')
    st.markdown('**Notebook 03 — Classification des régimes.** Validation 2013–2016, 15 trimestres. La régression logistique ne dépasse pas la classe majoritaire en balanced accuracy.')
    table(pd.DataFrame([('Régression logistique', .813, .331, .299, .679), ('Classe majoritaire', .820, .333, .300, .715)], columns=['Modèle','Accuracy','Balanced accuracy','Macro F1','Log loss']))
    st.markdown('**Notebook 04 — Prédiction des rendements.** Ridge initiale : RMSE 12,289 points et Rank IC −0,0376 sur 15 trimestres. Essais de variations macro, fréquence mensuelle, features financières, cible relative à EW, standardisation transversale et horizons 1/3/6 mois. La référence finale utilise une cible relative à EW à un mois et la standardisation historique.')
    fig = go.Figure()
    for name, color in [('Apprentissage','#8B5CF6'), ('Validation','#EC4899')]:
        fig.add_bar(x=VALIDATION_04['Modèle'], y=VALIDATION_04[name], name=name, marker_color=color)
    fig.update_layout(barmode='group', yaxis_title='Rank IC moyen')
    fig.add_hline(y=0, line_color='#CBD5E1')
    chart(fig)
    st.caption('Notebook 04 §15 : 152 mois d’apprentissage, 47 mois de validation (2013–2016). Les gains d’apprentissage se transfèrent mal. Cette validation a été consultée plusieurs fois.')

    section('03', 'Temporal validation', 'Expanding Window : sept folds externes')
    folds = pd.DataFrame([(year, f'Avril 2000 – novembre {year-1}', f'Janvier – {"novembre" if year==2012 else "décembre"} {year}') for year in range(2006,2013)], columns=['Fold','Apprentissage','Validation'])
    table(folds)
    st.caption('Notebook 05 §1 : janvier 2006 à novembre 2012, 83 mois / 830 observations externes. Toutes les cibles d’apprentissage sont réalisées avant le fit. Les dix ETF d’une date restent ensemble. 2017–2025 demeure réservé au test final ML.')

    section('04', 'Predictive performance', 'Comparaison des modèles fixes')
    metric = st.selectbox('Indicateur prédictif', FIXED.columns[1:].tolist(), index=3)
    data = FIXED.dropna(subset=[metric])
    fig = go.Figure(go.Bar(x=data[metric], y=data['Modèle'], orientation='h', marker_color=['#22D3EE' if 'Momentum' in m or 'Zéro' in m else '#EC4899' if 'XGBoost' in m else '#8B5CF6' for m in data['Modèle']], text=data[metric].map(lambda v: f'{v:.4f}'), textposition='auto'))
    fig.update_xaxes(title=metric)
    fig.update_yaxes(autorange='reversed')
    fig.add_vline(x=0, line_color='#CBD5E1')
    chart(fig, 460)
    table(FIXED)
    st.caption('Notebook 05 §1.5 : aucun modèle ne bat zéro (EW) en RMSE globale. Les intervalles des IC moyens incluent zéro pour ces modèles fixes. Les valeurs non applicables ou indéfinies restent manquantes.')
    with st.expander('Comprendre les métriques'):
        st.write('RMSE : erreur de rendement en points de pourcentage (plus faible = mieux). R² relatif : gain d’erreur quadratique face à la prévision zéro. Pearson IC : corrélation des scores et rendements entre les dix ETF à chaque date. Rank IC : corrélation de Spearman de leurs rangs. Les IC sont ensuite moyennés par mois.')

    section('05', 'Model optimization', 'Régularisation et généralisation')
    option = st.radio('Mesure', ['RMSE', 'Rank IC'], horizontal=True)
    fig = go.Figure()
    for name, color in [('fixe','#8B5CF6'), ('optimisé','#EC4899')]:
        fig.add_bar(x=REGULARIZATION['Famille'], y=REGULARIZATION[f'{option} {name}'], name=name, marker_color=color)
    fig.update_layout(barmode='group', yaxis_title=option)
    chart(fig)
    table(REGULARIZATION)
    st.caption('Notebook 05 §2–3 : fenêtres de 36, 60, 84 et 120 mois comparées sur 23 mois communs, sans amélioration durable. Sept configurations XGBoost testées uniquement dans les folds internes. La régularisation réduit les erreurs mais pas durablement le classement. Finance optimisé : IC défini sur 82 mois (un mois constant), RMSE sur 83.')

    section('06', 'Learning to Rank', 'Classement direct des ETF')
    metric = st.selectbox('Diagnostic de classement', ['Rank IC','Pearson IC','Spread (points/mois)','Mois positifs'], key='ranking_diagnostic')
    fig = go.Figure(go.Bar(x=RANKERS[metric], y=RANKERS['Modèle'], orientation='h', marker_color=['#EC4899' if m.startswith('Ranker') else '#8B5CF6' for m in RANKERS['Modèle']]))
    fig.update_xaxes(title=metric, tickformat='.0%' if metric == 'Mois positifs' else None)
    fig.update_yaxes(autorange='reversed')
    fig.add_vline(x=0, line_color='#CBD5E1')
    chart(fig, 470)
    table(RANKERS.drop(columns=['IC95 bas','IC95 haut']))
    st.subheader('Incertitude du Rank IC des trois Rankers')
    interval = RANKERS.dropna(subset=['IC95 bas'])
    fig = go.Figure(go.Scatter(x=interval['Rank IC'], y=interval['Modèle'], mode='markers', marker=dict(color='#EC4899', size=12), error_x=dict(type='data', symmetric=False, array=interval['IC95 haut']-interval['Rank IC'], arrayminus=interval['Rank IC']-interval['IC95 bas'], color='#C084FC', thickness=2)))
    fig.add_vline(x=0, line_dash='dash', line_color='#CBD5E1')
    fig.update_xaxes(title='Rank IC moyen et intervalle à 95 %')
    chart(fig, 300)
    st.caption('Notebook 05 §4 : bootstrap circulaire par blocs de six mois, 2 000 réplications. Avec des blocs de douze mois, l’intervalle du Ranker combiné inclut zéro. Intervalles descriptifs non corrigés des essais multiples. Le spread top-3 moins bottom-3 est un diagnostic mensuel brut, pas un rendement de portefeuille après frais.')

    section('07', 'Research findings', 'Conclusions et limites')
    st.warning('Aucun signal ML positif robuste ni allocation définitive n’est établi. Les trois Rankers ont un Rank IC et un spread moyens négatifs sur la validation externe. Cela ne démontre pas l’absence de toute relation macroéconomique exploitable.')
    st.write('Le test final ML 2017–2025 n’a pas été évalué dans ces notebooks. Les résultats du simulateur classique sur cette période ne constituent pas une validation des modèles ML.')
    st.download_button('Télécharger les résultats de classement (CSV)', RANKERS.to_csv(index=False).encode('utf-8'), 'ml_ranking_research.csv', 'text/csv')
    st.download_button('Télécharger les modèles fixes (CSV)', FIXED.to_csv(index=False).encode('utf-8'), 'ml_fixed_models.csv', 'text/csv')
    st.caption('Sources : 03_macro_momentum_strategy.ipynb, 04_macro_return_prediction.ipynb, 05_model_optimization.ipynb. Données numériques transcrites des tableaux et sorties enregistrés ; aucune réestimation.')
