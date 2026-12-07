"""Reusable monthly prediction data and metrics extracted from notebook 04.

Availability conventions and transformations intentionally match the archived experiment.
The default data boundary excludes both the 2013-2016 comparison and the final test.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import pearsonr, spearmanr
from .data import INVESTMENT_UNIVERSE
from .features import get_monthly_prices, compute_momentum_scores, compute_z_scores

MACRO_FEATURES = ["GDP_Growth_YoY", "IP_Growth_YoY", "Inflation_YoY", "Unemployment_Change_1M",
                  "Policy_Rate_Change_1M", "Long_Term_Rate_Change_1M", "FX_Return_1M", "VSTOXX_Change_1M"]
FINANCE_FEATURES = ["Return_1M", "Return_3M", "Momentum_12M", "Volatility_3M", "Drawdown_12M", "Relative_Volume_1M"]
XGB_PARAMETERS = dict(objective="reg:squarederror", n_estimators=200, max_depth=2,
    learning_rate=0.03, min_child_weight=10, reg_lambda=10.0, reg_alpha=0.0,
    subsample=1.0, colsample_bytree=1.0, tree_method="hist", random_state=42, n_jobs=1)


def build_prediction_panel(raw_data_dir, data_end="2013-01-01"):
    """Return complete monthly features, relative labels and availability audits.

    Cut raw observations before feature/label construction. No fitting occurs here.
    data_end is exclusive and cannot extend into the reserved 2017-2025 test.
    """
    RAW_DATA_DIR = Path(raw_data_dir)
    FINAL_TEST_START = pd.Timestamp(data_end)
    if FINAL_TEST_START > pd.Timestamp("2017-01-01"):
        raise ValueError("The final test is reserved.")
    MOMENTUM_LOOKBACK_MONTHS = 12
    macro_names = ("gdp", "industrial_production", "inflation", "unemployment", "policy_rates", "long_term_rates", "exchange_rates", "vstoxx")
    macro_data = {}
    for name in macro_names:
        source = pd.read_csv(RAW_DATA_DIR / f"macro_{name}.csv")
        date_column = "TIME_PERIOD" if name == "policy_rates" else "Date"
        macro_data[name] = source.loc[pd.to_datetime(source[date_column]).lt(FINAL_TEST_START)].copy()
    etf_prices = pd.read_csv(RAW_DATA_DIR / "etf_prices_daily.csv")
    etf_prices = etf_prices.loc[pd.to_datetime(etf_prices["Date"]).lt(FINAL_TEST_START)].copy()
    country_labels = {ticker: info["country"] for ticker, info in INVESTMENT_UNIVERSE.items()}
    monthly_prices, monthly_calendar = get_monthly_prices(etf_prices)
    macro_start = pd.to_datetime(macro_data["gdp"]["Date"]).min()
    variation_feature_map = {"Unemployment_Rate": "Unemployment_Change_3M", "Policy_Rate": "Policy_Rate_Change_3M",
        "Long_Term_Rate": "Long_Term_Rate_Change_3M", "USD_Per_Currency": "FX_Return_3M", "VSTOXX_Month_End": "VSTOXX_Change_3M"}

    price_indices = (
        macro_data["inflation"]
        .assign(Month=lambda df: pd.to_datetime(df["Date"]).dt.to_period("M"))
        .pivot(index="Month", columns="Country", values="Price_Index").sort_index()
    )
    price_indices = price_indices.reindex(pd.period_range(
        price_indices.index.min(), price_indices.index.max(), freq="M"
    ))
    inflation_yoy = 100 * (price_indices / price_indices.shift(12) - 1)
    inflation_yoy.index = inflation_yoy.index.to_timestamp()
    # Huit variables de référence : aucune accélération ni variation supplémentaire.
    inflation_source = (
        inflation_yoy.rename_axis(index="Date", columns="Country")
        .reset_index()
        .melt(id_vars="Date", var_name="Country", value_name="Inflation_YoY")
    )
    baseline_feature_specs = pd.DataFrame([
        ("Activité", "GDP_Growth_YoY", "gdp", "Country", "Date", "Q", 1),
        ("Activité", "IP_Growth_YoY", "industrial_production", "Country", "Date", "mixed", 1),
        ("Inflation et emploi", "Inflation_YoY", "inflation_yoy", "Country", "Date", "M", 1),
        ("Inflation et emploi", "Unemployment_Rate", "unemployment", "Country", "Date", "mixed", 1),
        ("Taux et change", "Policy_Rate", "policy_rates", "Country", "TIME_PERIOD", "M", 1),
        ("Taux et change", "Long_Term_Rate", "long_term_rates", "Country", "Date", "M", 1),
        ("Taux et change", "USD_Per_Currency", "exchange_rates", "Currency", "Date", "M", 1),
        ("Risque de marché", "VSTOXX_Month_End", "vstoxx", None, "Date", "M", 0),
    ], columns=["Group", "Feature", "Source", "Area_Column", "Date_Column", "Frequency", "Lag_Periods"])

    # N+1 désigne la fin de la période suivante, et non son premier jour.
    # Le VSTOXX de fin de mois est supposé connu après la clôture à la date indiquée.
    # Les décisions sont placées à la fin calendaire du trimestre, après clôture.
    # Ces conventions ne reconstituent ni les publications exactes ni les versions historiques.
    baseline_feature_columns = baseline_feature_specs["Feature"].tolist()

    # Préparer les observations et conserver leur provenance temporelle.
    feature_sources = {**macro_data, "inflation_yoy": inflation_source}
    macro_observation_parts = []

    for spec in baseline_feature_specs.itertuples(index=False):
        source = feature_sources[spec.Source].copy()
        source["Observation_Date"] = pd.to_datetime(source[spec.Date_Column])
        value_column = "OBS_VALUE" if spec.Feature == "Policy_Rate" else spec.Feature
        source["Value"] = pd.to_numeric(source[value_column], errors="coerce")
        frequencies = (
            source["Frequency"].map({"Monthly": "M", "Quarterly": "Q"})
            if spec.Frequency == "mixed"
            else pd.Series(spec.Frequency, index=source.index)
        )
        if frequencies.isna().any():
            raise ValueError(f"Fréquence inconnue pour {spec.Feature}.")

        source["Period_End"] = pd.NaT
        source["Available_Date"] = pd.NaT
        for frequency in frequencies.unique():
            mask = frequencies.eq(frequency)
            periods = source.loc[mask, "Observation_Date"].dt.to_period(frequency)
            source.loc[mask, "Period_End"] = periods.dt.end_time.dt.normalize()
            source.loc[mask, "Available_Date"] = (
                (periods + spec.Lag_Periods).dt.end_time.dt.normalize()
            )
        if spec.Source == "vstoxx":
            source["Available_Date"] = source["Observation_Date"]

        for ticker, metadata in INVESTMENT_UNIVERSE.items():
            country = metadata["country"]
            if spec.Source == "policy_rates":
                area = "Euro Area" if metadata["local_currency"] == "EUR" else country
            elif spec.Source == "exchange_rates":
                area = metadata["local_currency"]
            else:
                area = country
            # Le VSTOXX est commun aux pays et ne possède pas de colonne géographique.
            if pd.isna(spec.Area_Column):
                selected = source
                source_area = "Europe"
            else:
                selected = source.loc[source[spec.Area_Column].eq(area)]
                source_area = area
            if selected.empty:
                raise ValueError(f"Série absente : {country}, {spec.Feature}.")
            selected = selected[["Observation_Date", "Period_End", "Available_Date", "Value"]].copy()
            selected["Country"] = country
            selected["Feature"] = spec.Feature
            selected["Source_Area"] = source_area
            selected["Source_File"] = (
                "macro_inflation.csv" if spec.Source == "inflation_yoy" else f"macro_{spec.Source}.csv"
            )
            macro_observation_parts.append(selected)

    macro_observations = pd.concat(macro_observation_parts, ignore_index=True)
    macro_observations["Available_Date"] = macro_observations["Available_Date"].astype("datetime64[ns]")
    if macro_observations.duplicated(["Country", "Feature", "Available_Date"]).any():
        raise ValueError("Plusieurs observations pour une même date de disponibilité.")
    # Restrict prices before computing targets: no final-test return enters this experiment.
    monthly_experiment_prices = monthly_prices.loc[monthly_prices.index < FINAL_TEST_START.to_period("M")]
    monthly_target = monthly_experiment_prices.shift(-1).div(monthly_experiment_prices).sub(1)
    monthly_decision_calendar = pd.DataFrame(index=monthly_experiment_prices.index)
    monthly_decision_calendar.index.name = "Decision_Month"
    monthly_decision_calendar["Decision_Date"] = monthly_decision_calendar.index.end_time.normalize().astype("datetime64[ns]")
    monthly_decision_calendar["Price_Date"] = monthly_calendar.reindex(monthly_decision_calendar.index).to_numpy()
    monthly_decision_calendar["Target_End_Date"] = monthly_calendar.loc[
        monthly_calendar.index < FINAL_TEST_START.to_period("M")].reindex(monthly_decision_calendar.index + 1).to_numpy()
    monthly_panel = monthly_target.rename_axis(index="Decision_Month", columns="Ticker").reset_index().melt(
        id_vars="Decision_Month", var_name="Ticker", value_name="Forward_Return_1M").merge(
        monthly_decision_calendar.reset_index(), on="Decision_Month", validate="many_to_one")
    monthly_momentum = compute_z_scores(compute_momentum_scores(monthly_experiment_prices, MOMENTUM_LOOKBACK_MONTHS))
    monthly_panel = monthly_panel.merge(monthly_momentum.rename_axis(index="Decision_Month", columns="Ticker").reset_index().melt(
        id_vars="Decision_Month", var_name="Ticker", value_name="Momentum_Z"),
        on=["Decision_Month", "Ticker"], validate="one_to_one")
    monthly_panel["Country"] = monthly_panel["Ticker"].map(country_labels)
    monthly_panel = monthly_panel.loc[monthly_panel["Decision_Date"].ge(macro_start)
                                      & monthly_panel["Target_End_Date"].lt(FINAL_TEST_START)].copy()
    monthly_panel["Decision_Date"] = monthly_panel["Decision_Date"].astype("datetime64[ns]")
    monthly_sources = macro_observations.loc[
        macro_observations["Available_Date"].le(monthly_panel["Decision_Date"].max())].copy()
    monthly_variation_feature_map = {key: value.replace("3M", "1M") for key, value in variation_feature_map.items()}
    monthly_variation_feature_columns = [monthly_variation_feature_map.get(f, f) for f in baseline_feature_columns]
    monthly_all_sources = monthly_sources
    monthly_audit_parts = []
    for (country, feature), source in monthly_all_sources.groupby(["Country", "Feature"]):
        decisions = monthly_panel.loc[monthly_panel["Country"].eq(country), ["Decision_Date", "Ticker", "Country"]]
        monthly_audit_parts.append(pd.merge_asof(
            decisions.sort_values("Decision_Date"), source.drop(columns="Country").sort_values("Available_Date"),
            left_on="Decision_Date", right_on="Available_Date", direction="backward").assign(Feature=feature))
    monthly_alignment_audit = pd.concat(monthly_audit_parts, ignore_index=True)
    for date_column in ["Available_Date"]:
        matched = monthly_alignment_audit[date_column].notna()
        assert monthly_alignment_audit.loc[matched, date_column].le(
            monthly_alignment_audit.loc[matched, "Decision_Date"]).all()
    monthly_features = monthly_alignment_audit.pivot(
        index=["Decision_Date", "Ticker", "Country"], columns="Feature", values="Value").reset_index()
    monthly_panel = monthly_panel.merge(monthly_features, on=["Decision_Date", "Ticker", "Country"], validate="one_to_one")
    # Changes in the information available at consecutive month ends, with no interpolation.
    monthly_panel["Previous_Decision_Date"] = (monthly_panel["Decision_Month"] - 1).dt.end_time.dt.normalize()
    for country, rows in monthly_panel.groupby("Country"):
        history = rows.set_index("Decision_Month")
        previous_month = rows["Decision_Month"] - 1
        for feature, transformed in monthly_variation_feature_map.items():
            previous = previous_month.map(history[feature])
            current = rows[feature]
            monthly_panel.loc[rows.index, transformed] = (
                current.div(previous).sub(1) if feature == "USD_Per_Currency" else current.sub(previous))
    # Audit both endpoints against their own decision dates.
    monthly_change_audit = monthly_alignment_audit.loc[
        monthly_alignment_audit["Feature"].isin(monthly_variation_feature_map)].copy()
    monthly_change_audit["Decision_Month"] = monthly_change_audit["Decision_Date"].dt.to_period("M")
    for (country, feature), rows in monthly_change_audit.groupby(["Country", "Feature"]):
        history = rows.set_index("Decision_Month")
        previous_month = rows["Decision_Month"] - 1
        monthly_change_audit.loc[rows.index, "Previous_Value"] = previous_month.map(history["Value"])
        monthly_change_audit.loc[rows.index, "Previous_Available_Date"] = previous_month.map(history["Available_Date"])
    monthly_change_audit["Previous_Decision_Date"] = (monthly_change_audit["Decision_Month"] - 1).dt.end_time.dt.normalize()
    matched = monthly_change_audit["Previous_Available_Date"].notna()
    assert monthly_change_audit.loc[matched, "Previous_Available_Date"].le(
        monthly_change_audit.loc[matched, "Previous_Decision_Date"]).all()
    monthly_all_feature_columns = list(dict.fromkeys(baseline_feature_columns + monthly_variation_feature_columns))
    monthly_complete = np.isfinite(monthly_panel[monthly_all_feature_columns + ["Forward_Return_1M", "Momentum_Z"]]).all(axis=1)
    monthly_complete_dates = monthly_complete.groupby(monthly_panel["Decision_Date"]).transform("all")
    monthly_common = monthly_panel.loc[monthly_complete_dates & monthly_panel["Decision_Date"].ge(pd.Timestamp("2000-04-30"))].sort_values(["Decision_Date", "Ticker"]).reset_index(drop=True)

    financial_prices = monthly_experiment_prices.copy()
    financial_returns = financial_prices.div(financial_prices.shift(1)).sub(1)
    financial_daily = etf_prices.loc[pd.to_datetime(etf_prices["Date"]).lt(FINAL_TEST_START)].copy()
    financial_daily["Month"] = pd.to_datetime(financial_daily["Date"]).dt.to_period("M")
    financial_daily["Volume"] = pd.to_numeric(financial_daily["Volume"], errors="coerce")
    assert financial_daily["Volume"].dropna().ge(0).all()
    financial_volume_audit = financial_daily.groupby("Ticker")["Volume"].agg(
        Rows="size", Missing=lambda s: s.isna().sum(), Zero_Pct=lambda s: s.eq(0).mean() * 100)

    financial_volume = financial_daily.groupby(["Month", "Ticker"])["Volume"].mean().unstack().reindex(financial_prices.index)
    financial_prior_volume = financial_volume.shift(1).rolling(12, min_periods=12).mean()
    financial_feature_matrices = {
        "Return_1M": financial_returns,
        "Return_3M": financial_prices.div(financial_prices.shift(3)).sub(1),
        "Momentum_12M": financial_prices.div(financial_prices.shift(12)).sub(1),
        "Volatility_3M": financial_returns.rolling(3, min_periods=3).std(ddof=1) * np.sqrt(12),
        "Drawdown_12M": financial_prices.div(financial_prices.rolling(12, min_periods=12).max()).sub(1),
        "Relative_Volume_1M": financial_volume.div(financial_prior_volume.where(financial_prior_volume.gt(0))).sub(1),
    }
    financial_feature_columns = list(financial_feature_matrices)
    financial_panel = monthly_common.copy()
    for feature, matrix in financial_feature_matrices.items():
        values = matrix.rename_axis(index="Decision_Month", columns="Ticker").reset_index().melt(
            id_vars="Decision_Month", var_name="Ticker", value_name=feature)
        financial_panel = financial_panel.merge(values, on=["Decision_Month", "Ticker"], validate="one_to_one")
    financial_complete = np.isfinite(financial_panel[financial_feature_columns]).all(axis=1)
    financial_complete_dates = financial_complete.groupby(financial_panel["Decision_Date"]).transform("all")

    financial_panel = financial_panel.loc[financial_complete_dates].sort_values(["Decision_Date", "Ticker"]).reset_index(drop=True)

    financial_panel["EW_Forward_Return_1M"] = financial_panel.groupby("Decision_Date")["Forward_Return_1M"].transform("mean")
    financial_panel["Relative_Return_1M"] = financial_panel["Forward_Return_1M"] - financial_panel["EW_Forward_Return_1M"]
    assert financial_panel["Target_End_Date"].lt(FINAL_TEST_START).all()
    assert financial_panel.groupby("Decision_Date").size().eq(10).all()
    assert monthly_variation_feature_columns == MACRO_FEATURES
    assert financial_feature_columns == FINANCE_FEATURES
    np.testing.assert_allclose(financial_panel.groupby("Decision_Date")["Relative_Return_1M"].mean(), 0, atol=1e-14)
    return financial_panel, {"macro": monthly_alignment_audit, "changes": monthly_change_audit, "volume": financial_volume_audit}


def summarize_cross_sectional_ic(predictions, signals, target_column="Forward_Return_3M"):
    rows = []
    for date, frame in predictions.groupby("Decision_Date"):
        assert len(frame) == 10
        for name, column in signals.items():
            target, score = frame[target_column], frame[column]
            assert np.isfinite(target).all() and np.isfinite(score).all()
            for method, label, check in (("pearson", "Pearson", pearsonr),
                                         ("spearman", "Spearman", spearmanr)):
                value = np.nan
                if score.nunique() > 1 and target.nunique() > 1:
                    value = score.corr(target, method=method)
                    np.testing.assert_allclose(value, check(score, target).statistic, atol=1e-12)
                rows.append({"Decision_Date": date, "Signal": name,
                             "Metric": label, "IC": value})
    detail = pd.DataFrame(rows)
    summary = detail.groupby(["Signal", "Metric"])["IC"].agg(
        Defined_Quarters="count", Mean_IC="mean", Median_IC="median",
        Positive_Quarters=lambda x: int(x.gt(0).sum()),
        Positive_Pct=lambda x: 100 * x.dropna().gt(0).mean())
    return detail, summary


def evaluate_returns(predictions, signals, training_mean, target_column="Forward_Return_3M"):
    target = predictions[target_column]
    reference_sse = ((target - training_mean) ** 2).sum()
    return pd.DataFrame([{
        "Model": name,
        "MAE_pp": mean_absolute_error(target, predictions[column]) * 100,
        "RMSE_pp": np.sqrt(mean_squared_error(target, predictions[column])) * 100,
        "R2_Classic": r2_score(target, predictions[column]),
        "R2_vs_Training_Mean": 1 - ((target - predictions[column]) ** 2).sum() / reference_sse,
        "Mean_Bias_pp": (predictions[column] - target).mean() * 100,
    } for name, column in signals.items()]).set_index("Model")


def expanding_splits(panel, first_year=2006, last_year=2012, development_end="2013-01-01"):
    """Annual expanding fits; training labels must be realized before the fit."""
    boundary = pd.Timestamp(development_end)
    if boundary > pd.Timestamp("2017-01-01"):
        raise ValueError("The final test is reserved.")
    for year in range(first_year, last_year + 1):
        fit_date = pd.Timestamp(year, 1, 1)
        next_year = pd.Timestamp(year + 1, 1, 1)
        train = panel.loc[panel.Decision_Date.lt(fit_date) & panel.Target_End_Date.lt(fit_date)].copy()
        validation = panel.loc[panel.Decision_Date.ge(fit_date) & panel.Decision_Date.lt(next_year)
                               & panel.Target_End_Date.lt(boundary)].copy()
        if train.empty or validation.empty:
            raise ValueError(f"Empty fold {year}")
        assert train.Target_End_Date.max() < fit_date <= validation.Decision_Date.min()
        for frame in (train, validation):
            assert frame.groupby("Decision_Date").size().eq(10).all()
        yield year, fit_date, train, validation


def run_expanding_window(panel):
    """Fit fixed reference models; return fold diagnostics and OOF predictions."""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import Ridge
    from xgboost import XGBRegressor

    feature_sets = {"Macro": MACRO_FEATURES, "Finance": FINANCE_FEATURES,
                    "Macro + Finance": MACRO_FEATURES + FINANCE_FEATURES}
    prediction_parts, fold_rows, fitted_models = [], [], {}
    for year, fit_date, train, validation in expanding_splits(panel):
        fold_rows.append({"Fold": year, "Fit_Date": fit_date, "Train_Rows": len(train),
            "Train_Months": train.Decision_Date.nunique(), "Last_Train_Decision": train.Decision_Date.max(),
            "Last_Train_Target": train.Target_End_Date.max(), "Validation_Rows": len(validation),
            "Validation_Months": validation.Decision_Date.nunique(), "First_Validation": validation.Decision_Date.min(),
            "Last_Validation": validation.Decision_Date.max(), "Last_Validation_Target": validation.Target_End_Date.max()})
        country_mean = train.groupby("Country").Relative_Return_1M.mean()
        models = {}
        for family, features in feature_sets.items():
            for kind in ("Ridge", "XGBoost"):
                estimator = Ridge(alpha=1.0) if kind == "Ridge" else XGBRegressor(**XGB_PARAMETERS)
                model = make_pipeline(StandardScaler(), estimator)
                model.fit(train[features], train.Relative_Return_1M)
                np.testing.assert_allclose(model.named_steps["standardscaler"].mean_, train[features].mean())
                assert model.named_steps["standardscaler"].n_samples_seen_ == len(train)
                models[f"{kind} {family}"] = (model, features)
        fitted_models[year] = models
        for sample, frame in (("Training", train), ("Validation", validation)):
            predictions = frame[["Decision_Date", "Target_End_Date", "Ticker", "Country", "Relative_Return_1M", "Momentum_Z"]].copy()
            predictions["Fold"], predictions["Sample"] = year, sample
            for name, (model, features) in models.items():
                predictions[name] = model.predict(frame[features]).astype(float)
                predictions[name] -= predictions.groupby("Decision_Date")[name].transform("mean")
                np.testing.assert_allclose(predictions.groupby("Decision_Date")[name].sum(), 0, atol=1e-12)
            predictions["Zéro (EW)"] = 0.0
            predictions["Moyenne relative par pays"] = predictions.Country.map(country_mean)
            prediction_parts.append(predictions)
    predictions = pd.concat(prediction_parts, ignore_index=True)
    oof = predictions.loc[predictions.Sample.eq("Validation")]
    assert not oof.duplicated(["Decision_Date", "Ticker"]).any()
    assert oof.Target_End_Date.max() < pd.Timestamp("2013-01-01")
    return pd.DataFrame(fold_rows), predictions, fitted_models


def summarize_predictions(predictions, signals):
    """Errors and monthly cross-sectional IC with the existing relative target."""
    errors = evaluate_returns(predictions, signals, 0.0, target_column="Relative_Return_1M").rename(
        columns={"R2_vs_Training_Mean": "R2_vs_Zero"})
    detail, summary = summarize_cross_sectional_ic(predictions, {**signals, "Momentum 12 mois": "Momentum_Z"},
                                                   target_column="Relative_Return_1M")
    summary = summary.rename(columns={"Defined_Quarters": "Defined_Months", "Positive_Quarters": "Positive_Months"})
    means = summary.Mean_IC.unstack("Metric")
    means.index.name = "Model"
    return errors[["RMSE_pp", "R2_vs_Zero"]].join(means, how="outer"), detail, summary


def hac_mean_interval(values, max_lag=5):
    """Descriptive Newey-West/Bartlett interval for a monthly mean (not row-level)."""
    values = np.asarray(values, dtype=float)
    assert np.isfinite(values).all()
    count = len(values)
    centered = values - values.mean()
    variance = np.dot(centered, centered) / count
    for lag in range(1, min(max_lag, count - 1) + 1):
        variance += 2 * (1 - lag / (max_lag + 1)) * np.dot(centered[lag:], centered[:-lag]) / count
    se = np.sqrt(max(variance, 0) / count)
    return {"Mean": values.mean(), "HAC_SE": se, "Lower_95": values.mean() - 1.96 * se,
            "Upper_95": values.mean() + 1.96 * se, "Months": count}

def learning_curve_splits(panel, sizes=(36, 60, 84, 120)):
    """Nested trailing chronological windows, compared on identical annual folds.

    Keep only folds with enough realized training labels for the largest size.
    No random sampling; all sizes share a training endpoint within each fold.
    """
    sizes = tuple(sorted(set(sizes)))
    if not sizes or any(not isinstance(size, int) or size <= 0 for size in sizes):
        raise ValueError("Training sizes must be positive integer month counts.")
    for year, fit_date, available, validation in expanding_splits(panel):
        dates = pd.Index(available.Decision_Date.unique()).sort_values()
        if len(dates) < max(sizes):
            continue
        for size in sizes:
            chosen = dates[-size:]
            train = available.loc[available.Decision_Date.isin(chosen)].copy()
            assert train.Decision_Date.nunique() == size and len(train) == size * 10
            assert train.Decision_Date.max() == dates[-1]
            assert train.Target_End_Date.max() < fit_date
            periods = chosen.to_period("M").astype("int64")
            assert np.diff(periods).tolist() == [1] * (size - 1)
            yield year, fit_date, size, train, validation.copy()
