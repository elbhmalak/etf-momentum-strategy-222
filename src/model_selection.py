"""Bounded nested temporal selection for the fixed monthly relative-return task."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor

from .prediction import MACRO_FEATURES, FINANCE_FEATURES, XGB_PARAMETERS, expanding_splits


def regularized_xgb_candidates():
    """Predeclared candidates; no parameter is selected using outer validation."""
    settings = [
        ("C0_reference", 2, 200, 10, 10.0),
        ("C1_stump_50", 1, 50, 20, 25.0),
        ("C2_stump_100_strong", 1, 100, 40, 100.0),
        ("C3_depth2_50", 2, 50, 20, 25.0),
        ("C4_depth2_100_l2", 2, 100, 20, 100.0),
        ("C5_depth2_100_strong", 2, 100, 40, 100.0),
        ("C6_depth2_50_strong", 2, 50, 40, 100.0),
    ]
    return {name: {**XGB_PARAMETERS, "max_depth": depth, "n_estimators": trees,
                   "min_child_weight": child, "reg_lambda": penalty}
            for name, depth, trees, child, penalty in settings}


def nested_inner_splits(outer_train, outer_fit_date):
    """Annual expanding inner folds, entirely inside realized outer training data."""
    outer_fit_date = pd.Timestamp(outer_fit_date)
    if not outer_train.Target_End_Date.lt(outer_fit_date).all():
        raise ValueError("Outer training labels cross the fit boundary.")
    for year in range(2004, outer_fit_date.year):
        fit_date = pd.Timestamp(year, 1, 1)
        train = outer_train.loc[outer_train.Decision_Date.lt(fit_date)
                                & outer_train.Target_End_Date.lt(fit_date)].copy()
        validation = outer_train.loc[outer_train.Decision_Date.ge(fit_date)
            & outer_train.Decision_Date.lt(pd.Timestamp(year + 1, 1, 1))].copy()
        if train.Decision_Date.nunique() < 36 or validation.empty:
            continue
        assert train.Target_End_Date.max() < fit_date <= validation.Decision_Date.min()
        assert validation.Target_End_Date.max() < outer_fit_date
        for frame in (train, validation):
            assert frame.groupby("Decision_Date").size().eq(10).all()
        yield year, fit_date, train, validation


def _scaled_frames(train, validation, features):
    scaler = StandardScaler().fit(train[features])
    assert scaler.n_samples_seen_ == len(train)
    np.testing.assert_allclose(scaler.mean_, train[features].mean())
    return scaler, pd.DataFrame(scaler.transform(train[features]), columns=features, index=train.index), pd.DataFrame(
        scaler.transform(validation[features]), columns=features, index=validation.index)


def _center(values, frame):
    score = pd.Series(np.asarray(values, dtype=float), index=frame.index)
    score -= score.groupby(frame.Decision_Date).transform("mean")
    np.testing.assert_allclose(score.groupby(frame.Decision_Date).sum(), 0, atol=1e-12)
    return score


def _score_inner(frame, score):
    work = frame[["Decision_Date", "Relative_Return_1M"]].assign(Prediction=score)
    rows = []
    for date, month in work.groupby("Decision_Date"):
        defined = month.Prediction.nunique() > 1 and month.Relative_Return_1M.nunique() > 1
        rows.append({"Decision_Date": date,
            "Rank_IC": month.Prediction.corr(month.Relative_Return_1M, method="spearman") if defined else np.nan,
            "Pearson_IC": month.Prediction.corr(month.Relative_Return_1M, method="pearson") if defined else np.nan,
            "MSE": ((month.Prediction - month.Relative_Return_1M) ** 2).mean(),
            "Zero_MSE": (month.Relative_Return_1M ** 2).mean()})
    return pd.DataFrame(rows)


def choose_candidate(scores, candidates):
    """Maximize equal-date Rank IC; exact ties favor simpler/stronger models."""
    best = scores.Selection_Rank_IC.max()
    tied = scores.loc[np.isclose(scores.Selection_Rank_IC, best, atol=1e-12, rtol=0)]
    def complexity(name):
        p = candidates[name]
        return (p["max_depth"], p["n_estimators"], -p["min_child_weight"], -p["reg_lambda"], name)
    return min(tied.Candidate, key=complexity)


def run_nested_expanding(panel, progress=None):
    """Seven outer folds, annual inner selection, seven fixed candidates/family."""
    candidates = regularized_xgb_candidates()
    feature_sets = {"Macro": MACRO_FEATURES, "Finance": FINANCE_FEATURES,
                    "Macro + Finance": MACRO_FEATURES + FINANCE_FEATURES}
    selection_rows, search_rows, inner_month_parts, boundary_rows, predictions_parts = [], [], [], [], []
    outer_models = {}
    for year, fit_date, outer_train, outer_validation in expanding_splits(panel):
        inner_folds = list(nested_inner_splits(outer_train, fit_date))
        assert len(inner_folds) >= 2
        for inner_year, inner_fit, train, val in inner_folds:
            boundary_rows.append({"Outer_Fold": year, "Inner_Fold": inner_year, "Inner_Fit": inner_fit,
                "Train_Months": train.Decision_Date.nunique(), "Last_Train_Target": train.Target_End_Date.max(),
                "Validation_Months": val.Decision_Date.nunique(), "First_Validation": val.Decision_Date.min(),
                "Last_Validation_Target": val.Target_End_Date.max(), "Outer_Fit": fit_date})
        family_models = {}
        for family, features in feature_sets.items():
            cache = []
            for inner_year, inner_fit, train, val in inner_folds:
                scaler, x_train, x_val = _scaled_frames(train, val, features)
                cache.append((inner_year, train, val, x_train, x_val))
            family_results = []
            for candidate, parameters in candidates.items():
                parts = []
                for inner_year, train, val, x_train, x_val in cache:
                    model = XGBRegressor(**parameters).fit(x_train, train.Relative_Return_1M)
                    score = _center(model.predict(x_val), val)
                    metrics = _score_inner(val, score).assign(Inner_Fold=inner_year)
                    parts.append(metrics)
                months = pd.concat(parts, ignore_index=True)
                assert not months.Decision_Date.duplicated().any()
                # A constant prediction supplies no ranking. Neutral 0 is used ONLY
                # for selection to avoid rewarding candidates that skip difficult dates.
                result = {"Outer_Fold": year, "Family": family, "Candidate": candidate,
                    "Selection_Rank_IC": months.Rank_IC.fillna(0).mean(),
                    "Defined_Rank_IC": months.Rank_IC.mean(), "Pearson_IC": months.Pearson_IC.mean(),
                    "Defined_Months": months.Rank_IC.notna().sum(), "Inner_Months": len(months),
                    "Inner_Folds": len(inner_folds), "RMSE_pp": np.sqrt(months.MSE.mean()) * 100,
                    "R2_vs_Zero": 1 - months.MSE.sum() / months.Zero_MSE.sum()}
                family_results.append(result)
                inner_month_parts.append(months.assign(Outer_Fold=year, Family=family, Candidate=candidate))
            results = pd.DataFrame(family_results)
            selected = choose_candidate(results, candidates)
            search_rows.extend(family_results)
            best = results.loc[results.Candidate.eq(selected)].iloc[0].to_dict()
            selection_rows.append({**best, **{key: candidates[selected][key] for key in
                ["max_depth", "n_estimators", "min_child_weight", "reg_lambda"]}})
            scaler, x_train, x_val = _scaled_frames(outer_train, outer_validation, features)
            models = {}
            for candidate in {selected, "C0_reference"}:
                models[candidate] = XGBRegressor(**candidates[candidate]).fit(x_train, outer_train.Relative_Return_1M)
            family_models[f"XGBoost {family} optimisé"] = (scaler, models[selected], features)
            family_models[f"XGBoost {family} fixe"] = (scaler, models["C0_reference"], features)
        features = feature_sets["Macro + Finance"]
        scaler, x_train, x_val = _scaled_frames(outer_train, outer_validation, features)
        ridge = Ridge(alpha=1.0).fit(x_train, outer_train.Relative_Return_1M)
        family_models["Ridge Macro + Finance"] = (scaler, ridge, features)
        outer_models[year] = family_models
        for sample, frame in [("Training", outer_train), ("Validation", outer_validation)]:
            predictions = frame[["Decision_Date", "Target_End_Date", "Ticker", "Country", "Relative_Return_1M", "Momentum_Z"]].copy()
            predictions["Fold"], predictions["Sample"] = year, sample
            for name, (scaler, model, features) in family_models.items():
                x = pd.DataFrame(scaler.transform(frame[features]), columns=features, index=frame.index)
                predictions[name] = _center(model.predict(x), frame)
            predictions["Zéro (EW)"] = 0.0
            predictions["Moyenne relative par pays"] = predictions.Country.map(outer_train.groupby("Country").Relative_Return_1M.mean())
            predictions_parts.append(predictions)
        if progress:
            chosen = {row["Family"]: row["Candidate"] for row in selection_rows if row["Outer_Fold"] == year}
            progress(f"Outer fold {year} complete; selected: {chosen}")
    predictions = pd.concat(predictions_parts, ignore_index=True)
    oof = predictions.loc[predictions.Sample.eq("Validation")]
    assert len(oof) == 830 and not oof.duplicated(["Decision_Date", "Ticker"]).any()
    assert oof.Target_End_Date.max() < pd.Timestamp("2013-01-01")
    return {"predictions": predictions, "selection": pd.DataFrame(selection_rows),
            "search": pd.DataFrame(search_rows), "inner_months": pd.concat(inner_month_parts, ignore_index=True),
            "boundaries": pd.DataFrame(boundary_rows), "models": outer_models}
