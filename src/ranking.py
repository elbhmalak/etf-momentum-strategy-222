"""Fixed, grouped learning-to-rank experiments and ranking-only diagnostics."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRanker

from .prediction import MACRO_FEATURES, FINANCE_FEATURES, expanding_splits

RANKER_PARAMETERS = dict(
    objective="rank:pairwise", n_estimators=100, max_depth=2, learning_rate=0.03,
    min_child_weight=20, reg_lambda=100.0, reg_alpha=0.0,
    subsample=1.0, colsample_bytree=1.0, tree_method="hist", random_state=42, n_jobs=1,
    lambdarank_pair_method="topk", lambdarank_num_pair_per_sample=10,
)


def ranking_training_data(frame, features):
    """Sort complete date queries and map future returns to ordered integer grades."""
    ordered = frame.sort_values(["Decision_Date", "Ticker"]).copy()
    assert not ordered.duplicated(["Decision_Date", "Ticker"]).any()
    assert ordered.groupby("Decision_Date").size().eq(10).all()
    assert np.isfinite(ordered[features + ["Relative_Return_1M"]]).all().all()
    # Equal returns receive equal relevance. Without ties, grades run from 0 to 9.
    labels = ordered.groupby("Decision_Date").Relative_Return_1M.rank(method="dense", ascending=True).sub(1).astype(int)
    qid = pd.factorize(ordered.Decision_Date, sort=True)[0].astype(np.uint32)
    assert np.all(qid[1:] >= qid[:-1])
    assert np.all(np.unique(qid, return_counts=True)[1] == 10)
    assert labels.between(0, 9).all()
    for _, rows in ordered.assign(Relevance=labels).groupby("Decision_Date"):
        ordered_labels = rows.sort_values("Relative_Return_1M").Relevance.to_numpy()
        assert np.all(np.diff(ordered_labels) >= 0)
        assert rows.groupby("Relative_Return_1M").Relevance.nunique().eq(1).all()
    return ordered, labels, qid


def run_ranker_expanding(panel, progress=None):
    """One fixed regularized pairwise configuration; no hyperparameter selection."""
    feature_sets = {"Macro": MACRO_FEATURES, "Finance": FINANCE_FEATURES,
                    "Macro + Finance": MACRO_FEATURES + FINANCE_FEATURES}
    prediction_parts, model_store, query_rows = [], {}, []
    for year, fit_date, train, validation in expanding_splits(panel):
        models = {}
        for family, features in feature_sets.items():
            ordered, relevance, qid = ranking_training_data(train, features)
            assert ordered.Target_End_Date.max() < fit_date
            scaler = StandardScaler().fit(ordered[features])
            assert scaler.n_samples_seen_ == len(ordered)
            np.testing.assert_allclose(scaler.mean_, ordered[features].mean())
            x = pd.DataFrame(scaler.transform(ordered[features]), columns=features, index=ordered.index)
            ranker = XGBRanker(**RANKER_PARAMETERS)
            ranker.fit(x, relevance, qid=qid, verbose=False)
            models[f"Ranker {family}"] = (scaler, ranker, features)
            query_rows.append({"Fold": year, "Family": family, "Fit_Date": fit_date,
                "Training_Queries": len(np.unique(qid)), "Rows": len(train), "Query_Size": 10,
                "Min_Label": relevance.min(), "Max_Label": relevance.max(),
                "Last_Train_Target": train.Target_End_Date.max(), "Last_Validation_Target": validation.Target_End_Date.max()})
        model_store[year] = models
        for sample, frame in [("Training", train), ("Validation", validation)]:
            predictions = frame[["Decision_Date", "Target_End_Date", "Ticker", "Country", "Relative_Return_1M", "Momentum_Z"]].copy()
            predictions["Fold"], predictions["Sample"] = year, sample
            for name, (scaler, model, features) in models.items():
                x = pd.DataFrame(scaler.transform(frame[features]), columns=features, index=frame.index)
                predictions[name] = model.predict(x).astype(float)
                assert np.isfinite(predictions[name]).all()
            prediction_parts.append(predictions)
        if progress:
            progress(f"Ranker fold {year}: {len(train)//10} training queries; {len(validation)//10} external dates")
    predictions = pd.concat(prediction_parts, ignore_index=True)
    oof = predictions.loc[predictions.Sample.eq("Validation")]
    assert len(oof) == 830 and not oof.duplicated(["Decision_Date", "Ticker"]).any()
    assert predictions.Target_End_Date.max() < pd.Timestamp("2013-01-01")
    return predictions, pd.DataFrame(query_rows), model_store


def tail_weights(scores, count=3, highest=True):
    """Equal-weight top/bottom count; split cutoff ties without ticker bias.

    If all ten scores tie, both portfolios hold every ETF at 10%, hence spread=0.
    Returns are never passed to this selection function.
    """
    scores = pd.Series(scores, dtype=float)
    if not np.isfinite(scores).all() or not 1 <= count <= len(scores):
        raise ValueError("Invalid scores or portfolio size")
    weights = pd.Series(0.0, index=scores.index)
    remaining = float(count)
    for value in sorted(scores.unique(), reverse=highest):
        members = scores.eq(value)
        slots = min(remaining, float(members.sum()))
        weights.loc[members] = slots / members.sum() / count
        remaining -= slots
        if remaining <= 0:
            break
    np.testing.assert_allclose(weights.sum(), 1)
    return weights


def ranking_monthly_diagnostics(predictions, signals, tail_count=3):
    """IC and realized top-minus-bottom return; no score-to-return regression metrics."""
    rows = []
    for date, month in predictions.groupby("Decision_Date"):
        assert len(month) == 10
        target = month.Relative_Return_1M
        for name, column in signals.items():
            score = month[column]
            assert np.isfinite(score).all() and np.isfinite(target).all()
            defined = score.nunique() > 1 and target.nunique() > 1
            top, bottom = tail_weights(score, tail_count, True), tail_weights(score, tail_count, False)
            rows.append({"Decision_Date": date, "Signal": name,
                "Pearson": score.corr(target, method="pearson") if defined else np.nan,
                "Rank_IC": score.corr(target, method="spearman") if defined else np.nan,
                "Top_Relative_pp": (top * target).sum() * 100,
                "Bottom_Relative_pp": (bottom * target).sum() * 100,
                "Spread_pp": ((top - bottom) * target).sum() * 100,
                "Distinct_Scores": score.nunique()})
    return pd.DataFrame(rows)


def summarize_ranking_diagnostics(detail):
    """Equal-date summaries; constant scores remain undefined for IC, not zero."""
    return detail.groupby("Signal").agg(
        Months=("Decision_Date", "size"), Defined_IC_Months=("Rank_IC", "count"),
        Mean_Pearson=("Pearson", "mean"), Mean_Rank_IC=("Rank_IC", "mean"),
        Median_Rank_IC=("Rank_IC", "median"),
        Positive_Rank_Pct=("Rank_IC", lambda s: s.dropna().gt(0).mean() * 100),
        Mean_Spread_pp=("Spread_pp", "mean"), Median_Spread_pp=("Spread_pp", "median"),
        Positive_Spread_Pct=("Spread_pp", lambda s: s.gt(0).mean() * 100))


def circular_block_intervals(values, block_length=6, repetitions=2000, seed=42):
    """Joint date-block percentile intervals, retaining calendar rows with missing IC.

    Each column is a model/metric. Undefined IC are omitted within a resample,
    not removed from the calendar before sampling. The estimand is conditional
    on defined dates for those columns. Resampling indices are shared by columns.
    """
    if len(values) < block_length or block_length < 1:
        raise ValueError("Invalid block length")
    array = values.to_numpy(dtype=float)
    finite = np.isfinite(array)
    n = len(values)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(repetitions, int(np.ceil(n / block_length))))
    indices = ((starts[:, :, None] + np.arange(block_length)) % n).reshape(repetitions, -1)[:, :n]
    sampled = array[indices]
    counts = np.isfinite(sampled).sum(axis=1)
    boot_means = np.divide(np.nansum(sampled, axis=1), counts,
                           out=np.full(counts.shape, np.nan, dtype=float), where=counts > 0)
    rows = []
    for column, name in enumerate(values.columns):
        valid = boot_means[:, column][np.isfinite(boot_means[:, column])]
        observed = array[finite[:, column], column]
        rows.append({"Key": name, "Block_Months": block_length, "Defined_Months": len(observed),
            "Mean": observed.mean() if len(observed) else np.nan,
            "Lower_95": np.quantile(valid, 0.025) if len(valid) else np.nan,
            "Upper_95": np.quantile(valid, 0.975) if len(valid) else np.nan,
            "Valid_Replicates": len(valid)})
    return pd.DataFrame(rows)
