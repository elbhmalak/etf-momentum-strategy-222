import warnings
from datetime import date, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
import yfinance as yf


# La devise locale désigne celle du marché sous-jacent. Tous les ETF sont cotés en USD.
ETF_QUOTE_CURRENCY = "USD"
INVESTMENT_UNIVERSE = {
    "EWQ": {"country": "France", "country_code": "FR", "local_currency": "EUR"},
    "EWG": {"country": "Germany", "country_code": "DE", "local_currency": "EUR"},
    "EWN": {"country": "Netherlands", "country_code": "NL", "local_currency": "EUR"},
    "EWP": {"country": "Spain", "country_code": "ES", "local_currency": "EUR"},
    "EWI": {"country": "Italy", "country_code": "IT", "local_currency": "EUR"},
    "EWK": {"country": "Belgium", "country_code": "BE", "local_currency": "EUR"},
    "EWO": {"country": "Austria", "country_code": "AT", "local_currency": "EUR"},
    "EWU": {"country": "United Kingdom", "country_code": "GB", "local_currency": "GBP"},
    "EWL": {"country": "Switzerland", "country_code": "CH", "local_currency": "CHF"},
    "EWD": {"country": "Sweden", "country_code": "SE", "local_currency": "SEK"},
}

# Correspondance entre les tickers et les codes pays pour les visualisations.
ETF_COUNTRY_LABELS = {
    ticker: metadata["country_code"]
    for ticker, metadata in INVESTMENT_UNIVERSE.items()
}

# La dernière date fait partie de la période de collecte.
COLLECTION_START_DATE = date(1996, 1, 1)
COLLECTION_END_DATE_INCLUSIVE = date(2025, 12, 31)
COLLECTION_FREQUENCY = "daily"

# Les dates du backtest et du test hors échantillon restent provisoires
# jusqu'à la validation des historiques disponibles.
BACKTEST_TARGET_START_DATE = date(2004, 1, 1)
OUT_OF_SAMPLE_START_DATE = date(2017, 1, 1)
REBALANCING_FREQUENCY = "monthly"

# Devise de référence pour la valorisation du portefeuille.
PORTFOLIO_CURRENCY = "USD"


def download_etf_data() -> pd.DataFrame:
    """Télécharge les historiques quotidiens et les retourne par ticker et date.

    Un avertissement identifie chaque ETF en échec ou sans historique.
    Les observations obtenues sont conservées avec leurs valeurs manquantes.
    """
    price_columns = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
    output_columns = [
        "Date", "Ticker", "Country", "Local_Currency",
        "Open", "High", "Low", "Close", "Adj_Close", "Volume",
    ]
    interval = {"daily": "1d"}[COLLECTION_FREQUENCY]
    # yfinance exclut la borne de fin transmise à la requête.
    end_date = COLLECTION_END_DATE_INCLUSIVE + timedelta(days=1)
    histories = []

    # Une requête par ETF évite d'aligner les historiques sur un calendrier commun.
    for ticker, metadata in INVESTMENT_UNIVERSE.items():
        try:
            history = yf.download(
                ticker,
                start=COLLECTION_START_DATE.isoformat(),
                end=end_date.isoformat(),
                interval=interval,
                auto_adjust=False,
                keepna=True,
                progress=False,
                multi_level_index=False,
            )
        except Exception as exc:
            warnings.warn(f"{ticker} : échec du téléchargement ({exc}).", stacklevel=2)
            continue

        if history is None or history.empty:
            warnings.warn(f"{ticker} : aucune donnée renvoyée par yfinance.", stacklevel=2)
            continue

        missing_columns = [column for column in price_columns if column not in history]
        if missing_columns:
            warnings.warn(
                f"{ticker} : colonnes absentes dans la réponse ({', '.join(missing_columns)}).",
                stacklevel=2,
            )

        # Les dates proviennent uniquement de l'historique de cet ETF.
        history = (
            history.reindex(columns=price_columns)
            .rename(columns={"Adj Close": "Adj_Close"})
            .rename_axis("Date")
            .reset_index()
            .assign(
                Ticker=ticker,
                Country=metadata["country"],
                Local_Currency=metadata["local_currency"],
            )
        )
        histories.append(history[output_columns])

    if not histories:
        return pd.DataFrame(columns=output_columns)

    return pd.concat(histories, ignore_index=True).sort_values(
        ["Ticker", "Date"], ignore_index=True
    )


def audit_etf_data(etf_data: pd.DataFrame) -> pd.DataFrame:
    """Affiche les contrôles de qualité et retourne le récapitulatif par ETF."""
    summaries = []
    valid_dates_by_ticker = {}
    for ticker, metadata in INVESTMENT_UNIVERSE.items():
        history = etf_data.loc[etf_data["Ticker"].eq(ticker)]
        dates = history["Date"]
        adjusted_prices = history["Adj_Close"]
        volumes = history["Volume"]
        zero_volumes = volumes.eq(0).sum()
        observation_count = len(history)

        summaries.append({
            "Ticker": ticker,
            "Pays": metadata["country"],
            "Première date": dates.min(),
            "Dernière date": dates.max(),
            "Observations": observation_count,
            "Prix ajustés manquants": adjusted_prices.isna().sum(),
            "Prix ajustés ≤ 0": adjusted_prices.le(0).sum(),
            "Volumes manquants": volumes.isna().sum(),
            "Volumes nuls": zero_volumes,
            "Volumes nuls (%)": (
                100 * zero_volumes / observation_count if observation_count else float("nan")
            ),
            # Chaque ligne en excès pour un même couple Date-Ticker compte une fois.
            "Doublons Date-Ticker": history.duplicated(subset=["Date", "Ticker"]).sum(),
        })

        valid_prices = adjusted_prices.gt(0) & adjusted_prices.lt(float("inf"))
        valid_dates_by_ticker[ticker] = set(dates[valid_prices].dropna())

    summary = pd.DataFrame(summaries)
    missing_tickers = summary.loc[summary["Observations"].eq(0), "Ticker"]
    print("\nAudit par ETF")
    print(summary.to_string(index=False, float_format="{:.2f}".format))
    print("\nValeurs manquantes par colonne")
    print(etf_data.isna().sum().to_string())
    print("\nETF absents :", ", ".join(missing_tickers) or "aucun")

    # L'intersection des plages mesure la couverture. L'intersection des dates
    # mesure les séances où chaque ETF dispose effectivement d'un prix valide.
    date_sets = list(valid_dates_by_ticker.values())
    common_dates = set.intersection(*date_sets)
    coverage = None
    if all(date_sets):
        coverage_start = max(map(min, date_sets))
        coverage_end = min(map(max, date_sets))
        if coverage_start <= coverage_end:
            coverage = f"{coverage_start:%Y-%m-%d} au {coverage_end:%Y-%m-%d}"

    print("Période de couverture commune :", coverage or "aucune")
    print("Dates communes avec un prix ajusté valide pour chaque ETF :", len(common_dates))

    # Pour ce contrôle au pas mensuel, on cherche un cours dans le dernier
    # mois terminé avant le départ et dans le même mois un an plus tôt.
    previous_month = pd.Period(BACKTEST_TARGET_START_DATE, freq="M") - 1
    print(f"\nDisponibilité pour le momentum 12 mois au {BACKTEST_TARGET_START_DATE}")
    momentum_ready = True
    for month in (previous_month - 12, previous_month):
        month_start = month.start_time
        next_month_start = (month + 1).start_time
        last_common_date = max(
            (day for day in common_dates if month_start <= day < next_month_start),
            default=None,
        )
        if last_common_date is not None:
            print(f"{month} — dernière date commune valide : {last_common_date:%Y-%m-%d}")
            continue

        momentum_ready = False
        missing_month = [
            ticker for ticker, dates in valid_dates_by_ticker.items()
            if not any(month_start <= day < next_month_start for day in dates)
        ]
        print(f"{month} — aucune date commune valide.")
        if missing_month:
            print("ETF sans prix ajusté valide sur ce mois :", ", ".join(missing_month))

    print("Deux points mensuels communs disponibles :", "oui" if momentum_ready else "non")

    return summary


def save_etf_data(etf_data: pd.DataFrame, audit_summary: pd.DataFrame) -> None:
    """Crée le CSV des prix et publie le rapport d'audit par remplacement atomique."""
    for label, frame in (("Données financières", etf_data), ("Récapitulatif d'audit", audit_summary)):
        if frame.empty:
            raise ValueError(f"{label} : tableau vide.")
        missing_tickers = sorted(set(INVESTMENT_UNIVERSE).difference(frame["Ticker"]))
        if missing_tickers:
            raise ValueError(f"{label} : ETF absents ({', '.join(missing_tickers)}).")

    # Le chemin dépend de l'emplacement du module et fonctionne depuis tout dossier courant.
    raw_dir = Path(__file__).resolve().parents[1] / "data" / "raw"
    prices_path = raw_dir / "etf_prices_daily.csv"
    audit_path = raw_dir / "etf_data_audit.csv"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Réserver le fichier des prix avant toute écriture du rapport d'audit.
    try:
        prices_stream = prices_path.open("x", encoding="utf-8", newline="")
    except FileExistsError as exc:
        raise FileExistsError(f"Le fichier des prix existe déjà : {prices_path}") from exc

    temporary_audit_path = None
    try:
        with prices_stream:
            etf_data.to_csv(prices_stream, index=False)
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=raw_dir,
            prefix=".etf_data_audit-", suffix=".tmp", delete=False,
        ) as audit_stream:
            temporary_audit_path = Path(audit_stream.name)
            audit_summary.to_csv(audit_stream, index=False)

        # Le fichier temporaire est fermé et se trouve dans le même dossier.
        temporary_audit_path.replace(audit_path)
    except BaseException:
        # En cas d'échec, retirer les fichiers créés par cette tentative.
        if temporary_audit_path is not None:
            temporary_audit_path.unlink(missing_ok=True)
        prices_path.unlink(missing_ok=True)
        raise

    for path in (prices_path, audit_path):
        print("Fichier sauvegardé :", path)


if __name__ == "__main__":
    etf_data = download_etf_data()
    print("Premières observations")
    print(etf_data.head().to_string(index=False))
    print(f"Dimensions du DataFrame : {etf_data.shape}")
    print("Tickers récupérés :", ", ".join(etf_data["Ticker"].unique()) or "aucun")
    audit_summary = audit_etf_data(etf_data)
    save_etf_data(etf_data, audit_summary)
