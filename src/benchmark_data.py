from pathlib import Path

import pandas as pd


# Chemin vers le fichier CSV du benchmark
BENCHMARK_FILE = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "raw"
    / "msci_europe_netr_usd.csv"
)


def load_benchmark_data(file_path=BENCHMARK_FILE):
    """
    Importe et nettoie les données historiques du benchmark MSCI Europe
    Net Return USD téléchargées depuis Investing.com.

    Returns
    -------
    pd.DataFrame
        Historique du benchmark avec les colonnes Date et Benchmark_Level.
    """

    # Importation du CSV
    benchmark_df = pd.read_csv(
        file_path,
        thousands=","
    )

    # Conversion des dates au format américain MM/DD/YYYY
    benchmark_df["Date"] = pd.to_datetime(
        benchmark_df["Date"],
        format="%m/%d/%Y",
        errors="raise"
    )

    # Conservation des dates et des niveaux de l'indice
    benchmark_df = benchmark_df[["Date", "Price"]].copy()

    # Renommage pour identifier clairement le benchmark
    benchmark_df = benchmark_df.rename(
        columns={"Price": "Benchmark_Level"}
    )

    # Classement chronologique : de la plus ancienne à la plus récente
    benchmark_df = benchmark_df.sort_values(
        "Date"
    ).reset_index(drop=True)

    # Vérification des doublons
    if benchmark_df["Date"].duplicated().any():
        raise ValueError("Des dates dupliquées ont été détectées.")

    # Vérification des valeurs manquantes
    if benchmark_df["Benchmark_Level"].isna().any():
        raise ValueError("Des niveaux de benchmark sont manquants.")

    # Vérification des prix positifs
    if (benchmark_df["Benchmark_Level"] <= 0).any():
        raise ValueError("Des niveaux de benchmark non positifs ont été détectés.")

    return benchmark_df


def calculate_benchmark_returns(benchmark_df):
    """
    Calcule les rendements quotidiens du benchmark à partir
    des niveaux de l'indice.
    """

    benchmark_returns = benchmark_df.copy()

    benchmark_returns["Benchmark_Return"] = (
        benchmark_returns["Benchmark_Level"].pct_change()
    )

    return benchmark_returns