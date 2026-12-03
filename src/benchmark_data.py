from pathlib import Path
import pandas as pd


BENCHMARK_FILE = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "raw"
    / "msci_europe_netr_usd_bloomberg.xlsx"
)

BENCHMARK_SHEET = "MSCI Europe Daily TR Net USD"


def load_benchmark_data(file_path=BENCHMARK_FILE):

    benchmark_df = pd.read_excel(
        file_path,
        sheet_name=BENCHMARK_SHEET,
        skiprows=6,
        usecols=["Date", "PX_LAST"]
    )

    # Keep only the date and index level
    benchmark_df = benchmark_df.rename(
        columns={"PX_LAST": "Benchmark_Level"}
    )

    # Ensure correct data types
    benchmark_df["Date"] = pd.to_datetime(
        benchmark_df["Date"],
        errors="raise"
    )

    benchmark_df["Benchmark_Level"] = pd.to_numeric(
        benchmark_df["Benchmark_Level"],
        errors="raise"
    )

    # Sort observations chronologically
    benchmark_df = (
        benchmark_df
        .sort_values("Date")
        .reset_index(drop=True)
    )

    # Data quality checks
    if benchmark_df["Date"].duplicated().any():
        raise ValueError("Duplicate benchmark dates detected.")

    if benchmark_df["Benchmark_Level"].isna().any():
        raise ValueError("Missing benchmark levels detected.")

    if (benchmark_df["Benchmark_Level"] <= 0).any():
        raise ValueError("Non-positive benchmark levels detected.")

    return benchmark_df


def calculate_benchmark_returns(benchmark_df):

    benchmark_returns = benchmark_df.copy()

    benchmark_returns["Benchmark_Return"] = (
        benchmark_returns["Benchmark_Level"].pct_change()
    )

    return benchmark_returns