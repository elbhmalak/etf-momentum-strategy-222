
from pathlib import Path
from io import StringIO

import pandas as pd
import requests
import json

# ==================================================
# 1. CONFIGURATION GENERALE
# ==================================================

START_DATE = "1999-01"
END_DATE = "2025-12"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

BIS_URL = "https://stats.bis.org/api/v1/data/WS_CBPOL"

POLICY_RATES = {
    "XM": "Euro Area",
    "GB": "United Kingdom",
    "CH": "Switzerland",
    "SE": "Sweden",
}

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"

LONG_TERM_RATES = {
    "France": "IRLTLT01FRM156N",
    "Germany": "IRLTLT01DEM156N",
    "Netherlands": "IRLTLT01NLM156N",
    "Spain": "IRLTLT01ESM156N",
    "Italy": "IRLTLT01ITM156N",
    "Belgium": "IRLTLT01BEM156N",
    "Austria": "IRLTLT01ATM156N",
    "United Kingdom": "IRLTLT01GBM156N",
    "Switzerland": "IRLTLT01CHM156N",
    "Sweden": "IRLTLT01SEM156N",
}

# Inflation data configuration

CPI_START_DATE = "1998-01"

HICP_SERIES = {
    "France": "CP0000FRM086NEST",
    "Germany": "CP0000DEM086NEST",
    "Netherlands": "CP0000NLM086NEST",
    "Spain": "CP0000ESM086NEST",
    "Italy": "CP0000ITM086NEST",
    "Belgium": "CP0000BEM086NEST",
    "Austria": "CP0000ATM086NEST",
    "Sweden": "CP0000SEM086NEST",
}

UK_CPI_FILE = RAW_DATA_DIR / "macro_cpi_uk_ons.csv"
CH_CPI_FILE = RAW_DATA_DIR / "macro_cpi_ch_ofs.xlsx"

# Industrial production configuration

INDUSTRIAL_PRODUCTION_SERIES = {
    "France": "FRAPRINTO01GYSAM",
    "Netherlands": "NLDPRINTO01GYSAM",
    "Spain": "ESPPRINTO01GYSAM",
    "Italy": "ITAPRINTO01GYSAM",
    "Belgium": "BELPRINTO01GYSAM",
    "Austria": "AUTPRINTO01GYSAM",
    "United Kingdom": "GBRPRINTO01GYSAM",
    "Sweden": "SWEPRINTO01GYSAM",
}

CH_IP_SERIES = "PRINTO01CHQ659S"

EUROSTAT_IP_URL = (
    "https://ec.europa.eu/eurostat/api/"
    "dissemination/statistics/1.0/data/sts_inpr_m"
)

# Exchange rates configuration

EXCHANGE_RATE_SERIES = {
    "EUR": "EXUSEU",
    "GBP": "EXUSUK",
    "CHF": "EXSZUS",
    "SEK": "EXSDUS",
}

INVERTED_CURRENCIES = {"CHF", "SEK"}

# VSTOXX configuration


VSTOXX_START_DATE = "2000-01"

VSTOXX_FILE = (
    RAW_DATA_DIR / "macro_vstoxx_bloomberg.xlsx"
)

VSTOXX_SHEET = "Table Data"
VSTOXX_SERIES_ID = "V2X Index"

# Unemployment configuration

UNEMPLOYMENT_SERIES = {
    "France": "LRHUTTTTFRM156S",
    "Germany": "LRHUTTTTDEM156S",
    "Netherlands": "LRHUTTTTNLM156S",
    "Spain": "LRHUTTTTESM156S",
    "Italy": "LRHUTTTTITM156S",
    "Belgium": "LRHUTTTTBEM156S",
    "Austria": "LRHUTTTTATM156S",
    "United Kingdom": "LRHUTTTTGBM156S",
    "Sweden": "LRHUTTTTSEM156S",
}

CH_UNEMPLOYMENT_FILE = (
    RAW_DATA_DIR / "macro_unemployment_ch_ofs.json"
)

# Real GDP configuration

GDP_SERIES = {
    "France": "FRAGDPRQPSMEI",
    "Germany": "DEUGDPRQPSMEI",
    "Netherlands": "NLDGDPRQPSMEI",
    "Spain": "ESPGDPRQPSMEI",
    "Italy": "ITAGDPRQPSMEI",
    "Belgium": "BELGDPRQPSMEI",
    "Austria": "AUTGDPRQPSMEI",
    "United Kingdom": "GBRGDPRQPSMEI",
    "Switzerland": "CHEGDPRQPSMEI",
    "Sweden": "SWEGDPRQPSMEI",
}
# ==================================================
# 2. COLLECTE DES TAUX DIRECTEURS - BIS
# ==================================================

def collect_policy_rates():
    """Download monthly central bank policy rates from BIS."""

    all_data = []

    for code, country in POLICY_RATES.items():

        print(f"Downloading policy rates: {country}...")

        url = f"{BIS_URL}/M.{code}"

        params = {
            "startPeriod": START_DATE,
            "endPeriod": END_DATE,
            "format": "csvfile",
        }

        response = requests.get(
            url,
            params=params,
            timeout=60
        )

        response.raise_for_status()

        df = pd.read_csv(StringIO(response.text))

        df["Country"] = country

        all_data.append(df)

    policy_rates = pd.concat(all_data, ignore_index=True)

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    output_path = RAW_DATA_DIR / "macro_policy_rates.csv"

    policy_rates.to_csv(output_path, index=False)

    print("\nPolicy rates successfully collected.")
    print(f"File saved to: {output_path}")

    return policy_rates


# ==================================================
# COLLECTE DES TAUX SOUVERAINS A 10 ANS - FRED
# ==================================================

def collect_long_term_rates():
    """Download monthly 10-year government bond yields."""

    all_data = []

    for country, series_id in LONG_TERM_RATES.items():

        print(f"Downloading long-term rates: {country}...")

        params = {
            "id": series_id,
            "cosd": f"{START_DATE}-01",
            "coed": f"{END_DATE}-31",
        }

        response = requests.get(
            FRED_URL,
            params=params,
            timeout=60
        )

        response.raise_for_status()

        df = pd.read_csv(StringIO(response.text))

        df = df.rename(columns={
            "observation_date": "Date",
            series_id: "Long_Term_Rate"
        })

        df["Country"] = country
        df["Series_ID"] = series_id
        df["Source"] = "OECD via FRED"

        df["Long_Term_Rate"] = pd.to_numeric(
            df["Long_Term_Rate"],
            errors="coerce"
        )

        all_data.append(df)

    long_term_rates = pd.concat(all_data, ignore_index=True)

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    output_path = RAW_DATA_DIR / "macro_long_term_rates.csv"

    long_term_rates.to_csv(output_path, index=False)

    print("\nLong-term rates successfully collected.")
    print(f"File saved to: {output_path}")

    return long_term_rates


# ==================================================
# COLLECTE DES INDICES DE PRIX - FRED, ONS, OFS
# ==================================================

def collect_inflation():
    """Collect monthly consumer price indices for ten countries."""

    all_data = []

    # 1. HICP - Eight EU countries via FRED

    for country, series_id in HICP_SERIES.items():

        print(f"Downloading HICP: {country}...")

        params = {
            "id": series_id,
            "cosd": f"{CPI_START_DATE}-01",
            "coed": f"{END_DATE}-31",
        }

        response = requests.get(
            FRED_URL,
            params=params,
            timeout=60
        )

        response.raise_for_status()

        df = pd.read_csv(StringIO(response.text))

        df = df.rename(columns={
            "observation_date": "Date",
            series_id: "Price_Index"
        })

        df["Country"] = country
        df["Indicator"] = "HICP"
        df["Series_ID"] = series_id
        df["Source"] = "Eurostat via FRED"

        all_data.append(df)

    # 2. United Kingdom - ONS national CPI

    print("Reading CPI: United Kingdom...")

    uk = pd.read_csv(
        UK_CPI_FILE,
        skiprows=8,
        header=None,
        names=["Date", "Price_Index"],
        encoding="utf-8-sig"
    )

    # Keep monthly observations only
    uk = uk[
        uk["Date"].str.fullmatch(r"\d{4} [A-Z]{3}", na=False)
    ].copy()

    uk["Date"] = pd.to_datetime(
        uk["Date"],
        format="%Y %b",
        errors="coerce"
    )

    uk["Country"] = "United Kingdom"
    uk["Indicator"] = "CPI"
    uk["Series_ID"] = "D7BT"
    uk["Source"] = "ONS"

    all_data.append(uk)

    # 3. Switzerland - OFS national CPI

    print("Reading CPI: Switzerland...")

    ch = pd.read_excel(
        CH_CPI_FILE,
        sheet_name="Index_m",
        skiprows=4,
        header=None,
        usecols=[0, 5]
    )

    ch.columns = ["Date", "Price_Index"]

    ch["Country"] = "Switzerland"
    ch["Indicator"] = "CPI"
    ch["Series_ID"] = "May 1993 = 100"
    ch["Source"] = "OFS"

    all_data.append(ch)

    # 4. Combine and harmonise data

    inflation = pd.concat(all_data, ignore_index=True)

    inflation["Date"] = pd.to_datetime(
        inflation["Date"],
        format="mixed",
        errors="coerce"
    )

    inflation["Price_Index"] = pd.to_numeric(
        inflation["Price_Index"],
        errors="coerce"
    )

    inflation = inflation[
        inflation["Date"].between(
            pd.Timestamp("1998-01-01"),
            pd.Timestamp("2025-12-31")
        )
    ].copy()

    inflation = inflation.sort_values(
        ["Country", "Date"]
    ).reset_index(drop=True)

    inflation["Date"] = inflation["Date"].dt.strftime("%Y-%m-%d")

    # 5. Save data

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    output_path = RAW_DATA_DIR / "macro_inflation.csv"

    inflation.to_csv(output_path, index=False)

    print("\nInflation data successfully collected.")
    print(f"File saved to: {output_path}")

    return inflation


# ==================================================
# COLLECTE DE LA PRODUCTION INDUSTRIELLE
# ==================================================

def collect_industrial_production():
    """Collect year-on-year industrial production growth."""

    all_data = []

    # 1. Monthly growth - Eight countries via FRED

    for country, series_id in INDUSTRIAL_PRODUCTION_SERIES.items():

        print(f"Downloading industrial production: {country}...")

        params = {
            "id": series_id,
            "cosd": f"{START_DATE}-01",
            "coed": f"{END_DATE}-31",
        }

        response = requests.get(
            FRED_URL,
            params=params,
            timeout=60
        )

        response.raise_for_status()

        df = pd.read_csv(StringIO(response.text))

        df = df.rename(columns={
            "observation_date": "Date",
            series_id: "IP_Growth_YoY"
        })

        df["Country"] = country
        df["Frequency"] = "Monthly"
        df["Series_ID"] = series_id
        df["Source"] = "OECD via FRED"

        all_data.append(df)

    # 2. Germany - Eurostat monthly index

    print("Downloading industrial production: Germany...")

    params = {
        "lang": "EN",
        "freq": "M",
        "indic_bt": "PRD",
        "nace_r2": "B-D",
        "s_adj": "SCA",
        "unit": "I21",
        "geo": "DE",
        "sinceTimePeriod": "1998-01",
        "untilTimePeriod": END_DATE
    }

    response = requests.get(
        EUROSTAT_IP_URL,
        params=params,
        timeout=60
    )

    response.raise_for_status()

    data = response.json()

    periods = data["dimension"]["time"]["category"]["index"]
    values = data.get("value", {})

    de = pd.DataFrame([
        {
            "Date": date,
            "IP_Index": values.get(str(index))
        }
        for date, index in periods.items()
    ])

    de["Date"] = pd.to_datetime(
        de["Date"], format="%Y-%m"
    )

    de["IP_Index"] = pd.to_numeric(
        de["IP_Index"], errors="coerce"
    )

    de = de.sort_values("Date")

    # Ensure a complete monthly calendar

    de = de.set_index("Date").asfreq("MS")

    # Calculate annual growth

    de["IP_Growth_YoY"] = (
        de["IP_Index"].pct_change(
            periods=12,
            fill_method=None
        ) * 100
    )

    de = de.reset_index()

    de = de[
        de["Date"] >= pd.Timestamp(f"{START_DATE}-01")
    ].copy()

    de["Country"] = "Germany"
    de["Frequency"] = "Monthly"
    de["Series_ID"] = "sts_inpr_m"
    de["Source"] = "Eurostat"

    all_data.append(de)

    # 3. Switzerland - Quarterly growth via FRED

    print("Downloading industrial production: Switzerland...")

    params = {
        "id": CH_IP_SERIES,
        "cosd": f"{START_DATE}-01",
        "coed": f"{END_DATE}-31"
    }

    response = requests.get(
        FRED_URL,
        params=params,
        timeout=60
    )

    response.raise_for_status()

    ch = pd.read_csv(StringIO(response.text))

    ch = ch.rename(columns={
        "observation_date": "Date",
        CH_IP_SERIES: "IP_Growth_YoY"
    })

    ch["Country"] = "Switzerland"
    ch["Frequency"] = "Quarterly"
    ch["Series_ID"] = CH_IP_SERIES
    ch["Source"] = "OECD via FRED"

    all_data.append(ch)

    # 4. Combine and harmonise data

    industrial_production = pd.concat(
        all_data, ignore_index=True
    )

    industrial_production["Date"] = pd.to_datetime(
        industrial_production["Date"],
        format="mixed",
        errors="raise"
    )

    industrial_production["IP_Growth_YoY"] = pd.to_numeric(
        industrial_production["IP_Growth_YoY"],
        errors="coerce"
    )

    industrial_production = industrial_production[
        [
            "Date",
            "Country",
            "IP_Growth_YoY",
            "Frequency",
            "Series_ID",
            "Source"
        ]
    ]

    industrial_production = industrial_production.sort_values(
        ["Country", "Date"]
    ).reset_index(drop=True)

    industrial_production["Date"] = (
        industrial_production["Date"].dt.strftime("%Y-%m-%d")
    )

    # 5. Save data

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    output_path = RAW_DATA_DIR / "macro_industrial_production.csv"

    industrial_production.to_csv(output_path, index=False)

    print("\nIndustrial production successfully collected.")
    print(f"File saved to: {output_path}")

    return industrial_production


# ==================================================
# COLLECTE DES TAUX DE CHANGE - FRED
# ==================================================

def collect_exchange_rates():
    """Collect and harmonise monthly exchange rates against USD."""

    all_data = []

    for currency, series_id in EXCHANGE_RATE_SERIES.items():

        print(f"Downloading exchange rates: {currency}...")

        params = {
            "id": series_id,
            "cosd": f"{START_DATE}-01",
            "coed": f"{END_DATE}-31",
        }

        response = requests.get(
            FRED_URL,
            params=params,
            timeout=60
        )

        response.raise_for_status()

        df = pd.read_csv(StringIO(response.text))

        df = df.rename(columns={
            "observation_date": "Date",
            series_id: "Original_Rate"
        })

        df["Original_Rate"] = pd.to_numeric(
            df["Original_Rate"],
            errors="coerce"
        )

        # Check that exchange rates are strictly positive

        if (df["Original_Rate"] <= 0).any():
            raise ValueError(f"Invalid exchange rate: {currency}")

        # Harmonise quotation: USD per unit of foreign currency

        if currency in INVERTED_CURRENCIES:

            df["USD_Per_Currency"] = 1 / df["Original_Rate"]
            df["Original_Quotation"] = f"{currency} per USD"

        else:

            df["USD_Per_Currency"] = df["Original_Rate"]
            df["Original_Quotation"] = f"USD per {currency}"

        df["Currency"] = currency
        df["Series_ID"] = series_id
        df["Frequency"] = "Monthly"
        df["Source"] = "Federal Reserve via FRED"

        all_data.append(df)

    exchange_rates = pd.concat(
        all_data, ignore_index=True
    )

    exchange_rates = exchange_rates.sort_values(
        ["Currency", "Date"]
    ).reset_index(drop=True)

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    output_path = RAW_DATA_DIR / "macro_exchange_rates.csv"

    exchange_rates.to_csv(output_path, index=False)

    print("\nExchange rates successfully collected.")
    print(f"File saved to: {output_path}")

    return exchange_rates


# ==================================================
# COLLECTE DU VSTOXX - STOXX
# ==================================================


# ==================================================
# COLLECTE DU VSTOXX - BLOOMBERG
# ==================================================

def collect_vstoxx():
    """Read daily Bloomberg VSTOXX and compute monthly indicators."""

    print("Reading VSTOXX Bloomberg data...")

    if not VSTOXX_FILE.exists():
        raise FileNotFoundError(
            f"Missing Bloomberg input file: {VSTOXX_FILE}"
        )

    # Read Bloomberg Excel file

    df = pd.read_excel(
        VSTOXX_FILE,
        sheet_name=VSTOXX_SHEET,
        engine="openpyxl"
    )

    df = df[["Date", "VSTOXX"]].copy()

    # Convert dates and values

    df["Date"] = pd.to_datetime(
        df["Date"],
        errors="raise"
    )

    df["VSTOXX"] = pd.to_numeric(
        df["VSTOXX"],
        errors="coerce"
    )

    # Restrict the historical period

    df = df[
        df["Date"].between(
            pd.Timestamp(f"{VSTOXX_START_DATE}-01"),
            pd.Timestamp(f"{END_DATE}-31")
        )
    ].copy()

    df = df.sort_values("Date").reset_index(drop=True)

    # Daily quality checks

    if df.empty:
        raise ValueError("No VSTOXX observations found.")

    if df["Date"].isna().any():
        raise ValueError("Missing VSTOXX dates detected.")

    if df["Date"].duplicated().any():
        raise ValueError("Duplicate VSTOXX dates detected.")

    if df["VSTOXX"].isna().any():
        raise ValueError("Missing VSTOXX values detected.")

    if (df["VSTOXX"] <= 0).any():
        raise ValueError("Non-positive VSTOXX values detected.")

    df["Source"] = "Bloomberg"
    df["Series_ID"] = VSTOXX_SERIES_ID

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Save daily observations

    daily_path = RAW_DATA_DIR / "macro_vstoxx_daily.csv"

    df.to_csv(daily_path, index=False)

    # Compute monthly indicators

    monthly = (
        df.set_index("Date")["VSTOXX"]
        .resample("ME")
        .agg(["last", "mean", "count"])
        .reset_index()
    )

    monthly = monthly.rename(columns={
        "last": "VSTOXX_Month_End",
        "mean": "VSTOXX_Monthly_Mean",
        "count": "Trading_Days"
    })

    monthly["Source"] = "Bloomberg"
    monthly["Series_ID"] = VSTOXX_SERIES_ID
    monthly["Frequency"] = "Monthly"

    # Save monthly observations

    monthly_path = RAW_DATA_DIR / "macro_vstoxx.csv"

    monthly.to_csv(monthly_path, index=False)

    print("\nVSTOXX successfully collected.")
    print(f"Daily observations: {len(df)}")
    print(f"Monthly observations: {len(monthly)}")
    print(f"Daily file saved to: {daily_path}")
    print(f"Monthly file saved to: {monthly_path}")

    return monthly

# ==================================================
# COLLECTE DES TAUX DE CHOMAGE - FRED ET OFS
# ==================================================

def collect_unemployment():
    """Collect seasonally adjusted unemployment rates."""

    all_data = []

    # 1. Monthly unemployment - Nine countries via FRED

    for country, series_id in UNEMPLOYMENT_SERIES.items():

        print(f"Downloading unemployment: {country}...")

        params = {
            "id": series_id,
            "cosd": f"{START_DATE}-01",
            "coed": f"{END_DATE}-31",
        }

        response = requests.get(
            FRED_URL,
            params=params,
            timeout=60
        )

        response.raise_for_status()

        df = pd.read_csv(StringIO(response.text))

        df = df.rename(columns={
            "observation_date": "Date",
            series_id: "Unemployment_Rate"
        })

        df["Country"] = country
        df["Frequency"] = "Monthly"
        df["Seasonal_Adjustment"] = "SA"
        df["Series_ID"] = series_id
        df["Source"] = "OECD via FRED"

        all_data.append(df)

    # 2. Switzerland - Quarterly unemployment from OFS

    print("Reading unemployment: Switzerland...")

    with CH_UNEMPLOYMENT_FILE.open(
        encoding="utf-8-sig"
    ) as f:
        data = json.load(f)

    ch = pd.DataFrame(data["data"])

    # Select seasonally adjusted observations only

    ch = ch[
        ch["category"] == "seasonallyAdjustedValues"
    ].copy()

    ch = ch.rename(columns={
        "date": "Date",
        "value": "Unemployment_Rate"
    })

    ch["Date"] = pd.to_datetime(
        ch["Date"],
        format="%d.%m.%Y"
    )

    ch["Country"] = "Switzerland"
    ch["Frequency"] = "Quarterly"
    ch["Seasonal_Adjustment"] = "SA"
    ch["Series_ID"] = "OFS_ILO_Unemployment_SA"
    ch["Source"] = "OFS"

    all_data.append(ch)

    # 3. Combine and harmonise data

    unemployment = pd.concat(
        all_data, ignore_index=True
    )

    unemployment["Date"] = pd.to_datetime(
        unemployment["Date"],
        format="mixed",
        errors="raise"
    )

    unemployment["Unemployment_Rate"] = pd.to_numeric(
        unemployment["Unemployment_Rate"],
        errors="coerce"
    )

    unemployment = unemployment[
        unemployment["Date"].between(
            pd.Timestamp(f"{START_DATE}-01"),
            pd.Timestamp(f"{END_DATE}-31")
        )
    ].copy()

    unemployment = unemployment[
        [
            "Date",
            "Country",
            "Unemployment_Rate",
            "Frequency",
            "Seasonal_Adjustment",
            "Series_ID",
            "Source"
        ]
    ]

    unemployment = unemployment.sort_values(
        ["Country", "Date"]
    ).reset_index(drop=True)

    unemployment["Date"] = (
        unemployment["Date"].dt.strftime("%Y-%m-%d")
    )

    # 4. Save data

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    output_path = RAW_DATA_DIR / "macro_unemployment.csv"

    unemployment.to_csv(output_path, index=False)

    print("\nUnemployment successfully collected.")
    print(f"File saved to: {output_path}")

    return unemployment

# ==================================================
# COLLECTE DU PIB REEL - FRED
# ==================================================

def collect_gdp():
    """Collect quarterly year-on-year real GDP growth."""

    all_data = []

    for country, series_id in GDP_SERIES.items():

        print(f"Downloading real GDP growth: {country}...")

        params = {
            "id": series_id,
            "cosd": f"{START_DATE}-01",
            "coed": f"{END_DATE}-31",
        }

        response = requests.get(
            FRED_URL,
            params=params,
            timeout=60
        )

        response.raise_for_status()

        df = pd.read_csv(StringIO(response.text))

        df = df.rename(columns={
            "observation_date": "Date",
            series_id: "GDP_Growth_YoY"
        })

        df["Date"] = pd.to_datetime(
            df["Date"], format="%Y-%m-%d"
        )

        df["GDP_Growth_YoY"] = pd.to_numeric(
            df["GDP_Growth_YoY"],
            errors="coerce"
        )

        df["Country"] = country
        df["Frequency"] = "Quarterly"
        df["Seasonal_Adjustment"] = "SA"
        df["Series_ID"] = series_id
        df["Source"] = "OECD via FRED"

        all_data.append(df)

    # Combine the ten countries

    gdp = pd.concat(all_data, ignore_index=True)

    gdp = gdp[
        [
            "Date",
            "Country",
            "GDP_Growth_YoY",
            "Frequency",
            "Seasonal_Adjustment",
            "Series_ID",
            "Source"
        ]
    ]

    gdp = gdp.sort_values(
        ["Country", "Date"]
    ).reset_index(drop=True)

    gdp["Date"] = gdp["Date"].dt.strftime("%Y-%m-%d")

    # Save data

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    output_path = RAW_DATA_DIR / "macro_gdp.csv"

    gdp.to_csv(output_path, index=False)

    print("\nReal GDP successfully collected.")
    print(f"File saved to: {output_path}")

    return gdp

# ==================================================
# 3. QUALITY CONTROL
# ==================================================

def audit_policy_rates(df):
    """Check coverage and quality of policy rate data."""

    expected_months = set(
        pd.period_range(START_DATE, END_DATE, freq="M")
    )

    print("\n--- POLICY RATES DATA AUDIT ---")

    for country, group in df.groupby("Country"):

        observed_months = set(
            pd.PeriodIndex(group["TIME_PERIOD"], freq="M")
        )

        missing_months = expected_months - observed_months

        print(f"\n{country}")
        print(f"Observations: {len(group)}")
        print(f"First date: {group['TIME_PERIOD'].min()}")
        print(f"Last date: {group['TIME_PERIOD'].max()}")
        print(f"Missing values: {group['OBS_VALUE'].isna().sum()}")
        print(f"Missing months: {len(missing_months)}")
        print(f"Duplicates: {group.duplicated('TIME_PERIOD').sum()}")


def audit_long_term_rates(df):
    """Check coverage and quality of long-term rates."""

    expected_months = set(
        pd.period_range(START_DATE, END_DATE, freq="M")
    )

    print("\n--- LONG-TERM RATES DATA AUDIT ---")

    for country, group in df.groupby("Country"):

        observed_months = set(
            pd.PeriodIndex(group["Date"], freq="M")
        )

        missing_months = expected_months - observed_months

        print(f"\n{country}")
        print(f"Observations: {len(group)}")
        print(f"First date: {group['Date'].min()}")
        print(f"Last date: {group['Date'].max()}")
        print(f"Missing values: {group['Long_Term_Rate'].isna().sum()}")
        print(f"Missing months: {len(missing_months)}")
        print(f"Duplicates: {group.duplicated('Date').sum()}")


def audit_inflation(df):
    """Check coverage and quality of consumer price indices."""

    expected_months = set(
        pd.period_range(CPI_START_DATE, END_DATE, freq="M")
    )

    print("\n--- INFLATION DATA AUDIT ---")

    expected_countries = list(HICP_SERIES) + [
        "United Kingdom", "Switzerland"
    ]

    for country in sorted(expected_countries):

        group = df[df["Country"] == country]

        observed_months = set(
            pd.PeriodIndex(group["Date"], freq="M")
        )

        missing_months = expected_months - observed_months

        print(f"\n{country}")
        print(f"Observations: {len(group)}")
        print(f"First date: {group['Date'].min()}")
        print(f"Last date: {group['Date'].max()}")
        print(f"Missing values: {group['Price_Index'].isna().sum()}")
        print(f"Missing months: {len(missing_months)}")
        print(f"Non-positive indices: {(group['Price_Index'] <= 0).sum()}")
        print(f"Duplicates: {group.duplicated('Date').sum()}")


def audit_industrial_production(df):
    """Check industrial production coverage and quality."""

    print("\n--- INDUSTRIAL PRODUCTION DATA AUDIT ---")

    expected_countries = sorted(
        list(INDUSTRIAL_PRODUCTION_SERIES) +
        ["Germany", "Switzerland"]
    )

    for country in expected_countries:

        group = df[df["Country"] == country]

        # Switzerland has quarterly observations

        freq = "Q-DEC" if country == "Switzerland" else "M"

        expected_periods = set(
            pd.period_range(
                START_DATE,
                END_DATE,
                freq=freq
            )
        )

        observed_periods = set(
            pd.PeriodIndex(group["Date"], freq=freq)
        )

        missing_periods = expected_periods - observed_periods

        print(f"\n{country}")
        print(f"Frequency: {freq}")
        print(f"Observations: {len(group)}")
        print(f"Expected observations: {len(expected_periods)}")
        print(f"First date: {group['Date'].min()}")
        print(f"Last date: {group['Date'].max()}")
        print(f"Missing values: {group['IP_Growth_YoY'].isna().sum()}")
        print(f"Missing periods: {len(missing_periods)}")
        print(f"Duplicates: {group.duplicated('Date').sum()}")


def audit_exchange_rates(df):
    """Check exchange rate coverage and data quality."""

    expected_months = set(
        pd.period_range(START_DATE, END_DATE, freq="M")
    )

    print("\n--- EXCHANGE RATES DATA AUDIT ---")

    for currency in sorted(EXCHANGE_RATE_SERIES):

        group = df[df["Currency"] == currency]

        observed_months = set(
            pd.PeriodIndex(group["Date"], freq="M")
        )

        missing_months = expected_months - observed_months

        print(f"\n{currency}")
        print(f"Observations: {len(group)}")
        print(f"First date: {group['Date'].min()}")
        print(f"Last date: {group['Date'].max()}")
        print(f"Missing values: {group['USD_Per_Currency'].isna().sum()}")
        print(f"Missing months: {len(missing_months)}")
        print(f"Non-positive rates: {(group['USD_Per_Currency'] <= 0).sum()}")
        print(f"Duplicates: {group.duplicated('Date').sum()}")


def audit_vstoxx(df):
    """Check monthly VSTOXX coverage and quality."""

    expected_months = set(
    pd.period_range(
        VSTOXX_START_DATE,
        END_DATE,
        freq="M"
    )
    )

    observed_months = set(
        pd.PeriodIndex(df["Date"], freq="M")
    )

    missing_months = expected_months - observed_months

    print("\n--- VSTOXX DATA AUDIT ---")

    print(f"Observations: {len(df)}")
    print(f"Expected observations: {len(expected_months)}")
    print(f"First date: {df['Date'].min()}")
    print(f"Last date: {df['Date'].max()}")

    print(
        f"Missing month-end values: "
        f"{df['VSTOXX_Month_End'].isna().sum()}"
    )

    print(
        f"Missing monthly means: "
        f"{df['VSTOXX_Monthly_Mean'].isna().sum()}"
    )

    print(f"Missing months: {len(missing_months)}")

    print(
        f"Non-positive month-end values: "
        f"{(df['VSTOXX_Month_End'] <= 0).sum()}"
    )

    print(
        f"Non-positive monthly means: "
        f"{(df['VSTOXX_Monthly_Mean'] <= 0).sum()}"
    )

    print(f"Duplicates: {df.duplicated('Date').sum()}")
    print(f"Minimum trading days: {df['Trading_Days'].min()}")
    print(f"Maximum trading days: {df['Trading_Days'].max()}")


def audit_unemployment(df):
    """Check unemployment data coverage and quality."""

    print("\n--- UNEMPLOYMENT DATA AUDIT ---")

    expected_countries = sorted(
        list(UNEMPLOYMENT_SERIES) + ["Switzerland"]
    )

    for country in expected_countries:

        group = df[df["Country"] == country]

        freq = "Q-DEC" if country == "Switzerland" else "M"

        expected_periods = set(
            pd.period_range(
                START_DATE,
                END_DATE,
                freq=freq
            )
        )

        observed_periods = set(
            pd.PeriodIndex(group["Date"], freq=freq)
        )

        missing_periods = expected_periods - observed_periods

        invalid_rates = (
            (group["Unemployment_Rate"] < 0) |
            (group["Unemployment_Rate"] > 100)
        ).sum()

        print(f"\n{country}")
        print(f"Frequency: {freq}")
        print(f"Observations: {len(group)}")
        print(f"Expected observations: {len(expected_periods)}")
        print(f"First date: {group['Date'].min()}")
        print(f"Last date: {group['Date'].max()}")
        print(f"Missing values: {group['Unemployment_Rate'].isna().sum()}")
        print(f"Missing periods: {len(missing_periods)}")
        print(f"Invalid rates: {invalid_rates}")
        print(f"Duplicates: {group.duplicated('Date').sum()}")


def audit_gdp(df):
    """Check quarterly real GDP data coverage and quality."""

    expected_quarters = set(
        pd.period_range(
            START_DATE,
            END_DATE,
            freq="Q-DEC"
        )
    )

    print("\n--- REAL GDP DATA AUDIT ---")

    for country in sorted(GDP_SERIES):

        group = df[df["Country"] == country]

        observed_quarters = set(
            pd.PeriodIndex(group["Date"], freq="Q-DEC")
        )

        missing_quarters = expected_quarters - observed_quarters

        print(f"\n{country}")
        print("Frequency: Quarterly")
        print(f"Observations: {len(group)}")
        print(f"Expected observations: {len(expected_quarters)}")
        print(f"First date: {group['Date'].min()}")
        print(f"Last date: {group['Date'].max()}")
        print(f"Missing values: {group['GDP_Growth_YoY'].isna().sum()}")
        print(f"Missing quarters: {len(missing_quarters)}")
        print(f"Duplicates: {group.duplicated('Date').sum()}")
        print(f"Minimum growth: {group['GDP_Growth_YoY'].min():.2f}%")
        print(f"Maximum growth: {group['GDP_Growth_YoY'].max():.2f}%")


# ==================================================
# GLOBAL MACRO DATA AUDIT
# ==================================================

def generate_macro_audit():
    """Generate a consolidated audit of saved macro data."""

    configurations = [
        (
            "Policy rates",
            "macro_policy_rates.csv",
            "Country",
            "TIME_PERIOD",
            ["OBS_VALUE"],
            START_DATE
        ),
        (
            "Long-term rates",
            "macro_long_term_rates.csv",
            "Country",
            "Date",
            ["Long_Term_Rate"],
            START_DATE
        ),
        (
            "Inflation",
            "macro_inflation.csv",
            "Country",
            "Date",
            ["Price_Index"],
            CPI_START_DATE
        ),
        (
            "Industrial production",
            "macro_industrial_production.csv",
            "Country",
            "Date",
            ["IP_Growth_YoY"],
            START_DATE
        ),
        (
            "Exchange rates",
            "macro_exchange_rates.csv",
            "Currency",
            "Date",
            ["USD_Per_Currency"],
            START_DATE
        ),
        (
            "Unemployment",
            "macro_unemployment.csv",
            "Country",
            "Date",
            ["Unemployment_Rate"],
            START_DATE
        ),
        (
            "Real GDP",
            "macro_gdp.csv",
            "Country",
            "Date",
            ["GDP_Growth_YoY"],
            START_DATE
        ),
        (
            "VSTOXX",
            "macro_vstoxx.csv",
            None,
            "Date",
            ["VSTOXX_Month_End", "VSTOXX_Monthly_Mean"],
            VSTOXX_START_DATE
        ),
    ]

    audit_rows = []

    for indicator, filename, group_col, date_col, value_cols, start in configurations:

        file_path = RAW_DATA_DIR / filename

        df = pd.read_csv(file_path)

        # Identify individual series

        if group_col is None:
            groups = [("Europe", df)]
        else:
            groups = df.groupby(group_col)

        for area, group in groups:

            # Identify original frequency

            if indicator == "Real GDP":
                freq = "Q-DEC"

            elif (
                indicator in [
                    "Industrial production",
                    "Unemployment"
                ]
                and area == "Switzerland"
            ):
                freq = "Q-DEC"

            else:
                freq = "M"

            dates = pd.to_datetime(
                group[date_col],
                format="mixed",
                errors="coerce"
            )

            expected = set(
                pd.period_range(start, END_DATE, freq=freq)
            )

            observed = set(
                dates.dropna().dt.to_period(freq)
            )

            values = group[value_cols].apply(
                pd.to_numeric, errors="coerce"
            )

            missing_values = int(values.isna().sum().sum())

            invalid_dates = int(dates.isna().sum())

            missing_periods = len(expected - observed)

            unexpected_periods = len(observed - expected)

            duplicates = int(
                dates.dropna().dt.to_period(freq).duplicated().sum()
            )

            # Indicator-specific validity checks

            invalid_values = 0

            if indicator in [
                "Inflation",
                "Exchange rates",
                "VSTOXX"
            ]:
                invalid_values = int(
                    (values <= 0).sum().sum()
                )

            elif indicator == "Unemployment":
                invalid_values = int(
                    ((values < 0) | (values > 100)).sum().sum()
                )

            # Identify data source

            if "Source" in group.columns:
                source = ", ".join(
                    group["Source"].dropna().astype(str).unique()
                )
            elif indicator == "Policy rates":
                source = "BIS"
            else:
                source = "Unknown"

            # Final audit status

            status = "Complete"

            if any([
                missing_values,
                invalid_dates,
                missing_periods,
                unexpected_periods,
                duplicates,
                invalid_values,
                len(group) != len(expected)
            ]):
                status = "Incomplete / Review required"

            audit_rows.append({
                "Indicator": indicator,
                "Country_or_Area": area,
                "Source": source,
                "Frequency": (
                    "Quarterly" if freq == "Q-DEC"
                    else "Monthly"
                ),
                "First_Date": dates.min(),
                "Last_Date": dates.max(),
                "Observations": len(group),
                "Expected_Observations": len(expected),
                "Coverage_Pct": round(
                    100 * len(expected & observed) / len(expected),
                    2
                ),
                "Missing_Values": missing_values,
                "Missing_Periods": missing_periods,
                "Unexpected_Periods": unexpected_periods,
                "Invalid_Dates": invalid_dates,
                "Invalid_Values": invalid_values,
                "Duplicates": duplicates,
                "Status": status,
                "File": filename
            })

    audit = pd.DataFrame(audit_rows)

    output_path = RAW_DATA_DIR / "macro_data_audit.csv"

    audit.to_csv(output_path, index=False)

    print("\n--- GLOBAL MACRO DATA AUDIT ---")

    print(audit.groupby(["Indicator", "Status"]).size())

    print("\nTotal series:", len(audit))

    print("\n--- SERIES REQUIRING REVIEW ---")

    print(
        audit[audit["Status"] != "Complete"].to_string(
            index=False
        )
    )

    print(f"\nAudit saved to: {output_path}")

    return audit

# ==================================================
# 4. SCRIPT EXECUTION
# ==================================================

# ==================================================
# 4. SCRIPT EXECUTION
# ==================================================

if __name__ == "__main__":

    policy_rates = collect_policy_rates()
    audit_policy_rates(policy_rates)

    long_term_rates = collect_long_term_rates()
    audit_long_term_rates(long_term_rates)

    inflation = collect_inflation()
    audit_inflation(inflation)

    industrial_production = collect_industrial_production()
    audit_industrial_production(industrial_production)

    exchange_rates = collect_exchange_rates()
    audit_exchange_rates(exchange_rates)

    vstoxx = collect_vstoxx()
    audit_vstoxx(vstoxx)

    unemployment = collect_unemployment()
    audit_unemployment(unemployment)

    gdp = collect_gdp()
    audit_gdp(gdp)

    macro_audit = generate_macro_audit()