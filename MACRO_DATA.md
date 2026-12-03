
# Macroeconomic Data Collection

## 1. Objective

Collect macroeconomic and financial indicators for the ten
European countries represented in the ETF investment universe.

Countries:
France, Germany, Netherlands, Spain, Italy, Belgium,
Austria, United Kingdom, Switzerland and Sweden.

Target period: January 1999 - December 2025.

## 2. Data sources and coverage

| Indicator | Source | Frequency | Series | Status |
|---|---|---|---:|---|
| Policy rates | BIS | Monthly | 4 | Complete |
| 10-year government bond yields | OECD / FRED | Monthly | 10 | Complete |
| Inflation | FRED / ONS / OFS | Monthly | 10 | Complete |
| Industrial production | FRED / Eurostat | Monthly / Quarterly | 10 | Complete |
| Exchange rates | Federal Reserve / FRED | Monthly | 4 | Complete |
| Unemployment | OECD / FRED / OFS | Monthly / Quarterly | 10 | Complete |
| Real GDP growth | OECD / FRED | Quarterly | 10 | Complete |
| VSTOXX | STOXX | Daily / Monthly | 1 | Incomplete |

Total: 59 source series, including 58 complete series.

## 3. Methodological choices

### Policy rates

Four monetary areas: Euro Area, United Kingdom,
Switzerland and Sweden.

Monthly end-of-period central bank policy rates.

The ECB policy rate definition changes in September 2024,
from the main refinancing rate to the deposit facility rate.

### Long-term interest rates

Monthly 10-year government bond yields for all ten countries.

### Inflation

HICP indices for eight European Union countries.
National CPI indices for the United Kingdom and Switzerland.

Data collected from January 1998 to December 2025 to allow
year-on-year inflation calculations from January 1999.

### Industrial production

Year-on-year industrial production growth.

Monthly observations for nine countries and quarterly
observations for Switzerland.

### Exchange rates

EUR, GBP, CHF and SEK against USD.

All exchange rates are harmonised as USD per unit of
foreign currency.

CHF and SEK original quotations are inverted.

Exchange rates must not be used to convert ETF prices
without first verifying their trading currency.

### Unemployment

Seasonally adjusted unemployment rates.

Monthly observations for nine countries.
Quarterly observations for Switzerland, based on the
ILO unemployment definition.

### Real GDP

Quarterly year-on-year real GDP growth,
seasonally adjusted, for all ten countries.

Negative growth rates are valid observations.

### VSTOXX

European implied volatility indicator based on EURO STOXX 50.

Daily observations are aggregated into:
- Month-end VSTOXX.
- Monthly average VSTOXX.

The available public STOXX archive is incomplete.

## 4. Manual input files

The following files must be placed in data/raw/
before running the complete collection script:

- macro_cpi_uk_ons.csv
  Source: ONS, United Kingdom CPI, series D7BT.

- macro_cpi_ch_ofs.xlsx
  Source: Swiss Federal Statistical Office (OFS).
  Monthly CPI, sheet Index_m, May 1993 base.

- macro_unemployment_ch_ofs.json
  Source: Swiss Federal Statistical Office (OFS).
  Quarterly ILO unemployment rate.
  Category: seasonallyAdjustedValues.

Source websites:
- https://www.ons.gov.uk/
- https://www.bfs.admin.ch/
- https://statistik.admin.ch/en/asset/36891043

## 5. Python dependencies

Required packages for macroeconomic data collection:

- pandas==3.1.1
- requests==2.34.2
- openpyxl==3.1.5

The modules json, pathlib and io are part of the Python
standard library.

## 6. Reproducing the collection

Run from the project root:

python src/macro_data.py

This script downloads the available macroeconomic series,
processes the manual input files, saves the resulting CSV
files and generates a consolidated quality audit.

To regenerate only the audit, without downloading data:

python -c "from src.macro_data import generate_macro_audit; generate_macro_audit()"

## 7. Generated files

All generated data files are stored in data/raw/:

- macro_policy_rates.csv
- macro_long_term_rates.csv
- macro_inflation.csv
- macro_industrial_production.csv
- macro_exchange_rates.csv
- macro_unemployment.csv
- macro_gdp.csv
- macro_vstoxx.csv
- macro_vstoxx_daily.csv
- macro_data_audit.csv

## 8. Data quality audit

Audit completed on December 3, 2026.

- Total source series: 59
- Complete series: 58
- Incomplete series: 1
- Observations outside VSTOXX: 16,320
- Completion rate by series: 98.31%

All 58 complete series pass the implemented structural
and historical coverage checks.

The consolidated audit is available in:

data/raw/macro_data_audit.csv

## 9. Outstanding task: VSTOXX

The public STOXX historical archive provides:

- 4,357 daily observations.
- 206 monthly observations out of 324 expected.
- Coverage: January 1999 - February 2016.
- Missing months: 118.
- Monthly coverage: 63.58%.

The complete historical series should be retrieved
through Bloomberg when access becomes available.

Bloomberg parameters:
- Ticker: V2X Index
- Field: PX_LAST
- Frequency: Daily
- Start date: 04/01/1999
- End date: 31/12/2025

The Bloomberg export must subsequently be integrated
into the Python collection script and audited.

The current VSTOXX dataset must not be treated as complete.

## 10. Limitations and next steps

- Align macroeconomic data with the monthly ETF dataset.
- Preserve the original frequency before alignment.
- Account for macroeconomic publication delays.
- Avoid look-ahead bias.
- Consider historical data revisions.
- Build macroeconomic features.
- Calculate year-on-year inflation rates.
- Verify data redistribution rights before publishing
  third-party datasets.

The structural audit does not guarantee point-in-time
availability of macroeconomic observations.

Data collection branch:
feature/macro-data-collection
