"""Усі налаштування проєкту в одному місці."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "owid-covid-data.csv"
OUT = ROOT / "outputs"
PLOTS = OUT / "plots"
CLEAN_PATH = OUT / "cleaned_covid_data.csv"

MAIN_COUNTRY = "Poland"
COUNTRIES = ["Ukraine", "Germany", "United States"]
KEY_COLS = ["new_cases", "new_deaths", "total_cases"]

CASE_LAGS = [1, 2, 3, 4]   # new_cases за попередні тижні

NUM_FEATURES = [
    "total_cases", "total_deaths", "total_vaccinations", "population",
    "gdp_per_capita", "population_density", "median_age", "life_expectancy",
    "human_development_index", "hospital_beds_per_thousand",
    "stringency_index", "people_vaccinated_per_hundred",
]
NUM_FEATURES += [f"new_cases_lag{k}" for k in CASE_LAGS]
CAT_FEATURES = ["continent", "iso_code"]
# значення, відомі лише після завершення тижня, беремо з попереднього
LAGGED = ["total_cases", "total_deaths", "total_vaccinations",
          "people_vaccinated_per_hundred", "stringency_index"]
TEST_SHARE = 0.2

THRESHOLD = 1000
SEED = 42
ML_SAMPLE = 25_000     # None = усі рядки (набагато довше)
TUNE_SAMPLE = 6_000    # вибірка для GridSearchCV
