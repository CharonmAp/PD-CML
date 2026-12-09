"""Завантаження, огляд, очищення та трансформація даних."""
import numpy as np
import pandas as pd
import config


def load_data():
    if not config.DATA_PATH.exists():
        raise FileNotFoundError(f"Покладіть CSV сюди: {config.DATA_PATH}")
    return pd.read_csv(config.DATA_PATH, parse_dates=["date"])


def overview(df):
    print(df.head())
    df.info(verbose=True, show_counts=True)
    print(df.columns.tolist())
    missing = df.isnull().sum()
    print("\nПропуски:\n", missing[missing > 0].sort_values(ascending=False))
    print("\nПропуски в ключових стовпцях:\n", missing[config.KEY_COLS])
    print("Повних дублікатів:", df.duplicated().sum())
    print("Дублікатів location+date:", df.duplicated(["location", "date"]).sum())


def merge_duplicates(df):
    """Об'єднує рядки з однаковими location + date.

    У файлі такі пари доповнюють одна одну (в одному рядку випадки, в іншому
    вакцинація), тому для кожного стовпця беремо перше непорожнє значення.
    """
    keys = ["location", "date"]
    df = df.drop_duplicates()
    dup = df.duplicated(keys, keep=False)
    if not dup.any():
        return df
    groups = df[dup].groupby(keys)
    conflicts = int(groups.nunique().gt(1).sum().sum())
    merged = groups.first().reset_index()
    print(f"Об'єднано пар location+date: {len(merged)}, конфліктних значень: {conflicts}")
    return pd.concat([df[~dup], merged[df.columns]], ignore_index=True)


def clean(df):
    df = merge_duplicates(df)
    # Агрегати (World, Europe, High income...) не мають continent
    df = df[df["continent"].notna()].sort_values(["location", "date"]).copy()
    # Накопичувальні показники переносимо вперед. Нулем заповнюємо лише початок ряду
    # (до першого звіту) і лише для територій, які взагалі щось повідомляли:
    # територія без жодного значення лишається невідомою, а не "нульовою".
    for col in ["total_cases", "total_deaths", "total_vaccinations",
                "people_vaccinated_per_hundred"]:
        filled = df.groupby("location")[col].ffill()
        reported = df.groupby("location")[col].transform(lambda s: s.notna().any())
        df[col] = filled.where(filled.notna() | ~reported, 0)
    # Пропуски new_cases/new_deaths НЕ заповнюємо: 0 означало б "випадків не було",
    # а насправді дані не повідомлені (здебільшого території без жодного звіту:
    # Hong Kong, England, Scotland, Taiwan...). Середнє чи медіана вигадали б випадки.
    df[["new_cases", "new_deaths"]] = df[["new_cases", "new_deaths"]].clip(lower=0)
    # new_cases/new_deaths у цьому файлі - тижневі суми, записані в неділю;
    # інші 6 днів - штучні нулі, тому залишаємо один запис на тиждень
    df = df[df["date"].dt.dayofweek == 6]
    return df.reset_index(drop=True)


def missing_report(df):
    for col in ["new_cases", "new_deaths"]:
        na = df[col].isna()
        print(f"{col}: невідомо {na.sum()} з {len(df)} тижневих рядків ({na.mean():.1%}), "
              f"територій без жодного значення: "
              f"{(df.groupby('location')[col].apply(lambda s: s.isna().all())).sum()}")


def add_features(df):
    df = df.copy()
    # Темп росту: тиждень до попереднього тижня
    for col in ["new_cases", "new_deaths"]:
        growth = df.groupby("location")[col].pct_change()
        # NaN, якщо минулий тиждень невідомий або дорівнював 0 (темп не визначений)
        df[f"growth_rate_{col}"] = growth.replace([np.inf, -np.inf], np.nan)
    return df


def save_clean(df):
    config.OUT.mkdir(exist_ok=True)
    df.to_csv(config.CLEAN_PATH, index=False)


def prepare():
    df = add_features(clean(load_data()))
    missing_report(df)
    save_clean(df)
    return df
