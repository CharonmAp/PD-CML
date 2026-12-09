"""Phase 1-2: статистика, візуалізація, кореляції, тренди."""
import matplotlib.pyplot as plt
import seaborn as sns
import config
from handlers.plot_utils import save

STATS = ["new_cases", "new_deaths", "total_cases", "total_deaths"]


def latest(df):
    return df.sort_values("date").groupby("location").tail(1)


def statistics(df):
    print("Відомих значень:\n", df[STATS].count())
    print(df[STATS].describe().T)
    print("\nМедіана:\n", df[STATS].median(), "\nАсиметрія:\n", df[STATS].skew())


def country_lines(df, show=False):
    data = df[df["location"] == config.MAIN_COUNTRY]
    if data.empty:
        print(f"Увага: немає даних для {config.MAIN_COUNTRY}, графік 01 пропущено.")
        return
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    for ax, col in zip(axes, ["total_cases", "total_deaths"]):
        sns.lineplot(data=data, x="date", y=col, ax=ax)
        ax.set_title(f"{config.MAIN_COUNTRY}: {col}")
    save("01_country_totals", show)


def continent_bar(df, show=False):
    totals = latest(df).groupby("continent")[["total_cases", "total_deaths"]].sum()
    totals = totals.sort_values("total_cases", ascending=False)
    print("\nКонтиненти:\n", totals)
    print("\nТоп-5 країн:\n", latest(df).nlargest(5, "total_cases")[["location", "total_cases"]])
    plt.figure(figsize=(11, 5))
    sns.barplot(data=totals.reset_index(), x="continent", y="total_cases", color="steelblue")
    plt.title("Випадки за континентами (останні доступні дати)")
    save("02_continents", show)


def correlations(df, show=False):
    corr = df[["new_cases", "new_deaths", "total_cases", "population", "gdp_per_capita"]].corr()
    print("\nКореляції:\n", corr.round(2))
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
    save("03_correlation", show)


def distributions(df, show=False):
    last = latest(df)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, col in zip(axes, ["total_cases", "total_deaths"]):
        # одна точка на країну; лог-шкала через сильну асиметрію
        sns.histplot(last[last[col] > 0][col], log_scale=True, bins=30, ax=ax, color="steelblue")
        ax.set_title(col)
    save("04_histograms", show)

    plt.figure(figsize=(11, 5))
    sns.boxplot(data=last, x="continent", y="total_deaths_per_million")
    save("05_boxplot", show)

    cols = ["total_cases", "total_deaths", "total_vaccinations", "population"]
    sns.pairplot(last[cols], corner=True, plot_kws={"color": "steelblue"}, diag_kws={"color": "steelblue"})
    save("06_pairplot", show)


def trends(df, show=False):
    present = [c for c in config.COUNTRIES if (df["location"] == c).any()]
    for missing in set(config.COUNTRIES) - set(present):
        print(f"Увага: країни {missing} немає в даних, її пропущено.")
    data = df[df["location"].isin(present)]
    if data[["new_cases", "new_deaths"]].dropna(how="all").empty:
        print("Увага: немає відомих new_cases/new_deaths для вибраних країн, графік 07 пропущено.")
    else:
        fig, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=True)
        for ax, col in zip(axes, ["new_cases", "new_deaths"]):
            sns.lineplot(data=data, x="date", y=col, hue="location", ax=ax)
            ax.set_title(f"{col} (за тиждень)")
        save("07_trends", show)

    last = latest(df).dropna(subset=["total_cases_per_million"]).nlargest(10, "total_cases_per_million")
    if last.empty:
        print("Увага: немає total_cases_per_million, графік 08 пропущено.")
    else:
        plt.figure(figsize=(11, 5))
        sns.barplot(data=last, x="total_cases_per_million", y="location")
        save("08_top10_per_million", show)
        print("\nТоп-10 на мільйон:\n", last[["location", "total_cases_per_million"]])

    for country in [config.MAIN_COUNTRY] + config.COUNTRIES:
        c = df[df["location"] == country]
        for col in ["new_cases", "new_deaths"]:
            known = c[c[col].notna()]
            if known.empty:
                print(f"{country} {col}: немає відомих значень, пропущено.")
                continue
            hi = known.loc[known[col].idxmax()]
            positive = known[known[col] > 0]   # є тижні з нулем, тому мінімум серед > 0
            low = (f"min>0 {positive[col].min():.0f} "
                   f"({positive.loc[positive[col].idxmin(), 'date'].date()})"
                   if not positive.empty else "min>0 немає")
            print(f"{country} {col}: max {hi[col]:.0f} ({hi['date'].date()}), {low}, "
                  f"тижнів з 0: {(known[col] == 0).sum()}, невідомих: {c[col].isna().sum()}")


def phase1(df, show=False):
    statistics(df)
    country_lines(df, show)
    continent_bar(df, show)


def phase2(df, show=False):
    correlations(df, show)
    distributions(df, show)
    trends(df, show)
