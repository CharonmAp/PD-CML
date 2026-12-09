"""Phase 3: ознаки, кодування, масштабування, поділ за часом."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
import config


def one_hot():
    return OneHotEncoder(handle_unknown="ignore", sparse_output=False)


def numeric_steps(degree=1):
    steps = [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    if degree > 1:   # поліном лише для числових ознак, не для сотень dummy-колонок
        steps.append(("poly", PolynomialFeatures(degree, include_bias=False)))
    return Pipeline(steps)


def make_preprocessor(degree=1):
    return ColumnTransformer([
        ("num", numeric_steps(degree), config.NUM_FEATURES),
        ("cat", one_hot(), config.CAT_FEATURES),
    ])


def add_case_lags(df):
    """Минулі тижні тієї самої країни (df відсортований за location, date)."""
    df = df.copy()
    for k in config.CASE_LAGS:
        df[f"new_cases_lag{k}"] = df.groupby("location")["new_cases"].shift(k)
    return df


def drop_unknown(df):
    """Рядки, де невідома ціль або лаги new_cases, у моделях не використовуються."""
    needed = ["new_cases"] + [f"new_cases_lag{k}" for k in config.CASE_LAGS]
    kept = df.dropna(subset=needed)
    print(f"Для моделей відкинуто рядків з невідомою ціллю/лагами: {len(df) - len(kept)} "
          f"із {len(df)}")
    return kept


def lag_features(df):
    df = add_case_lags(df)
    df[config.LAGGED] = df.groupby("location")[config.LAGGED].shift(1)
    return df


def time_folds(dates, n_splits):
    """Крос-валідація вперед у часі: тиждень ніколи не ділиться між train і validation."""
    dates = np.asarray(dates)
    blocks = np.array_split(np.unique(dates), n_splits + 1)
    return [(np.flatnonzero(dates < block[0]), np.flatnonzero(np.isin(dates, block)))
            for block in blocks[1:]]


def split(df):
    """Минуле - train, останні 20 % записів - test."""
    data = drop_unknown(lag_features(df))
    cutoff = data["date"].quantile(1 - config.TEST_SHARE, interpolation="nearest")
    train, test = data[data["date"] < cutoff], data[data["date"] >= cutoff]
    if config.ML_SAMPLE and len(data) > config.ML_SAMPLE:
        share = config.ML_SAMPLE / len(data)
        train = train.sample(frac=share, random_state=config.SEED)
        test = test.sample(frac=share, random_state=config.SEED)
    train, test = train.sort_values("date"), test.sort_values("date")
    columns = config.NUM_FEATURES + config.CAT_FEATURES
    high = [(part["new_cases"] > config.THRESHOLD).astype(int) for part in (train, test)]
    print(f"Тест з {cutoff.date()}; частка high_cases: train {high[0].mean():.1%}, "
          f"test {high[1].mean():.1%}")
    reg = (train[columns], test[columns], train["new_cases"], test["new_cases"])
    clf = (train[columns], test[columns], high[0], high[1])
    return reg, clf, train["date"]
