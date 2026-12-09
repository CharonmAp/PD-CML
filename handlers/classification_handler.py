"""Phase 3-4: класифікація, крос-валідація, відбір ознак, тюнінг."""
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
import config
from handlers.plot_utils import save
from handlers.preprocessing_handler import numeric_steps, one_hot, time_folds


def make_pipeline(model, k=None):
    n = len(config.NUM_FEATURES)
    categorical = list(range(n, n + len(config.CAT_FEATURES)))
    prepare = ColumnTransformer([("num", numeric_steps(), config.NUM_FEATURES),
                                 ("cat", "passthrough", config.CAT_FEATURES)],
                                verbose_feature_names_out=False).set_output(transform="pandas")
    encode = ColumnTransformer([("cat", one_hot(), config.CAT_FEATURES)],
                               remainder="passthrough", verbose_feature_names_out=False)
    # SMOTENC не створює "дробових країн"; діє лише під час навчання
    steps = [("prep", prepare),
             ("smote", SMOTENC(categorical_features=categorical, random_state=config.SEED)),
             ("encode", encode)]
    if k:
        steps.append(("select", SelectKBest(f_classif, k=k)))
    return Pipeline(steps + [("model", model)])


def base_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "Decision Tree": DecisionTreeClassifier(random_state=config.SEED),
        "Random Forest": RandomForestClassifier(random_state=config.SEED, n_jobs=-1),
        "k-NN": KNeighborsClassifier(5),
    }


def metrics(name, model, X, y):
    pred = model.predict(X)
    return {"Model": name, "Accuracy": accuracy_score(y, pred),
            "Precision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred), "F1": f1_score(y, pred),
            "FN": int(confusion_matrix(y, pred)[1, 0])}


def tune_forest(X, y, dates):
    if len(X) > config.TUNE_SAMPLE:
        X = X.sample(config.TUNE_SAMPLE, random_state=config.SEED)
        y, dates = y.loc[X.index], dates.loc[X.index]
    grid = {"model__n_estimators": [50, 100, 200],
            "model__max_depth": [5, 10, 20, None],
            "model__min_samples_split": [2, 5, 10]}
    search = GridSearchCV(make_pipeline(RandomForestClassifier(random_state=config.SEED)),
                          grid, scoring="f1", cv=time_folds(dates, 3), n_jobs=-1).fit(X, y)
    print("Найкращі параметри RF:", search.best_params_)
    return {k.replace("model__", ""): v for k, v in search.best_params_.items()}


def run(data, dates, show=False):
    X_train, X_test, y_train, y_test = data
    models = base_models()
    models["Tuned Random Forest"] = RandomForestClassifier(
        **tune_forest(X_train, y_train, dates), random_state=config.SEED, n_jobs=-1)
    models["Gradient Boosting"] = GradientBoostingClassifier(random_state=config.SEED)

    rows, fitted = [], {}
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax, (name, estimator) in zip(axes.flat, models.items()):
        pipe = make_pipeline(clone(estimator))
        scores = cross_val_score(pipe, X_train, y_train, cv=time_folds(dates, 5), scoring="f1")
        fitted[name] = pipe.fit(X_train, y_train)
        row = metrics(name, pipe, X_test, y_test)
        row.update({"CV_F1": scores.mean(), "CV_std": scores.std()})
        rows.append(row)
        sns.heatmap(confusion_matrix(y_test, pipe.predict(X_test)), annot=True,
                    fmt="d", cmap="Blues", ax=ax)
        ax.set(title=name, xlabel="Прогноз", ylabel="Факт")
        print("готово:", name, flush=True)
    save("09_confusion_matrices", show)

    table = pd.DataFrame(rows).sort_values("CV_F1", ascending=False)
    naive = (X_test["new_cases_lag1"] > config.THRESHOLD).astype(int)
    print(f"\nBaseline (клас минулого тижня): F1 {f1_score(y_test, naive):.3f}, "
          f"Precision {precision_score(y_test, naive):.3f}, "
          f"Recall {recall_score(y_test, naive):.3f}, "
          f"FN {confusion_matrix(y_test, naive)[1, 0]}")
    print("\nКласифікація:\n", table.to_string(index=False))
    best = table.iloc[0]["Model"]   # обираємо за CV, а не за тестом
    print("Найкраща:", best,
          "| найменше FN:", table.loc[table["FN"].idxmin(), "Model"],
          "| найстабільніша:", table.loc[table["CV_std"].idxmin(), "Model"])

    selected = make_pipeline(clone(models[best]), k=10)
    selected.fit(X_train, y_train)
    names = selected["encode"].get_feature_names_out()[selected["select"].get_support()]
    comparison = pd.DataFrame([metrics("Усі ознаки", fitted[best], X_test, y_test),
                               metrics("Топ-10", selected, X_test, y_test)])
    print("\nТоп-10 ознак:", list(names), "\n", comparison.to_string(index=False))
    return table, comparison, best, fitted[best]
