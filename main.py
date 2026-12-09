"""Точка входу.  python main.py [--phase 1 2 3] [--show]"""
import argparse
import warnings

import joblib
import matplotlib

import config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", nargs="+", type=int, default=[1, 2, 3],
                        choices=[1, 2, 3], help="3 = фази 3 і 4 (моделі та оцінка)")
    parser.add_argument("--show", action="store_true", help="показувати графіки у вікнах")
    args = parser.parse_args()
    if not args.show:
        matplotlib.use("Agg")
    warnings.filterwarnings("ignore", category=FutureWarning)

    from handlers import (classification_handler, data_handler, eda_handler,
                          evaluation_handler, preprocessing_handler, regression_handler,
                          validation_handler)

    data_handler.overview(data_handler.load_data())
    df = data_handler.prepare()

    if 1 in args.phase:
        eda_handler.phase1(df, args.show)
    if 2 in args.phase:
        eda_handler.phase2(df, args.show)
    if 3 in args.phase:
        reg_data, clf_data, dates = preprocessing_handler.split(df)
        reg_table, reg_name, reg_model = regression_handler.run(reg_data)
        clf_table, selection, clf_name, clf_model = classification_handler.run(clf_data, dates, args.show)
        evaluation_handler.error_analysis(df, reg_model, reg_data, args.show)
        validation_handler.random_split_check(df)

        clf_data[1].assign(actual=clf_data[3], predicted=clf_model.predict(clf_data[1])) \
            .to_csv(config.OUT / "classification_predictions.csv", index=False)
        reg_table.to_csv(config.OUT / "regression_results.csv", index=False)
        clf_table.to_csv(config.OUT / "classification_results.csv", index=False)
        selection.to_csv(config.OUT / "feature_selection_results.csv", index=False)
        joblib.dump(reg_model, config.OUT / "best_regression_model.pkl")
        joblib.dump(clf_model, config.OUT / "best_classification_model.pkl")
        print(f"\nГотово. Регресія: {reg_name}; класифікація: {clf_name}")


if __name__ == "__main__":
    main()
