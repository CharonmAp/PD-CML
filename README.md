# COVID-19: аналіз і моделі

    pip install -r requirements.txt
    python main.py              # усе
    python main.py --phase 1 2  # лише аналіз
    python main.py --show       # графіки у вікнах

CSV `owid-covid-data.csv` покладіть у `data/`:
https://raw.githubusercontent.com/owid/covid-19-data/master/public/data/owid-covid-data.csv

| Файл | Що робить |
|---|---|
| main.py | запуск фаз |
| config.py | шляхи, країни, ознаки, розміри вибірок |
| handlers/data_handler.py | завантаження, очищення, нові ознаки |
| handlers/eda_handler.py | статистика й графіки (Phase 1-2) |
| handlers/preprocessing_handler.py | кодування, масштабування, поділ за часом |
| handlers/regression_handler.py | регресія |
| handlers/classification_handler.py | класифікація, CV, GridSearch, SelectKBest |
| handlers/evaluation_handler.py | прогнози й аналіз помилок |
| handlers/validation_handler.py | порівняння з випадковим поділом |
| analysis.ipynb | той самий проєкт у Jupyter |
| reports/ | тексти для презентації |

Повний запуск на одному ядрі триває кілька хвилин (найдовше GridSearchCV).
