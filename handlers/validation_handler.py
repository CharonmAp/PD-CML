"""Порівняння: наскільки випадковий поділ завищує оцінку."""
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
import config
from handlers.classification_handler import make_pipeline
from handlers.preprocessing_handler import add_case_lags, drop_unknown


def random_split_check(df):
    """Стара постановка: перемішані тижні та накопичені значення поточного тижня."""
    df = drop_unknown(add_case_lags(df))
    if config.ML_SAMPLE and len(df) > config.ML_SAMPLE:
        df = df.sample(config.ML_SAMPLE, random_state=config.SEED)
    X = df[config.NUM_FEATURES + config.CAT_FEATURES]
    y = (df["new_cases"] > config.THRESHOLD).astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SHARE, stratify=y, random_state=config.SEED)
    model = make_pipeline(RandomForestClassifier(random_state=config.SEED, n_jobs=-1))
    score = f1_score(y_test, model.fit(X_train, y_train).predict(X_test))
    print(f"\nДля порівняння, випадковий поділ (НЕ прогноз майбутнього): F1 = {score:.3f}")
    return score
