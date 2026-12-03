import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
FEATURES_PATH = "E:/laba_results/processed/features.parquet"
MODELS_DIR = ROOT / "models"
SAMPLE_N = 40_000
SEED = 42
BATCH = 1_000_000
ID_COL, TARGET = "key", "fare_amount"
CLASS_COL = "fare_class"
CLASS_BINS = [-np.inf, 10, 15, np.inf]
CLASS_NAMES = ["≤ 10 USD", "10–15 USD", "> 15 USD"]
CAT_COLS = ["time_of_day", "passenger_group"]
TEST_SIZE = 0.2
CV_FOLDS = 5


def fmt(x, nd=3):
    """Число для таблицы: пробел между разрядами, запятая в дробной части."""
    if x is None or pd.isna(x):
        return "-"
    return f"{x:,.{nd}f}".replace(",", " ").replace(".", ",")


def load_sample(path=FEATURES_PATH, n=SAMPLE_N, seed=SEED):
    """Случайная выборка n строк из витрины: потоково, по блокам, с фиксированным seed."""
    pf = pq.ParquetFile(path)
    total = pf.metadata.num_rows
    p = min(1.0, 1.02 * n / total)
    rng = np.random.default_rng(seed)
    parts = []
    for batch in pf.iter_batches(batch_size=BATCH):
        d = batch.to_pandas()
        parts.append(d[rng.random(len(d)) < p])
    df = pd.concat(parts, ignore_index=True)
    if len(df) > n:
        df = df.sample(n=n, random_state=seed).reset_index(drop=True)
    return df, total


def make_xy(df):
    """Признаки без ключа и цели; строки с пропусками (группа «прочие») исключаются; добавляется класс тарифа."""
    feat = [c for c in df.columns if c not in (ID_COL, TARGET)]
    n0 = len(df)
    d = df.dropna(subset=feat + [TARGET]).reset_index(drop=True)
    print(f"строк с пропусками исключено: {n0 - len(d):,}".replace(",", " "))
    d[CLASS_COL] = pd.cut(d[TARGET], bins=CLASS_BINS, labels=False).astype(int)
    return d, d[feat], feat


def split(d, X):
    """Случайное разбиение 80/20, стратификация по классу тарифа, random_state = 42."""
    tr, te = train_test_split(np.arange(len(d)), test_size=TEST_SIZE,
                              stratify=d[CLASS_COL], random_state=SEED)
    return (X.iloc[tr], X.iloc[te],
            d[TARGET].iloc[tr].to_numpy(), d[TARGET].iloc[te].to_numpy(),
            d[CLASS_COL].iloc[tr].to_numpy(), d[CLASS_COL].iloc[te].to_numpy())


def make_pre(num_cols, scale):
    """Категории — one-hot; числовые — стандартизация (для линейной модели) или без изменений (для деревьев)."""
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
        ("num", StandardScaler() if scale else "passthrough", num_cols),
    ])


def build_models(num_cols):
    tree_kw = dict(n_estimators=200, max_depth=15, min_samples_leaf=10, n_jobs=-1, random_state=SEED)
    reg = {
        "Baseline": Pipeline([("pre", make_pre(num_cols, True)),
                              ("m", DummyRegressor(strategy="median"))]),
        "Линейная": Pipeline([("pre", make_pre(num_cols, True)),
                              ("m", LinearRegression())]),
        "Деревья": Pipeline([("pre", make_pre(num_cols, False)),
                             ("m", RandomForestRegressor(**tree_kw))]),
    }
    clf = {
        "Baseline": Pipeline([("pre", make_pre(num_cols, True)),
                              ("m", DummyClassifier(strategy="most_frequent"))]),
        "Линейная": Pipeline([("pre", make_pre(num_cols, True)),
                              ("m", LogisticRegression(max_iter=2000, class_weight="balanced"))]),
        "Деревья": Pipeline([("pre", make_pre(num_cols, False)),
                             ("m", RandomForestClassifier(class_weight="balanced", **tree_kw))]),
    }
    return reg, clf


def evaluate(models_dict, X_tr, y_tr, X_te, y_te, task):
    """task = 'reg' (MAE) или 'clf' (F1 macro). Возвращает таблицу и обученные модели с предсказаниями."""
    if task == "reg":
        cv = KFold(CV_FOLDS, shuffle=True, random_state=SEED)
        scoring, sign = "neg_mean_absolute_error", -1
    else:
        cv = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=SEED)
        scoring, sign = "f1_macro", 1
    rows, fitted = [], {}
    for name, pipe in models_dict.items():
        cvr = cross_validate(pipe, X_tr, y_tr, cv=cv, scoring=scoring)
        s = sign * cvr["test_score"]
        pipe.fit(X_tr, y_tr)
        pred = pipe.predict(X_te)
        row = {"Модель": name, "CV среднее": s.mean(), "CV разброс": s.std()}
        if task == "reg":
            row["Тест"] = mean_absolute_error(y_te, pred)
            row["R²"] = r2_score(y_te, pred)
        else:
            row["Тест"] = f1_score(y_te, pred, average="macro")
            row["accuracy"] = accuracy_score(y_te, pred)
        rows.append(row)
        fitted[name] = (pipe, pred)
    return pd.DataFrame(rows), fitted


def table10(res_reg, res_clf):
    lines = ["| Задача | Модель | Кросс-валидация, среднее ± разброс | Тест |", "|---|---|---|---|"]
    for task, res in [("Регрессия", res_reg), ("Классификация", res_clf)]:
        for _, r in res.iterrows():
            lines.append(f"| {task} | {r['Модель']} | {fmt(r['CV среднее'])} ± {fmt(r['CV разброс'])} "
                         f"| {fmt(r['Тест'])} |")
    return "\n".join(lines)


def save_trees(fit_reg, fit_clf):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(fit_reg["Деревья"][0], MODELS_DIR / "reg_trees.joblib")
    joblib.dump(fit_clf["Деревья"][0], MODELS_DIR / "clf_trees.joblib")
    print(f"модели сохранены в {MODELS_DIR}")


def main():
    t0 = time.time()
    df, total = load_sample()
    d, X, feat = make_xy(df)
    num_cols = [c for c in feat if c not in CAT_COLS]
    X_tr, X_te, yr_tr, yr_te, yc_tr, yc_te = split(d, X)
    print(f"записей в витрине: {total:,}; обучение: {len(X_tr):,}; тест: {len(X_te):,}".replace(",", " "))

    reg, clf = build_models(num_cols)
    res_reg, fit_reg = evaluate(reg, X_tr, yr_tr, X_te, yr_te, "reg")
    res_clf, fit_clf = evaluate(clf, X_tr, yc_tr, X_te, yc_te, "clf")

    print("\nРегрессия:")
    print(res_reg.round(3).to_string(index=False))
    print("\nКлассификация:")
    print(res_clf.round(3).to_string(index=False))
    print("\nТаблица 10:")
    print(table10(res_reg, res_clf))
    save_trees(fit_reg, fit_clf)
    print(f"\nвремя {time.time() - t0:.0f} с")

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

DEPTHS = [1, 2, 4, 8, 16, None]


def depth_curve(X_tr, y_tr, X_te, y_te, depths=DEPTHS):
    """MAE на обучающей и тестовой частях для деревьев разной глубины."""
    pre = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS)],
        remainder="passthrough",
    )
    rows = []
    for depth in depths:
        pipe = Pipeline([
            ("pre", pre),
            ("tree", DecisionTreeRegressor(max_depth=depth, random_state=SEED)),
        ])
        pipe.fit(X_tr, y_tr)
        rows.append({
            "Глубина": "без ограничения" if depth is None else depth,
            "Обучающая MAE": mean_absolute_error(y_tr, pipe.predict(X_tr)),
            "Тестовая MAE": mean_absolute_error(y_te, pipe.predict(X_te)),
        })
    return pd.DataFrame(rows)

import json
from pathlib import Path

import joblib
from sklearn.base import clone
from sklearn.inspection import permutation_importance

MODELS_DIR = Path("E:/laba_results/models")
TOP_N = 10
N_REPEATS = 5


def top_importance(pipe, X_te, y_te, scoring, names):
    """Топ-N признаков по перестановочной важности на тестовой части."""
    res = permutation_importance(
        pipe, X_te, y_te, scoring=scoring,
        n_repeats=N_REPEATS, random_state=SEED, n_jobs=1,
    )
    order = res.importances_mean.argsort()[::-1][:TOP_N]
    return [
        {
            "признак": names[i],
            "важность": float(res.importances_mean[i]),
            "разброс": float(res.importances_std[i]),
        }
        for i in order
    ]


def run_step13():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df, total = load_sample()
    d, X, feat = make_xy(df)
    num_cols = [c for c in feat if c not in CAT_COLS]
    X_tr, X_te, yr_tr, yr_te, yc_tr, yc_te = split(d, X)
    reg, clf = build_models(num_cols)

    best_reg = clone(reg["Деревья"]).fit(X_tr, yr_tr)
    best_clf = clone(clf["Деревья"]).fit(X_tr, yc_tr)
    joblib.dump(best_reg, MODELS_DIR / "regressor.joblib")
    joblib.dump(best_clf, MODELS_DIR / "classifier.joblib")

    names = list(X_te.columns)
    imp = {
        "регрессия, MAE": top_importance(
            best_reg, X_te, yr_te, "neg_mean_absolute_error", names),
        "классификация, F1 macro": top_importance(
            best_clf, X_te, yc_te, "f1_macro", names),
    }
    with open(MODELS_DIR / "importance.json", "w", encoding="utf-8") as f:
        json.dump(imp, f, ensure_ascii=False, indent=2)

    print(f"записей в выборке: {len(d)}; обучение: {len(X_tr)}; тест: {len(X_te)}")
    for task, rows in imp.items():
        print(f"\n{task}:")
        for r in rows[:5]:
            print(f"  {r['признак']}: {r['важность']:.4f} ± {r['разброс']:.4f}")
    print(f"\nмодели и importance.json сохранены в {MODELS_DIR}")


if __name__ == "__main__":
    run_step13()
