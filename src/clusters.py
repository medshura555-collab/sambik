import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
FEATURES_PATH = Path("E:/laba_results/processed/features.parquet")
PLOTS = ROOT / "plots"
SAMPLE_N = 30_000          # размер выборки, в пределах 20–50 тыс.
SEED = 42
BATCH = 1_000_000
ID_COL, TARGET = "key", "fare_amount"
CAT_COLS = ["time_of_day", "passenger_group"]
KS = list(range(2, 11))
K_TABLE = list(range(2, 9))
MIN_SAMPLES = 10
MAX_NOISE = 0.20
SIL_SAMPLE = 5_000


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


def make_matrix(df):
    """Признаки без ключа и цели; категории в one-hot; строки с пропусками (группа «прочие») исключаются."""
    X = pd.get_dummies(df.drop(columns=[ID_COL, TARGET]), columns=CAT_COLS, dtype=float)
    n0 = len(X)
    X = X.dropna().reset_index(drop=True)
    print(f"строк с пропусками исключено: {n0 - len(X):,}".replace(",", " "))
    return X


def kmeans_scan(Xs, ks=KS):
    rows = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Xs)
        sil = silhouette_score(Xs, km.labels_, sample_size=SIL_SAMPLE, random_state=SEED)
        rows.append({"k": k, "инерция": km.inertia_, "силуэт": sil})
        print(f"k = {k}: инерция {fmt(km.inertia_, 0)}, силуэт {fmt(sil)}")
    return pd.DataFrame(rows)


def plot_scan(scan, show=False):
    PLOTS.mkdir(parents=True, exist_ok=True)
    path = PLOTS / "clusters_elbow_silhouette.png"
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].plot(scan["k"], scan["инерция"], "o-", color="tab:blue")
    ax[0].set(title="Метод локтя (KMeans)", xlabel="Число кластеров k, шт.",
              ylabel="Инерция, ед. стандартизованных признаков")
    ax[1].plot(scan["k"], scan["силуэт"], "o-", color="tab:orange")
    ax[1].set(title="Средний силуэт (KMeans)", xlabel="Число кластеров k, шт.",
              ylabel="Средний силуэт, безразмерный")
    for a in ax:
        a.set_xticks(KS)
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    if show:
        plt.show()
    else:
        plt.close(fig)
    print(f"рисунок: {path}")
    return path


def dbscan_pick(Xs, min_samples=MIN_SAMPLES, max_noise=MAX_NOISE):
    """Кандидаты eps — квантили k-расстояний. Берётся eps с шумом не выше max_noise,
    не менее двух кластеров и максимальным силуэтом (по точкам без шума)."""
    dist, _ = NearestNeighbors(n_neighbors=min_samples).fit(Xs).kneighbors(Xs)
    kd = dist[:, -1]
    eps_list = np.unique(np.round(np.quantile(kd, np.linspace(0.3, 0.99, 15)), 3))
    rows = []
    for eps in eps_list:
        lab = DBSCAN(eps=float(eps), min_samples=min_samples).fit_predict(Xs)
        mask = lab != -1
        k = len(np.unique(lab[mask]))
        sil = np.nan
        if k >= 2:
            sil = silhouette_score(Xs[mask], lab[mask],
                                   sample_size=min(SIL_SAMPLE, int(mask.sum())), random_state=SEED)
        rows.append({"eps": float(eps), "кластеров": k,
                     "доля шума": float(np.mean(~mask)), "силуэт": sil})
    tab = pd.DataFrame(rows)
    ok = tab[(tab["доля шума"] <= max_noise) & (tab["кластеров"] >= 2)]
    best = ok.loc[ok["силуэт"].idxmax()] if len(ok) else None
    return tab, best


def print_table8(scan, best):
    print("\nТаблица 8 (строки для Word):")
    print("| Метод | Кластеров | Инерция | Силуэт | Доля шума |")
    print("|---|---|---|---|---|")
    for _, r in scan[scan["k"].isin(K_TABLE)].iterrows():
        k = int(r["k"])
        print(f"| KMeans, k = {k} | {k} | {fmt(r['инерция'], 0)} | {fmt(r['силуэт'])} | - |")
    if best is not None:
        print(f"| DBSCAN, eps = {fmt(best['eps'])} | {int(best['кластеров'])} | - | "
              f"{fmt(best['силуэт'])} | {fmt(best['доля шума'] * 100, 1)} % |")


def main():
    t0 = time.time()
    df, total = load_sample()
    X = make_matrix(df)
    Xs = StandardScaler().fit_transform(X)
    print(f"записей в витрине: {total:,}; в выборке: {len(Xs):,}; признаков: {Xs.shape[1]}"
          .replace(",", " "))

    scan = kmeans_scan(Xs)
    plot_scan(scan)
    sub = scan[scan["k"].isin(K_TABLE)]
    best_k = int(sub.loc[sub["силуэт"].idxmax(), "k"])
    print(f"\nМаксимум силуэта при k = {best_k} (окончательный выбор — по локтю и силуэту)")

    tab, best = dbscan_pick(Xs)
    print("\nDBSCAN, кандидаты eps:")
    print(tab.round(3).to_string(index=False))
    if best is None:
        print("ВНИМАНИЕ: нет eps с шумом не выше 20 % и не менее двух кластеров")
    else:
        print(f"\nВыбран eps = {best['eps']:.3f}: кластеров {int(best['кластеров'])}, "
              f"шум {best['доля шума'] * 100:.1f} %, силуэт {best['силуэт']:.3f}")

    print_table8(scan, best)
    print(f"\nвремя {time.time() - t0:.0f} с")

from sklearn.decomposition import PCA
from scipy.stats import chi2_contingency

PCA_SAMPLE_PLOT = 5_000
GROUP_COL = "passenger_group"
LABELS = {
    "pickup_zone_freq": "частая зона посадки",
    "dropoff_zone_freq": "частая зона высадки",
    "time_of_day_ночь": "поездка ночью",
    "time_of_day_утро": "поездка утром",
    "time_of_day_день": "поездка днём",
    "time_of_day_вечер": "поездка вечером",
    "passenger_group_1 пасс.": "один пассажир",
    "passenger_group_2 пасс.": "два пассажира",
    "passenger_group_3–6 пасс.": "3–6 пассажиров",
    "passenger_group_прочие": "прочие пассажиры",
    "year": "год",
    "month": "месяц",
    "day_of_week": "день недели",
    "is_weekend": "выходной",
    "hour_sin": "час (sin)",
    "hour_cos": "час (cos)",
    "month_sin": "месяц (sin)",
    "month_cos": "месяц (cos)",
    "group_count": "размер группы пассажиров",
    "group_median_distance_km": "медиана расстояния группы",
    "distance_dev_km": "отклонение расстояния от медианы группы",
    "text_len_chars": "длина описания",
    "flag_word_night": "слово «ночь» в описании",
    "flag_word_evening": "слово «вечер» в описании",
    "pickup_longitude": "долгота посадки",
    "passenger_count": "число пассажиров",
}


def final_fit(df, k):
    """Тот же отбор строк и признаков, что в make_matrix, с сохранением привязки к записям."""
    X = pd.get_dummies(df.drop(columns=[ID_COL, TARGET]), columns=CAT_COLS, dtype=float)
    ok = X.notna().all(axis=1).to_numpy()
    d = df.loc[ok].reset_index(drop=True)
    X = X.loc[ok].reset_index(drop=True)
    Xs = StandardScaler().fit_transform(X)
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Xs)
    d["cluster"] = km.labels_
    return d, X, Xs


def plot_pca(Xs, labels, show=False):
    pca = PCA(random_state=SEED).fit(Xs)
    ratio = pca.explained_variance_ratio_
    cum = np.cumsum(ratio)
    Z = pca.transform(Xs)
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(Z), size=min(PCA_SAMPLE_PLOT, len(Z)), replace=False)

    PLOTS.mkdir(parents=True, exist_ok=True)
    path = PLOTS / "clusters_pca.png"
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    m = min(10, len(ratio))
    x = np.arange(1, m + 1)
    ax[0].bar(x, ratio[:m] * 100, color="tab:blue", label="доля компоненты")
    ax[0].plot(x, cum[:m] * 100, "o-", color="tab:orange", label="накопленная доля")
    ax[0].set(title="Доля объяснённой дисперсии (PCA)",
              xlabel="Номер главной компоненты, шт.",
              ylabel="Доля дисперсии, %")
    ax[0].set_xticks(x)
    ax[0].legend()
    ax[0].grid(alpha=0.3)

    sc = ax[1].scatter(Z[idx, 0], Z[idx, 1], c=labels[idx], cmap="tab10", s=6, alpha=0.6)
    ax[1].set(title=f"Кластеры в плоскости двух главных компонент (выборка {len(idx):,})".replace(",", " "),
              xlabel=f"PC1, доля дисперсии {fmt(ratio[0] * 100, 1)} %",
              ylabel=f"PC2, доля дисперсии {fmt(ratio[1] * 100, 1)} %")
    ax[1].legend(*sc.legend_elements(), title="Кластер", fontsize=8)
    ax[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    if show:
        plt.show()
    else:
        plt.close(fig)
    print(f"рисунок: {path}")
    print(f"доля дисперсии PC1 + PC2: {fmt(cum[1] * 100, 1)} %")
    return pca


def passport(d, X, Xs, top=3):
    """Паспорт кластера: размер, медиана тарифа, признаки с наибольшим отклонением от среднего."""
    z = pd.DataFrame(Xs, columns=X.columns)
    z["cluster"] = d["cluster"].to_numpy()
    means = z.groupby("cluster").mean()
    out = []
    for c in means.index:
        m = means.loc[c]
        order = m.abs().sort_values(ascending=False).index[:top]
        feats = [f"{LABELS.get(f, f)} ({'выше' if m[f] > 0 else 'ниже'} среднего)" for f in order]
        sub = d[d["cluster"] == c]
        out.append({
            "Кластер": int(c),
            "Размер, %": round(len(sub) / len(d) * 100, 1),
            "Отличительные признаки": "; ".join(feats),
            "Медиана цели": round(sub[TARGET].median(), 2),
        })
    return pd.DataFrame(out)


def crosstab_check(d, group_col=GROUP_COL):
    ct = pd.crosstab(d["cluster"], d[group_col])
    pct = pd.crosstab(d["cluster"], d[group_col], normalize="index") * 100
    chi2, p, dof, _ = chi2_contingency(ct)
    n = ct.values.sum()
    v = np.sqrt(chi2 / (n * (min(ct.shape) - 1)))
    return ct, pct, v

if __name__ == "__main__":
    main()