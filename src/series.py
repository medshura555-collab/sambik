import numpy as np
import pandas as pd
import pyarrow.parquet as pq

RAW_PATH = "E:/laba_results/clean_final.parquet"
GROUPS = [1, 2, 3, 4]   # не редкие группы (каждая больше 1 % записей)
H = 12                  # длина хвоста, месяцев
SEASON = 12             # период сезонности, месяцев
K = 3                   # окно правила «среднее за k периодов»


def group_monthly(path=RAW_PATH, groups=GROUPS, start="2009-01", last="2015-06"):
    """Средний тариф и число записей по месяцам отдельно для каждой группы пассажиров.
    Читает parquet блоками, в памяти держится только счётчик по месяцам и группам."""
    index = pd.date_range(start, last, freq="MS")
    n, G = len(index), len(groups)
    base = np.datetime64(start, "M").astype(np.int64)
    cnt = np.zeros(n * G, dtype=np.int64)
    tot = np.zeros(n * G, dtype=np.float64)
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=1_000_000,
                                 columns=["fare_amount", "passenger_count", "pickup_datetime"]):
        idx = {nm: j for j, nm in enumerate(batch.schema.names)}
        fare = batch.column(idx["fare_amount"]).to_numpy(zero_copy_only=False).astype(np.float64)
        pc = batch.column(idx["passenger_count"]).to_numpy(zero_copy_only=False).astype(np.float64)
        ts = batch.column(idx["pickup_datetime"]).to_numpy(zero_copy_only=False)
        ok = ~np.isnan(fare) & ~np.isnan(pc) & ~np.isnat(ts)
        m = ts[ok].astype("datetime64[M]").astype(np.int64) - base
        g = pc[ok]
        f = fare[ok]
        inside = (m >= 0) & (m < n)
        m, g, f = m[inside], g[inside], f[inside]
        for j, grp in enumerate(groups):
            s = g == grp
            key = m[s] * G + j
            cnt += np.bincount(key, minlength=n * G)
            tot += np.bincount(key, weights=f[s], minlength=n * G)
    cnt = cnt.reshape(n, G)
    tot = tot.reshape(n, G)
    mean = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
    mean_df = pd.DataFrame(mean, index=index, columns=[f"g{g}" for g in groups])
    cnt_df = pd.DataFrame(cnt, index=index, columns=[f"n{g}" for g in groups])
    return mean_df, cnt_df


def naive_forecasts(y, h=H, season=SEASON, k=K):
    """Три наивных прогноза на последние h периодов, построенные по обучающей части ряда."""
    assert h <= season, "для сезонного наивного прогноза длина хвоста не больше периода"
    train = y.iloc[:-h]
    last = np.repeat(train.iloc[-1], h)
    seasonal = np.array([train.iloc[len(train) + i - season] for i in range(h)])
    mean_k = np.repeat(train.iloc[-k:].mean(), h)
    return {
        "Последнее значение": last,
        "Сезонный наивный прогноз": seasonal,
        f"Среднее за {k} периодов": mean_k,
    }


def forecast_errors(actual, forecast):
    """MAE и MAPE (в процентах)."""
    a = np.asarray(actual, dtype=float)
    f = np.asarray(forecast, dtype=float)
    err = np.abs(a - f)
    return float(err.mean()), float((err / np.abs(a)).mean() * 100)


def evaluate_group(y, h=H):
    """Таблица ошибок трёх наивных правил на хвосте длиной h."""
    test = y.iloc[-h:].to_numpy()
    rows = []
    for name, fc in naive_forecasts(y, h).items():
        mae, mape = forecast_errors(test, fc)
        rows.append({"правило": name, "MAE": mae, "MAPE, %": mape})
    return pd.DataFrame(rows)