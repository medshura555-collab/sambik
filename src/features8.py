import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.features import AIRPORTS, TIME_OF_DAY, WEEKDAYS, with_text, extract_entities

CLEAN_PATH = "E:/laba_results/clean_final.parquet"
OUT_PATH = Path("E:/laba_results/processed/features.parquet")
COLS_IN = ["key", "fare_amount", "pickup_datetime", "pickup_longitude", "pickup_latitude",
           "dropoff_longitude", "dropoff_latitude", "passenger_count"]
TARGET = "fare_amount"
BATCH = 1_000_000
EPOCH = pd.Timestamp("2009-01-01")
ZONE_STEP, ZONE_X0, ZONE_Y0, ZONE_NX, ZONE_NY = 0.03, -74.3, 40.45, 24, 19
N_ZONES = ZONE_NX * ZONE_NY
N_GROUPS = 7                                   # 0 = прочие (0 и больше 6), 1–6 = группы
DIST_BIN, DIST_MAX = 0.01, 100.0
N_BINS = int(DIST_MAX / DIST_BIN)
CORR_LIMIT, MODE_LIMIT = 0.9, 0.95
AIRPORT_NAMES = ["нет", *AIRPORTS]
PASS_NAMES = np.array(["прочие", "1 пасс.", "2 пасс.", "3–6 пасс.", "3–6 пасс.", "3–6 пасс.", "3–6 пасс."])
TEXT_NAMES = ["text_len_chars", "text_n_words", "text_n_entities", "flag_word_airport",
              "flag_word_one", "flag_word_night", "flag_word_evening"]
SOURCES = {
    "Категории": ["pickup_zone_freq", "dropoff_zone_freq", "pickup_airport", "time_of_day",
                  "passenger_group"],
    "Дата": ["year", "month", "day_of_week", "is_weekend", "days_since_start",
             "hour_sin", "hour_cos", "month_sin", "month_cos"],
    "Агрегаты по группе": ["group_count", "group_median_distance_km", "distance_dev_km"],
    "Текст": TEXT_NAMES,
    "Исходные числовые": ["pickup_longitude", "pickup_latitude", "dropoff_longitude",
                          "dropoff_latitude", "passenger_count", "distance_km"],
}
ALL = [c for cols in SOURCES.values() for c in cols]
STRING_COLS = ["pickup_airport", "time_of_day", "passenger_group"]
NUMERIC = [c for c in ALL if c not in STRING_COLS]


def haversine_km(lon1, lat1, lon2, lat2):
    la1, la2 = np.radians(lat1), np.radians(lat2)
    dla = la2 - la1
    dlo = np.radians(lon2 - lon1)
    a = np.sin(dla / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin(dlo / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def zone_code(lon, lat):
    """Код ячейки 0,03° внутри рамки города; -1 вне рамки."""
    x = np.floor((lon - ZONE_X0) / ZONE_STEP)
    y = np.floor((lat - ZONE_Y0) / ZONE_STEP)
    inside = (x >= 0) & (x < ZONE_NX) & (y >= 0) & (y < ZONE_NY)
    return np.where(inside, x * ZONE_NY + y, -1).astype(np.int64)


def airport_code(lon, lat):
    code = np.zeros(len(lon), dtype=np.int64)
    for i, (x0, x1, y0, y1) in enumerate(AIRPORTS.values(), start=1):
        code[(lon >= x0) & (lon <= x1) & (lat >= y0) & (lat <= y1)] = i
    return code


def text_lookup():
    """Признаки текста для всех комбинаций: время × день недели × аэропорт × пассажиры 1–6."""
    rows = [(t, w, a, p) for t in TIME_OF_DAY for w in WEEKDAYS
            for a in ["", *AIRPORTS] for p in range(1, 7)]
    t = with_text(pd.DataFrame(rows, columns=["tod", "wd", "airport", "pas"]))
    out = pd.DataFrame({
        "text_len_chars": t["text"].str.len(),
        "text_n_words": t["text"].str.split().str.len(),
        "text_n_entities": t["text"].map(lambda s: sum(len(v) for v in extract_entities(s).values())),
        "flag_word_airport": t["tokens"].map(lambda x: int("аэропорт" in x)),
        "flag_word_one": t["tokens"].map(lambda x: int("один" in x)),
        "flag_word_night": t["tokens"].map(lambda x: int("ночь" in x)),
        "flag_word_evening": t["tokens"].map(lambda x: int("вечер" in x)),
    })
    return out[TEXT_NAMES].to_numpy(dtype=float)


def prepare(batch, lookup):
    """Признаки одного блока; строки с пустыми полями пропускаются."""
    d = batch.to_pandas()
    ts = pd.to_datetime(d["pickup_datetime"], errors="coerce")
    need = ["pickup_longitude", "pickup_latitude", "dropoff_longitude", "dropoff_latitude",
            "passenger_count", TARGET]
    ok = (ts.notna() & d[need].notna().all(axis=1)).to_numpy()
    d = d[ok].reset_index(drop=True)
    ts = ts[ok].reset_index(drop=True)
    lon1, lat1 = d["pickup_longitude"].to_numpy(float), d["pickup_latitude"].to_numpy(float)
    lon2, lat2 = d["dropoff_longitude"].to_numpy(float), d["dropoff_latitude"].to_numpy(float)
    pas = d["passenger_count"].to_numpy(float).astype(np.int64)
    hour = ts.dt.hour.to_numpy()
    dow = ts.dt.dayofweek.to_numpy()
    month = ts.dt.month.to_numpy()
    tod = hour // 6
    ap = airport_code(lon1, lat1)
    grp = np.where((pas >= 1) & (pas <= 6), pas, 0)
    code = ((tod * 7 + dow) * 4 + ap) * 6 + (np.clip(pas, 1, 6) - 1)
    tx = lookup[code]
    tx[grp == 0] = np.nan                       # текст не строится для групп «прочие»
    f = pd.DataFrame({
        "key": d["key"].to_numpy(),
        TARGET: d[TARGET].to_numpy(float),
        "pickup_zone_code": zone_code(lon1, lat1),
        "dropoff_zone_code": zone_code(lon2, lat2),
        "pickup_airport": np.array(AIRPORT_NAMES)[ap],
        "time_of_day": np.array(TIME_OF_DAY)[tod],
        "passenger_group": PASS_NAMES[grp],
        "year": ts.dt.year.to_numpy().astype(np.int64),
        "month": month.astype(np.int64),
        "day_of_week": dow.astype(np.int64),
        "is_weekend": (dow >= 5).astype(np.int64),
        "days_since_start": (ts.dt.normalize() - EPOCH).dt.days.to_numpy().astype(np.int64),
        "hour_sin": np.sin(2 * np.pi * hour / 24),
        "hour_cos": np.cos(2 * np.pi * hour / 24),
        "month_sin": np.sin(2 * np.pi * (month - 1) / 12),
        "month_cos": np.cos(2 * np.pi * (month - 1) / 12),
        "pickup_longitude": lon1, "pickup_latitude": lat1,
        "dropoff_longitude": lon2, "dropoff_latitude": lat2,
        "passenger_count": pas,
        "distance_km": haversine_km(lon1, lat1, lon2, lat2),
        "grp": grp,
    })
    for i, name in enumerate(TEXT_NAMES):
        f[name] = tx[:, i]
    return f


def pass1(lookup):
    """Проход 1: частоты зон, число записей и медиана расстояния по группам."""
    pf = pq.ParquetFile(CLEAN_PATH)
    zp = np.zeros(N_ZONES + 1, np.int64)
    zd = np.zeros(N_ZONES + 1, np.int64)
    gcount = np.zeros(N_GROUPS, np.int64)
    ghist = np.zeros(N_GROUPS * N_BINS, np.int64)
    n = 0
    for batch in pf.iter_batches(batch_size=BATCH, columns=COLS_IN):
        f = prepare(batch, lookup)
        n += len(f)
        zp += np.bincount(f["pickup_zone_code"].to_numpy() + 1, minlength=N_ZONES + 1)
        zd += np.bincount(f["dropoff_zone_code"].to_numpy() + 1, minlength=N_ZONES + 1)
        g = f["grp"].to_numpy()
        gcount += np.bincount(g, minlength=N_GROUPS)
        b = np.clip(f["distance_km"].to_numpy() // DIST_BIN, 0, N_BINS - 1).astype(np.int64)
        ghist += np.bincount(g * N_BINS + b, minlength=N_GROUPS * N_BINS)
    med = np.full(N_GROUPS, np.nan)
    for g in range(N_GROUPS):
        h = ghist[g * N_BINS:(g + 1) * N_BINS]
        if h.sum():
            cum = np.cumsum(h)
            med[g] = (np.searchsorted(cum, cum[-1] / 2) + 0.5) * DIST_BIN
    total = pf.metadata.num_rows
    print(f"строк в clean: {total:,}; в витрине: {n:,}; пропущено: {total - n:,}".replace(",", " "))
    return {"n": n, "zp": zp, "zd": zd, "gcount": gcount, "gmed": med}


def add_features(f, st):
    n = st["n"]
    f["pickup_zone_freq"] = st["zp"][f["pickup_zone_code"].to_numpy() + 1] / n
    f["dropoff_zone_freq"] = st["zd"][f["dropoff_zone_code"].to_numpy() + 1] / n
    g = f["grp"].to_numpy()
    f["group_count"] = st["gcount"][g]
    f["group_median_distance_km"] = st["gmed"][g]
    f["distance_dev_km"] = f["distance_km"].to_numpy() - st["gmed"][g]
    return f


class PairCorr:
    """Попарная корреляция Пирсона по блокам (учитываются строки, где оба значения есть)."""

    def __init__(self, p, shift):
        self.shift = shift
        self.n = np.zeros((p, p))
        self.sx = np.zeros((p, p))
        self.sxx = np.zeros((p, p))
        self.sxy = np.zeros((p, p))

    def update(self, X):
        M = ~np.isnan(X)
        Xc = np.where(M, X - self.shift, 0.0)
        Mf = M.astype(float)
        self.n += Mf.T @ Mf
        self.sx += Xc.T @ Mf
        self.sxx += (Xc ** 2).T @ Mf
        self.sxy += Xc.T @ Xc

    def corr(self):
        n, sx, sxx, sxy = self.n, self.sx, self.sxx, self.sxy
        sy, syy = sx.T, sxx.T
        cov = n * sxy - sx * sy
        vx = n * sxx - sx ** 2
        vy = n * syy - sy ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            return cov / np.sqrt(vx * vy)


def run_checks(st, lookup):
    """Проход 2: доля самого частого значения и корреляции."""
    counts = {c: pd.Series(dtype="int64") for c in ALL}
    pc = None
    for batch in pq.ParquetFile(CLEAN_PATH).iter_batches(batch_size=BATCH, columns=COLS_IN):
        f = add_features(prepare(batch, lookup), st)
        X = f[NUMERIC].to_numpy(float)
        if pc is None:
            pc = PairCorr(len(NUMERIC), np.nan_to_num(np.nanmean(X, axis=0)))
        pc.update(X)
        for c in ALL:
            s = f[c]
            if s.dtype.kind == "f":
                s = s.round(3)
            counts[c] = counts[c].add(s.value_counts(dropna=False), fill_value=0)
    return counts, pc.corr()


def select(counts, corr, n):
    """Отбор: почти постоянные столбцы и одна из пары с |r| > 0,9 (остаётся первый по порядку)."""
    kept, dropped, kept_num = [], {}, []
    num_idx = {c: i for i, c in enumerate(NUMERIC)}
    for c in ALL:
        share = counts[c].max() / n
        if share > MODE_LIMIT:
            dropped[c] = f"почти постоянный: {share * 100:.1f} % строк одно значение".replace(".", ",")
            continue
        if c in num_idx:
            for k in kept_num:
                r = corr[num_idx[c], num_idx[k]]
                if abs(r) > CORR_LIMIT:
                    dropped[c] = f"|r| = {abs(r):.3f} с «{k}»".replace(".", ",")
                    break
            if c in dropped:
                continue
            kept_num.append(c)
        kept.append(c)
    return kept, dropped


def write(st, lookup, kept):
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    for batch in pq.ParquetFile(CLEAN_PATH).iter_batches(batch_size=BATCH, columns=COLS_IN):
        out = add_features(prepare(batch, lookup), st)[["key", TARGET, *kept]]
        table = pa.Table.from_pandas(out, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(str(OUT_PATH), table.schema)
        writer.write_table(table)
    writer.close()


def main():
    t0 = time.time()
    lookup = text_lookup()
    st = pass1(lookup)
    counts, corr = run_checks(st, lookup)
    kept, dropped = select(counts, corr, st["n"])

    print("\nОтбор:")
    for c in ALL:
        status = "оставлена" if c in kept else f"отброшена, {dropped[c]}"
        print(f"  {c}: {status}")

    print("\nТаблица 7 (источник | колонок | примеры | отброшено):")
    for name, cols in SOURCES.items():
        k = [c for c in cols if c in kept]
        d = [c for c in cols if c in dropped]
        print(f"{name} | {len(k)} | {', '.join(k[:3])} | {len(d)} ({', '.join(d) if d else '—'})")
    print(f"Итого | {len(kept)} | — | {len(dropped)}")
    if len(kept) < 20:
        print("ВНИМАНИЕ: признаков после отбора меньше 20")

    write(st, lookup, kept)
    print(f"\nВитрина записана: {OUT_PATH}; колонок без ключа и цели: {len(kept)}; "
          f"время {time.time() - t0:.0f} с")


if __name__ == "__main__":
    main()