# ---------- Шаг 7: текст ----------
import re
from collections import Counter

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

RAW_PATH = "E:/laba_results/clean_final.parquet"
STOP = {"и", "в", "на", "с", "к", "по"}
WEEKDAYS = ["понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье"]
TIME_OF_DAY = ["ночь", "утро", "день", "вечер"]           # часы 0–5, 6–11, 12–17, 18–23
NUM_WORDS = {1: "один", 2: "два", 3: "три", 4: "четыре", 5: "пять", 6: "шесть"}
AIRPORTS = {                                              # приблизительные рамки координат посадки
    "джон кеннеди": (-73.83, -73.75, 40.63, 40.66),
    "ла гуардия": (-73.89, -73.86, 40.76, 40.78),
    "ньюорк": (-74.19, -74.16, 40.68, 40.70),
}
GROUP_OF = {1: "1 пасс.", 2: "2 пасс.", 3: "3–6 пасс.", 4: "3–6 пасс.", 5: "3–6 пасс.", 6: "3–6 пасс."}

# регулярные выражения для сущностей предметной области
RE_AIRPORT = re.compile(r"аэропорт (джон кеннеди|ла гуардия|ньюорк)")
RE_PASSENGERS = re.compile(r"пассажиров (один|два|три|четыре|пять|шесть)")
RE_TIME = re.compile(r"\b(ночь|утро|день|вечер)\b")


def clean_text(s):
    """Очистка: нижний регистр, ё→е, ссылки, всё кроме кириллицы, лишние пробелы."""
    s = s.lower().replace("ё", "е")
    s = re.sub(r"https?://\S+|www\.\S+", " ", s)
    s = re.sub(r"[^а-я\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def tokenize(s):
    """Токенизация по словам, без коротких токенов и стоп-слов."""
    return [t for t in re.findall(r"[а-я]+", s) if len(t) > 1 and t not in STOP]


def extract_entities(text):
    """Сущности по регулярным выражениям: аэропорт, число пассажиров, время суток."""
    return {
        "аэропорт": RE_AIRPORT.findall(text),
        "пассажиры": RE_PASSENGERS.findall(text),
        "время": RE_TIME.findall(text),
    }


def trip_text(tod, wd, airport, pas):
    """Текстовое описание поездки из полей."""
    parts = [tod, wd]
    if airport:
        parts.append("аэропорт " + airport)
    parts.append("пассажиров " + NUM_WORDS[pas])
    return " ".join(parts)


def combo_counts(path=RAW_PATH, batch_size=1_000_000):
    """Число записей по комбинациям: год, время суток, день недели, аэропорт посадки, пассажиры (1–6)."""
    cols = ["pickup_datetime", "pickup_longitude", "pickup_latitude", "passenger_count"]
    pf = pq.ParquetFile(path)
    parts = []
    for batch in pf.iter_batches(batch_size=batch_size, columns=cols):
        d = batch.to_pandas()
        ts = pd.to_datetime(d["pickup_datetime"], errors="coerce")
        ok = ts.notna() & d[cols[1:]].notna().all(axis=1) & d["passenger_count"].between(1, 6)
        d, ts = d[ok], ts[ok]
        lon = d["pickup_longitude"].to_numpy()
        lat = d["pickup_latitude"].to_numpy()
        airport = np.full(len(d), "", dtype=object)
        for name, (x0, x1, y0, y1) in AIRPORTS.items():
            airport[(lon >= x0) & (lon <= x1) & (lat >= y0) & (lat <= y1)] = name
        b = pd.DataFrame({
            "year": ts.dt.year.to_numpy(),
            "tod": np.array(TIME_OF_DAY)[ts.dt.hour.to_numpy() // 6],
            "wd": np.array(WEEKDAYS)[ts.dt.dayofweek.to_numpy()],
            "airport": airport,
            "pas": d["passenger_count"].astype(int).to_numpy(),
        })
        parts.append(b.groupby(list(b.columns)).size().rename("n").reset_index())
    keys = ["year", "tod", "wd", "airport", "pas"]
    return pd.concat(parts).groupby(keys)["n"].sum().reset_index()


def with_text(combos):
    """Добавляет текст, токены и группу пассажиров к таблице комбинаций."""
    c = combos.copy()
    c["text"] = [trip_text(t, w, a, p) for t, w, a, p in zip(c["tod"], c["wd"], c["airport"], c["pas"])]
    c["tokens"] = [tokenize(clean_text(t)) for t in c["text"]]
    c["grp"] = c["pas"].map(GROUP_OF)
    return c


def freq_tables(c, top=5):
    """Частотный словарь слов и биграмм (с учётом числа записей)."""
    words, bigrams = Counter(), Counter()
    for toks, n in zip(c["tokens"], c["n"]):
        for w, k in Counter(toks).items():
            words[w] += k * n
        for b in zip(toks, toks[1:]):
            bigrams[" ".join(b)] += n
    return words.most_common(top), bigrams.most_common(top)


def share_by_year(c, words):
    """Доля записей, в описании которых встречается слово, по годам."""
    total = c.groupby("year")["n"].sum()
    out = {}
    for w in words:
        mask = c["tokens"].map(lambda t: w in t)
        out[w] = c[mask].groupby("year")["n"].sum().reindex(total.index, fill_value=0) / total
    return pd.DataFrame(out)


def tfidf_top(c, top=5):
    """TF-IDF: группы пассажиров — документы; возвращает top слов для каждой группы."""
    tf = {}
    for g, sub in c.groupby("grp"):
        cnt = Counter()
        for toks, n in zip(sub["tokens"], sub["n"]):
            for w, k in Counter(toks).items():
                cnt[w] += k * n
        total = sum(cnt.values())
        tf[g] = {w: v / total for w, v in cnt.items()}
    N = len(tf)
    df = Counter(w for d in tf.values() for w in d)
    idf = {w: np.log((1 + N) / (1 + df[w])) + 1 for w in df}
    return {g: sorted(((w, d[w] * idf[w]) for w in d), key=lambda x: -x[1])[:top]
            for g, d in tf.items()}