"""Ortak fonksiyonlar: veriyi veritabanından okuma, özellik üretme, öneri hesaplama ve kaydetme.
train.py ve app.py bu dosyayı kullanır."""
import numpy as np
import pandas as pd
from psycopg2.extras import execute_values

FEATURES = ["user_mean", "user_count", "movie_mean", "movie_count", "genre_affinity"]


def query_df(cur, sql, params=None):
    """SQL çalıştır, sonucu DataFrame olarak döndür."""
    cur.execute(sql, params)
    return pd.DataFrame(cur.fetchall(), columns=[d[0] for d in cur.description])


def load_from_db(cur):
    """Modelin ihtiyaç duyduğu veriyi SQL ile çeker (CSV kullanılmaz)."""
    ratings = query_df(cur, "SELECT user_id, movie_id, rating FROM ratings")
    ratings["rating"] = ratings["rating"].astype(float)          # NUMERIC -> float
    movie_genres = query_df(cur, """
        SELECT mg.movie_id, g.name AS genre
        FROM movie_genres mg
        JOIN genres g ON g.genre_id = mg.genre_id""")
    return ratings, movie_genres


def build_features(pairs, history, movie_genres, k=10):
    """(kullanıcı, film) çiftleri için 5 özellik üretir. İstatistikler SADECE `history` puanlarından hesaplanır.

    user_mean      : kullanıcının ortalama puanı (cömert mi, sert mi?)
    user_count     : kullanıcının kaç film puanladığı (log)
    movie_mean     : filmin ortalama puanı (az puanlı filmler genel ortalamaya çekilir)
    movie_count    : filmin kaç puan aldığı = popülerlik (log)
    genre_affinity : kullanıcı bu filmin türlerini kendi ortalamasından ne kadar fazla/az seviyor
    """
    g = history["rating"].mean()
    u = history.groupby("user_id")["rating"].agg(user_mean="mean", user_count="count").reset_index()
    m = history.groupby("movie_id")["rating"].agg(m_sum="sum", movie_count="count").reset_index()
    m["movie_mean"] = (m["m_sum"] + k * g) / (m["movie_count"] + k)

    # kullanıcının her türe ilgisi
    hg = history.merge(movie_genres, on="movie_id").merge(u[["user_id", "user_mean"]], on="user_id")
    hg["diff"] = hg["rating"] - hg["user_mean"]
    ug = hg.groupby(["user_id", "genre"])["diff"].agg(["sum", "count"]).reset_index()
    ug["aff"] = ug["sum"] / (ug["count"] + 5)
    pg = (pairs[["user_id", "movie_id"]].merge(movie_genres, on="movie_id")
          .merge(ug[["user_id", "genre", "aff"]], on=["user_id", "genre"], how="left"))
    pg["aff"] = pg["aff"].fillna(0)
    aff = pg.groupby(["user_id", "movie_id"])["aff"].mean().rename("genre_affinity").reset_index()

    X = (pairs.merge(u, on="user_id", how="left")
              .merge(m[["movie_id", "movie_mean", "movie_count"]], on="movie_id", how="left")
              .merge(aff, on=["user_id", "movie_id"], how="left"))
    X["user_mean"] = X["user_mean"].fillna(g)
    X["movie_mean"] = X["movie_mean"].fillna(g)
    X["genre_affinity"] = X["genre_affinity"].fillna(0)
    X["user_count"] = np.log1p(X["user_count"].fillna(0))
    X["movie_count"] = np.log1p(X["movie_count"].fillna(0))
    return X


def recommend(model, ratings, movie_genres, user_ids, top_n=10, min_ratings=10):
    """Her kullanıcı için izlemediği filmlerden en yüksek 'beğenme olasılığı' olan top_n filmi seçer."""
    counts = ratings.groupby("movie_id").size()
    candidates = counts[counts >= min_ratings].index          # çok az puan almış filmleri önerme
    pairs = pd.MultiIndex.from_product([list(user_ids), candidates],
                                       names=["user_id", "movie_id"]).to_frame(index=False)
    seen = ratings[["user_id", "movie_id"]].assign(seen=1)
    pairs = pairs.merge(seen, on=["user_id", "movie_id"], how="left")
    pairs = pairs[pairs["seen"].isna()].drop(columns="seen")  # izlediklerini çıkar

    X = build_features(pairs, ratings, movie_genres)
    pairs = pairs.assign(score=model.predict_proba(X[FEATURES])[:, 1])
    top = pairs.sort_values(["user_id", "score"], ascending=[True, False]).groupby("user_id").head(top_n)
    return top.assign(rank=top.groupby("user_id").cumcount() + 1)


def save_recommendations(cur, top, model_name):
    """Önerileri veritabanına yazar (bu kullanıcıların eski önerileri silinir)."""
    users = [int(u) for u in top["user_id"].unique()]
    cur.execute("DELETE FROM recommendations WHERE user_id = ANY(%s)", (users,))
    rows = [(int(r.user_id), int(r.movie_id), int(r.rank), round(float(r.score), 4), model_name)
            for r in top.itertuples()]
    execute_values(cur, "INSERT INTO recommendations (user_id, movie_id, rank, score, model_name) VALUES %s",
                   rows, page_size=5000)
