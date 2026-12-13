"""Shared functions: reading data from the database, building features, computing and saving
recommendations. Used by train.py and app.py."""
import numpy as np
import pandas as pd
from psycopg2.extras import execute_values

FEATURES = ["user_mean", "user_count", "movie_mean", "movie_count", "genre_affinity"]


def query_df(cur, sql, params=None):
    """Run a SQL query and return the result as a DataFrame."""
    cur.execute(sql, params)
    return pd.DataFrame(cur.fetchall(), columns=[d[0] for d in cur.description])


def load_from_db(cur):
    """Read the data the model needs with SQL (no CSV files)."""
    ratings = query_df(cur, "SELECT user_id, movie_id, rating FROM ratings")
    ratings["rating"] = ratings["rating"].astype(float)          # NUMERIC -> float
    movie_genres = query_df(cur, """
        SELECT mg.movie_id, g.name AS genre
        FROM movie_genres mg
        JOIN genres g ON g.genre_id = mg.genre_id""")
    return ratings, movie_genres


def build_features(pairs, history, movie_genres, k=10):
    """Build 5 features for (user, movie) pairs. Statistics are computed ONLY from the `history` ratings.

    user_mean      : the user's average rating (generous or strict rater?)
    user_count     : how many movies the user rated (log)
    movie_mean     : the movie's average rating (movies with few ratings are pulled towards the global mean)
    movie_count    : how many ratings the movie received = popularity (log)
    genre_affinity : how much more/less the user likes this movie's genres than their own average
    """
    g = history["rating"].mean()
    u = history.groupby("user_id")["rating"].agg(user_mean="mean", user_count="count").reset_index()
    m = history.groupby("movie_id")["rating"].agg(m_sum="sum", movie_count="count").reset_index()
    m["movie_mean"] = (m["m_sum"] + k * g) / (m["movie_count"] + k)

    # the user's affinity for each genre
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
    """For each user, pick the top_n unseen movies with the highest predicted 'like' probability."""
    counts = ratings.groupby("movie_id").size()
    candidates = counts[counts >= min_ratings].index          # do not recommend movies with very few ratings
    pairs = pd.MultiIndex.from_product([list(user_ids), candidates],
                                       names=["user_id", "movie_id"]).to_frame(index=False)
    seen = ratings[["user_id", "movie_id"]].assign(seen=1)
    pairs = pairs.merge(seen, on=["user_id", "movie_id"], how="left")
    pairs = pairs[pairs["seen"].isna()].drop(columns="seen")  # remove movies the user already rated

    X = build_features(pairs, ratings, movie_genres)
    pairs = pairs.assign(score=model.predict_proba(X[FEATURES])[:, 1])
    top = pairs.sort_values(["user_id", "score"], ascending=[True, False]).groupby("user_id").head(top_n)
    return top.assign(rank=top.groupby("user_id").cumcount() + 1)


def save_recommendations(cur, top, model_name):
    """Write recommendations to the database (old recommendations of these users are deleted first)."""
    users = [int(u) for u in top["user_id"].unique()]
    cur.execute("DELETE FROM recommendations WHERE user_id = ANY(%s)", (users,))
    rows = [(int(r.user_id), int(r.movie_id), int(r.rank), round(float(r.score), 4), model_name)
            for r in top.itertuples()]
    execute_values(cur, "INSERT INTO recommendations (user_id, movie_id, rank, score, model_name) VALUES %s",
                   rows, page_size=5000)
