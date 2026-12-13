-- Drop old tables if they exist (so the script can be re-run)
DROP TABLE IF EXISTS recommendations, model_metrics, ratings, movie_genres, genres, movies, users CASCADE;

-- 1) Users
CREATE TABLE users (
    user_id    INT PRIMARY KEY,                      -- MovieLens userId
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- 2) Movies
CREATE TABLE movies (
    movie_id     INT PRIMARY KEY,                    -- MovieLens movieId
    title        TEXT NOT NULL,
    release_year SMALLINT                            -- parsed from the title, NULL if missing
);

-- 3) Genres (each genre name is stored once)
CREATE TABLE genres (
    genre_id SERIAL PRIMARY KEY,
    name     TEXT NOT NULL UNIQUE
);

-- 4) Movie-genre link (many-to-many)
CREATE TABLE movie_genres (
    movie_id INT NOT NULL REFERENCES movies(movie_id) ON DELETE CASCADE,
    genre_id INT NOT NULL REFERENCES genres(genre_id) ON DELETE CASCADE,
    PRIMARY KEY (movie_id, genre_id)
);
CREATE INDEX idx_movie_genres_genre ON movie_genres (genre_id);

-- 5) Ratings: a user can rate a movie at most once
CREATE TABLE ratings (
    user_id  INT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    movie_id INT NOT NULL REFERENCES movies(movie_id) ON DELETE CASCADE,
    rating   NUMERIC(2,1) NOT NULL CHECK (rating BETWEEN 0.5 AND 5.0),
    rated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (user_id, movie_id)
);
CREATE INDEX idx_ratings_movie ON ratings (movie_id);

-- 6) Metrics of the models in every training run
CREATE TABLE model_metrics (
    metric_id       SERIAL PRIMARY KEY,
    model_name      TEXT NOT NULL,
    accuracy        NUMERIC(6,4),
    precision_like  NUMERIC(6,4),
    recall_like     NUMERIC(6,4),
    f1_like         NUMERIC(6,4),
    precision_at_10 NUMERIC(6,4),
    is_best         BOOLEAN NOT NULL DEFAULT FALSE,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- 7) Model output: movies recommended to each user (the written-back result)
CREATE TABLE recommendations (
    user_id    INT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    movie_id   INT NOT NULL REFERENCES movies(movie_id) ON DELETE CASCADE,
    rank       SMALLINT NOT NULL CHECK (rank BETWEEN 1 AND 10),
    score      NUMERIC(5,4) NOT NULL CHECK (score BETWEEN 0 AND 1),
    model_name TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (user_id, movie_id),
    UNIQUE (user_id, rank)
);
