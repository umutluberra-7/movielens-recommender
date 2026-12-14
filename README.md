# MovieLens Recommender — PostgreSQL + Machine Learning Integration

A movie recommendation system in which a PostgreSQL database and a machine-learning model work in both directions:

- the model **reads its training data from PostgreSQL with SQL** (no CSV at training time);
- the model **writes its results back to PostgreSQL** (metrics in `model_metrics`, top-10 recommendations per user in `recommendations`);
- a Streamlit web app shows everything **from the database**, and when a user rates a new movie the rating is inserted, the user's recommendations are recomputed and written back.

Data: MovieLens *ml-latest-small* — 100,836 ratings by 610 users on 9,742 movies [1].

## Architecture

![System architecture](architecture.png)

Single machine (localhost, macOS). Python talks to PostgreSQL through psycopg2 over TCP 5432; the browser reaches Streamlit over HTTP 8501. Blue arrows = reads (SELECT), red arrows = writes (INSERT).

## Database design

![ER diagram](er_diagram.png)

| Table | Purpose | Keys / constraints |
| --- | --- | --- |
| `users` | users | PK `user_id` |
| `movies` | title, release year (parsed from the title) | PK `movie_id` |
| `genres` | 19 genre names, stored once | PK `genre_id`, UNIQUE `name` |
| `movie_genres` | many-to-many link between movies and genres | PK (`movie_id`, `genre_id`), 2 FKs |
| `ratings` | who rated which movie, 0.5–5 | PK (`user_id`, `movie_id`), 2 FKs, CHECK |
| `model_metrics` | scores of every training run | PK `metric_id`, `is_best` flag |
| `recommendations` | model output: top-10 movies per user | PK (`user_id`, `movie_id`), UNIQUE (`user_id`, `rank`), CHECK |
| `movies_doc` | JSONB copy of each movie (genres + all ratings embedded), used only for the comparison below | PK `movie_id`, GIN index |

The genre string in the CSV (`"Adventure|Comedy"`) violates 1NF, so genres are normalised into `genres` + `movie_genres` (3NF).

## Machine-learning pipeline

1. **SQL retrieval** — `recsys.load_from_db()` runs `SELECT user_id, movie_id, rating FROM ratings` and a `movie_genres ⋈ genres` join.
2. **Pre-processing** — missing/duplicate checks; target `liked = rating ≥ 4` (48.2 % positive); ratings split 60 % *history* / 20 % *train* / 20 % *test*. Features are computed **only from history**, so the label being predicted never leaks into its own features.
3. **Features** (per user–movie pair) — user mean rating, user activity, shrunk movie mean, movie popularity, user–genre affinity.
4. **Models** — Logistic Regression (with `StandardScaler`) and Random Forest (100 trees, depth 10).
5. **Evaluation** — accuracy, precision, recall, F1 for the "liked" class, and precision@10.
6. **Write-back** — metrics → `model_metrics`; 610 × 10 recommendations → `recommendations`; model → `model.joblib`.

### Results (test set: 20,168 ratings)

| Model | Accuracy | Precision | Recall | F1 | Precision@10 |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.7135 | 0.7140 | 0.6852 | 0.6993 | **0.7013** |
| **Random Forest (selected, highest F1)** | **0.7199** | **0.7145** | **0.7060** | **0.7102** | 0.6964 |
| Random recommendation (baseline) | | | | | 0.4796 |

About 70 % of the top-10 recommended movies were actually liked, versus 48 % for random recommendations.

## Relational vs. JSONB (effect of data structure)

`benchmark.sql` stores every movie as one JSON document (title, genres and all ratings embedded, MongoDB-style) and compares it with the relational tables. Server-side `EXPLAIN ANALYZE` execution time, median of 3 runs, PostgreSQL 19, ~100k ratings:

| Query | Relational | JSONB | Result |
| --- | --- | --- | --- |
| Q1 training data (all ratings) | 10.23 ms | 54.54 ms | relational 5.3× faster |
| Q2 one user's ratings | 0.045 ms | 27.93 ms | relational ~620× faster |
| Q3 average rating of Comedy movies | 17.19 ms | 19.18 ms | relational 1.1× faster |
| Q4 one movie page (title + genres + average) | 0.176 ms | 0.110 ms | JSONB 1.6× faster |
| Q5 insert one rating | 0.130 ms | 0.606 ms | relational 4.7× faster |
| Size (tables + indexes) | 11 MB | 6.9 MB | JSONB 37 % smaller |

The document layout wins only when one whole movie is read; user-centred queries, writes and training reads are much faster on the relational tables (Q2 uses the primary-key index, while JSONB must open every document). Model accuracy is identical for both layouts because the same values are read — the structure affects speed and cost, not accuracy.

## Run it

### Option A — Docker (recommended)

Needs only Docker Desktop. The database and the web app run in two containers.

```bash
# Data: download ml-latest-small.zip from https://grouplens.org/datasets/movielens/
# and copy movies.csv and ratings.csv into this folder

docker compose up -d --build                  # start PostgreSQL 19 + the app (first run builds the image)
docker compose ps                             # both containers should be "running" / "healthy"
docker compose exec app python load_data.py   # create the 7 tables and import the data
docker compose exec app python train.py       # train, evaluate, write metrics + recommendations
# open http://localhost:8501

docker compose exec -T db psql -U postgres -d mldb < benchmark.sql  # relational vs JSONB
docker compose logs -f app                    # follow the app logs
docker compose down                           # stop (data is kept in the pgdata volume)
docker compose down -v                        # stop and delete the data
```

| Service | Image | Port on the Mac | Role |
| --- | --- | --- | --- |
| `db` | `postgres:19` | 5433 → 5432 | database `mldb` (user `postgres`, password `postgres`) |
| `app` | built from `Dockerfile` (Python 3.13) | 8501 | data import, training, Streamlit interface |

Inside the Docker network the app reaches the database by its service name (`DB_HOST=db`). The connection settings are read from environment variables, so the same code runs in Docker and directly on the Mac.

### Option B — local install

Tested with PostgreSQL 19.0 (Homebrew, macOS), Python 3.14 (Anaconda), psycopg2-binary 2.9.13, pandas 3.0.3, scikit-learn 1.9.0, streamlit 1.58.0.

```bash
brew install postgresql@19 && brew services start postgresql@19
psql postgres -c "CREATE ROLE postgres WITH LOGIN SUPERUSER PASSWORD 'your_password';"
psql postgres -c "CREATE DATABASE mldb OWNER postgres;"
pip install -r requirements.txt
export DB_PASSWORD=your_password     # or edit the default in load_data.py, train.py, app.py

python load_data.py        # creates the 7 tables and imports the data
python train.py            # trains, evaluates, writes metrics + recommendations to PostgreSQL
streamlit run app.py       # web app at http://localhost:8501
psql -h localhost -U postgres -d mldb -f benchmark.sql   # relational vs JSONB
```

## Files

| File | Role |
| --- | --- |
| `schema.sql` | table definitions, keys, constraints, indexes |
| `load_data.py` | one-time CSV → PostgreSQL import |
| `recsys.py` | shared code: SQL reads, features, recommendation, write-back |
| `train.py` | training, evaluation, write-back of metrics and recommendations |
| `app.py` | Streamlit interface |
| `benchmark.sql` | relational vs JSONB measurements |
| `Dockerfile` | image for the Python part (import, training, app) |
| `docker-compose.yml` | runs the `db` and `app` containers together |
| `architecture.png` / `.drawio` | system architecture diagram |
| `er_diagram.png` / `.pgerd` | ER diagram (pgAdmin ERD) |

## Links

- Demo video: *(add link)*
- Medium article: *(add link)*

## References

[1] F. M. Harper and J. A. Konstan, "The MovieLens datasets: History and context," *ACM Trans. Interact. Intell. Syst.*, vol. 5, no. 4, Art. 19, 2015.
