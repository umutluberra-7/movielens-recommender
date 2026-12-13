-- =====================================================================
-- Relational tables vs JSONB documents (MongoDB style)
-- In pgAdmin Query Tool, select and run the queries ONE AT A TIME (F5),
-- or run the whole file:  psql -h localhost -U postgres -d mldb -f benchmark.sql
-- =====================================================================

-- 1) One document per movie: genres and ALL of its ratings embedded in the document
DROP TABLE IF EXISTS movies_doc;
CREATE TABLE movies_doc AS
SELECT m.movie_id,
       jsonb_build_object(
           'title',   m.title,
           'year',    m.release_year,
           'genres',  COALESCE((SELECT jsonb_agg(g.name ORDER BY g.name)
                                FROM movie_genres mg JOIN genres g ON g.genre_id = mg.genre_id
                                WHERE mg.movie_id = m.movie_id), '[]'::jsonb),
           'ratings', COALESCE((SELECT jsonb_agg(jsonb_build_object('user', r.user_id, 'rating', r.rating))
                                FROM ratings r WHERE r.movie_id = m.movie_id), '[]'::jsonb)
       ) AS doc
FROM movies m;
ALTER TABLE movies_doc ADD PRIMARY KEY (movie_id);
CREATE INDEX idx_movies_doc_gin ON movies_doc USING GIN (doc);
ANALYZE movies_doc;

-- Look at one document
SELECT jsonb_pretty(doc) FROM movies_doc WHERE movie_id = 1;

-- 2) Size comparison (tables + indexes)
SELECT pg_size_pretty(pg_total_relation_size('movies') + pg_total_relation_size('genres')
                    + pg_total_relation_size('movie_genres') + pg_total_relation_size('ratings')) AS relational,
       pg_size_pretty(pg_total_relation_size('movies_doc')) AS jsonb;

-- 3) Speed comparison: run each query 3 times and note the "Execution Time"

-- Q1: The model's training data (all ratings)
EXPLAIN ANALYZE SELECT user_id, movie_id, rating FROM ratings;
EXPLAIN ANALYZE SELECT d.movie_id, (e->>'user')::int AS user_id, (e->>'rating')::numeric AS rating
                FROM movies_doc d, jsonb_array_elements(d.doc->'ratings') AS e;

-- Q2: All ratings of one user (the most frequent query in the app)
EXPLAIN ANALYZE SELECT movie_id, rating FROM ratings WHERE user_id = 1;
EXPLAIN ANALYZE SELECT d.movie_id, (e->>'rating')::numeric
                FROM movies_doc d, jsonb_array_elements(d.doc->'ratings') AS e
                WHERE (e->>'user')::int = 1;

-- Q3: Average rating of Comedy movies
EXPLAIN ANALYZE SELECT AVG(r.rating)
                FROM ratings r
                JOIN movie_genres mg ON mg.movie_id = r.movie_id
                JOIN genres g ON g.genre_id = mg.genre_id
                WHERE g.name = 'Comedy';
EXPLAIN ANALYZE SELECT AVG((e->>'rating')::numeric)
                FROM movies_doc d, jsonb_array_elements(d.doc->'ratings') AS e
                WHERE d.doc @> '{"genres": ["Comedy"]}';

-- Q4: One movie page: title, genres, number of ratings and average (where the document layout is strong)
EXPLAIN ANALYZE SELECT m.title,
       (SELECT string_agg(g.name, ', ') FROM movie_genres mg JOIN genres g ON g.genre_id = mg.genre_id
        WHERE mg.movie_id = m.movie_id) AS genres,
       (SELECT COUNT(*) FROM ratings r WHERE r.movie_id = m.movie_id) AS n_ratings,
       (SELECT AVG(rating) FROM ratings r WHERE r.movie_id = m.movie_id) AS avg_rating
FROM movies m WHERE m.movie_id = 1;
EXPLAIN ANALYZE SELECT doc->>'title', doc->'genres', jsonb_array_length(doc->'ratings'),
       (SELECT AVG((e->>'rating')::numeric) FROM jsonb_array_elements(doc->'ratings') AS e)
FROM movies_doc WHERE movie_id = 1;

-- Q5: Adding one new rating (write cost). BEGIN/ROLLBACK undoes the test, so the data is not changed.
-- 356 = Forrest Gump, the most-rated movie in MovieLens (the largest document)
BEGIN;
EXPLAIN ANALYZE INSERT INTO ratings (user_id, movie_id, rating)
SELECT u.user_id, 356, 4.0 FROM users u
WHERE NOT EXISTS (SELECT 1 FROM ratings r WHERE r.user_id = u.user_id AND r.movie_id = 356)
LIMIT 1;
EXPLAIN ANALYZE UPDATE movies_doc
SET doc = jsonb_set(doc, '{ratings}', (doc->'ratings') || '[{"user": 999, "rating": 4.0}]'::jsonb)
WHERE movie_id = 356;
ROLLBACK;

-- Readable view of one document for screenshots
SELECT doc->>'title'                      AS title,
       doc->'genres'                      AS genres,
       jsonb_array_length(doc->'ratings') AS n_ratings,
       doc->'ratings'->0                  AS first_rating
FROM movies_doc WHERE movie_id = 1;
