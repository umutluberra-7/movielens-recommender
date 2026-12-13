-- =====================================================================
-- İlişkisel tablolar vs JSONB belgeler (MongoDB tarzı)
-- pgAdmin Query Tool'da sorguları TEK TEK seçip çalıştır (F5).
-- =====================================================================

-- 1) Her film tek bir belge: türler ve TÜM puanları belgenin içine gömülü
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

-- Bir belgeye bak
SELECT jsonb_pretty(doc) FROM movies_doc WHERE movie_id = 1;

-- 2) Boyut karşılaştırması (tablo + index)
SELECT pg_size_pretty(pg_total_relation_size('movies') + pg_total_relation_size('genres')
                    + pg_total_relation_size('movie_genres') + pg_total_relation_size('ratings')) AS iliskisel,
       pg_size_pretty(pg_total_relation_size('movies_doc')) AS jsonb;

-- 3) Hız karşılaştırması: her sorguyu 3 kez çalıştır, "Execution Time" değerini not et

-- Q1: Modelin eğitim verisi (tüm puanlar)
EXPLAIN ANALYZE SELECT user_id, movie_id, rating FROM ratings;
EXPLAIN ANALYZE SELECT d.movie_id, (e->>'user')::int AS user_id, (e->>'rating')::numeric AS rating
                FROM movies_doc d, jsonb_array_elements(d.doc->'ratings') AS e;

-- Q2: Bir kullanıcının puanları (uygulamada en sık yapılan sorgu)
EXPLAIN ANALYZE SELECT movie_id, rating FROM ratings WHERE user_id = 1;
EXPLAIN ANALYZE SELECT d.movie_id, (e->>'rating')::numeric
                FROM movies_doc d, jsonb_array_elements(d.doc->'ratings') AS e
                WHERE (e->>'user')::int = 1;

-- Q3: Komedi filmlerinin ortalama puanı
EXPLAIN ANALYZE SELECT AVG(r.rating)
                FROM ratings r
                JOIN movie_genres mg ON mg.movie_id = r.movie_id
                JOIN genres g ON g.genre_id = mg.genre_id
                WHERE g.name = 'Comedy';
EXPLAIN ANALYZE SELECT AVG((e->>'rating')::numeric)
                FROM movies_doc d, jsonb_array_elements(d.doc->'ratings') AS e
                WHERE d.doc @> '{"genres": ["Comedy"]}';

-- Q4: Bir filmin sayfası: başlık, türler, puan sayısı ve ortalaması (belgenin güçlü olduğu yer)
EXPLAIN ANALYZE SELECT m.title,
       (SELECT string_agg(g.name, ', ') FROM movie_genres mg JOIN genres g ON g.genre_id = mg.genre_id
        WHERE mg.movie_id = m.movie_id) AS genres,
       (SELECT COUNT(*) FROM ratings r WHERE r.movie_id = m.movie_id) AS n_ratings,
       (SELECT AVG(rating) FROM ratings r WHERE r.movie_id = m.movie_id) AS avg_rating
FROM movies m WHERE m.movie_id = 1;
EXPLAIN ANALYZE SELECT doc->>'title', doc->'genres', jsonb_array_length(doc->'ratings'),
       (SELECT AVG((e->>'rating')::numeric) FROM jsonb_array_elements(doc->'ratings') AS e)
FROM movies_doc WHERE movie_id = 1;

-- Q5: Yeni bir puan eklemek (yazma maliyeti). BEGIN/ROLLBACK: deneme sonunda geri alınır, veri bozulmaz.
-- 356 = Forrest Gump, MovieLens'te en çok puanlanan film (en büyük belge)
BEGIN;
EXPLAIN ANALYZE INSERT INTO ratings (user_id, movie_id, rating)
SELECT u.user_id, 356, 4.0 FROM users u
WHERE NOT EXISTS (SELECT 1 FROM ratings r WHERE r.user_id = u.user_id AND r.movie_id = 356)
LIMIT 1;
EXPLAIN ANALYZE UPDATE movies_doc
SET doc = jsonb_set(doc, '{ratings}', (doc->'ratings') || '[{"user": 999, "rating": 4.0}]'::jsonb)
WHERE movie_id = 356;
ROLLBACK;
