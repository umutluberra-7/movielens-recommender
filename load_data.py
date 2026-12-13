import pandas as pd
import psycopg2
from psycopg2.extras import execute_values

DB = dict(host="localhost", port=5432, dbname="mldb", user="postgres", password="SIFREN")

# 1) CSV'leri oku (sadece bu betikte; sonra her şey veritabanından okunacak)
movies = pd.read_csv("movies.csv")
ratings = pd.read_csv("ratings.csv")
print("Film:", len(movies), "| Puan:", len(ratings), "| Kullanıcı:", ratings["userId"].nunique())

# 2) Başlıktaki yılı ayır: "Toy Story (1995)" -> 1995
movies["release_year"] = movies["title"].str.extract(r"\((\d{4})\)\s*$")[0].astype("Int64")

# 3) Tür listesi: "Adventure|Animation|Comedy" -> 3 ayrı satır
movie_genre = movies[["movieId", "genres"]].copy()
movie_genre["genre"] = movie_genre["genres"].str.split("|")
movie_genre = movie_genre.explode("genre")
movie_genre = movie_genre[movie_genre["genre"] != "(no genres listed)"]
genre_names = sorted(movie_genre["genre"].unique())

# 4) Veritabanına bağlan ve tabloları oluştur
conn = psycopg2.connect(**DB)
cur = conn.cursor()
with open("schema.sql", encoding="utf-8") as f:
    cur.execute(f.read())

# 5) Tabloları doldur (sıra önemli: önce ana tablolar, sonra onlara bağlı olanlar)
execute_values(cur, "INSERT INTO users (user_id) VALUES %s",
               [(int(u),) for u in sorted(ratings["userId"].unique())])

movie_rows = [(int(r.movieId), r.title, None if pd.isna(r.release_year) else int(r.release_year))
              for r in movies.itertuples()]
execute_values(cur, "INSERT INTO movies (movie_id, title, release_year) VALUES %s", movie_rows)

execute_values(cur, "INSERT INTO genres (name) VALUES %s", [(g,) for g in genre_names])
cur.execute("SELECT name, genre_id FROM genres")
genre_id = dict(cur.fetchall())
execute_values(cur, "INSERT INTO movie_genres (movie_id, genre_id) VALUES %s",
               [(int(m), genre_id[g]) for m, g in zip(movie_genre["movieId"], movie_genre["genre"])])

rating_rows = [(int(r.userId), int(r.movieId), float(r.rating), int(r.timestamp))
               for r in ratings.itertuples()]
execute_values(cur, "INSERT INTO ratings (user_id, movie_id, rating, rated_at) VALUES %s",
               rating_rows, template="(%s, %s, %s, to_timestamp(%s))", page_size=5000)
conn.commit()

# 6) Kontrol
for table in ["users", "movies", "genres", "movie_genres", "ratings"]:
    cur.execute(f"SELECT COUNT(*) FROM {table}")
    print(f"{table:<13}", cur.fetchone()[0])
conn.close()
