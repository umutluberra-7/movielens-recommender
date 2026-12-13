import joblib
import psycopg2
import streamlit as st

from recsys import load_from_db, query_df, recommend, save_recommendations

DB = dict(host="localhost", port=5432, dbname="mldb", user="postgres", password="SIFREN")


@st.cache_resource
def get_conn():
    conn = psycopg2.connect(**DB)
    conn.autocommit = True   # her komut hemen kaydedilsin; bir hata bağlantıyı kilitlemesin
    return conn


@st.cache_resource
def get_model():
    return joblib.load("model.joblib")


def q(sql, params=None):
    return query_df(get_conn().cursor(), sql, params)


st.set_page_config(page_title="Film Öneri Sistemi", layout="wide")
st.title("Film Öneri Sistemi — PostgreSQL + Makine Öğrenmesi")

# ---------- Kenar çubuğu: kullanıcı seç + yeni puan ver ----------
users = q("SELECT user_id FROM users ORDER BY user_id")["user_id"].tolist()
user_id = st.sidebar.selectbox("Kullanıcı", users)

st.sidebar.subheader("Bir filme puan ver")
popular = q("""SELECT m.movie_id, m.title
               FROM movies m JOIN ratings r ON r.movie_id = m.movie_id
               WHERE m.movie_id NOT IN (SELECT movie_id FROM ratings WHERE user_id = %s)
               GROUP BY m.movie_id, m.title
               ORDER BY COUNT(*) DESC LIMIT 300""", (user_id,))
with st.sidebar.form("puan"):
    movie_title = st.selectbox("Film (izlemediği popüler filmler)", popular["title"].tolist())
    rating = st.slider("Puan", 0.5, 5.0, 4.0, 0.5)
    submitted = st.form_submit_button("Kaydet ve önerileri yenile")

if submitted:
    movie_id = int(popular.loc[popular["title"] == movie_title, "movie_id"].iloc[0])
    cur = get_conn().cursor()
    # a) puanı kaydet (daha önce puanladıysa güncelle)
    cur.execute("""INSERT INTO ratings (user_id, movie_id, rating) VALUES (%s, %s, %s)
                   ON CONFLICT (user_id, movie_id) DO UPDATE SET rating = EXCLUDED.rating, rated_at = now()""",
                (int(user_id), movie_id, float(rating)))
    # b) bu kullanıcının önerilerini veritabanındaki güncel veriyle yeniden hesapla ve kaydet
    ratings, movie_genres = load_from_db(cur)
    model_name = q("SELECT model_name FROM model_metrics WHERE is_best ORDER BY created_at DESC LIMIT 1").iloc[0, 0]
    top = recommend(get_model(), ratings, movie_genres, [int(user_id)])
    save_recommendations(cur, top, model_name)
    st.sidebar.success(f"'{movie_title}' için {rating} puan kaydedildi, öneriler güncellendi.")

# ---------- 1) Model metrikleri ----------
st.subheader("Model metrikleri")
st.dataframe(q("""SELECT model_name, accuracy, precision_like, recall_like, f1_like, precision_at_10,
                         is_best, created_at FROM model_metrics ORDER BY created_at DESC"""))

# ---------- 2) Kullanıcının sevdiği filmler | 3) Öneriler ----------
left, right = st.columns(2)
with left:
    st.subheader(f"Kullanıcı {user_id}: en yüksek puan verdiği filmler")
    st.dataframe(q("""
        SELECT m.title, r.rating, string_agg(g.name, ', ' ORDER BY g.name) AS genres
        FROM ratings r
        JOIN movies m ON m.movie_id = r.movie_id
        LEFT JOIN movie_genres mg ON mg.movie_id = m.movie_id
        LEFT JOIN genres g ON g.genre_id = mg.genre_id
        WHERE r.user_id = %s
        GROUP BY m.title, r.rating, r.rated_at
        ORDER BY r.rating DESC, r.rated_at DESC LIMIT 10""", (user_id,)))
with right:
    st.subheader(f"Kullanıcı {user_id} için öneriler (veritabanından)")
    st.dataframe(q("""
        SELECT rc.rank, m.title, rc.score AS begenme_olasiligi,
               string_agg(g.name, ', ' ORDER BY g.name) AS genres, rc.created_at
        FROM recommendations rc
        JOIN movies m ON m.movie_id = rc.movie_id
        LEFT JOIN movie_genres mg ON mg.movie_id = m.movie_id
        LEFT JOIN genres g ON g.genre_id = mg.genre_id
        WHERE rc.user_id = %s
        GROUP BY rc.rank, m.title, rc.score, rc.created_at
        ORDER BY rc.rank""", (user_id,)))
