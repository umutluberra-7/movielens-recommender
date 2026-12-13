import joblib
import psycopg2
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from recsys import FEATURES, build_features, load_from_db, recommend, save_recommendations

DB = dict(host="localhost", port=5432, dbname="mldb", user="postgres", password="SIFREN")
conn = psycopg2.connect(**DB)
cur = conn.cursor()

# ---------- 1) VERİYİ SQL İLE ÇEK ----------
ratings, movie_genres = load_from_db(cur)
print("Veritabanından gelen puan:", len(ratings), "| film-tür satırı:", len(movie_genres))

# ---------- 2) ÖN İŞLEME ----------
print("Eksik değer:", ratings.isna().sum().sum())
ratings = ratings.dropna().drop_duplicates(subset=["user_id", "movie_id"])
ratings["liked"] = (ratings["rating"] >= 4.0).astype(int)        # hedef: beğendi mi? (4 ve üstü)
print(f"Beğenilen oranı: {ratings['liked'].mean():.3f}")

# Puanları üçe böl: geçmiş %60 (özellikler buradan), eğitim %20, test %20.
# Böylece model bir puanı tahmin ederken o puanı "görmemiş" olur (veri sızıntısı yok).
history, rest = train_test_split(ratings, test_size=0.4, random_state=42, stratify=ratings["user_id"])
train, test = train_test_split(rest, test_size=0.5, random_state=42)
X_train = build_features(train, history, movie_genres)
X_test = build_features(test, history, movie_genres)
y_train, y_test = train["liked"].to_numpy(), test["liked"].to_numpy()
print("Geçmiş:", len(history), "| Eğitim:", len(train), "| Test:", len(test))

# ---------- 3) MODELLERİ EĞİT VE TEST ET ----------
models = {
    "LogisticRegression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "RandomForest": RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_leaf=20,
                                           random_state=42, n_jobs=-1),
}


def precision_at_10(test_df, proba):
    """Her kullanıcının test filmlerini olasılığa göre sırala; ilk 10'un kaçı gerçekten beğenilmiş?"""
    d = test_df[["user_id", "liked"]].assign(p=proba)
    d = d[d.groupby("user_id")["user_id"].transform("size") >= 10]
    top = d.sort_values(["user_id", "p"], ascending=[True, False]).groupby("user_id").head(10)
    return top["liked"].mean()


results = {}
for name, model in models.items():
    model.fit(X_train[FEATURES], y_train)
    proba = model.predict_proba(X_test[FEATURES])[:, 1]
    pred = (proba >= 0.5).astype(int)
    results[name] = dict(model=model, accuracy=accuracy_score(y_test, pred),
                         precision=precision_score(y_test, pred), recall=recall_score(y_test, pred),
                         f1=f1_score(y_test, pred), p_at_10=precision_at_10(test, proba))
    r = results[name]
    print(f"\n{name}\n  accuracy={r['accuracy']:.4f} precision={r['precision']:.4f} "
          f"recall={r['recall']:.4f} f1={r['f1']:.4f} precision@10={r['p_at_10']:.4f}")
    print("  confusion matrix [[TN FP] [FN TP]]:", confusion_matrix(y_test, pred).tolist())

baseline = test[test.groupby("user_id")["user_id"].transform("size") >= 10]["liked"].mean()
print(f"\nRastgele öneri yapılsaydı precision@10 ≈ {baseline:.4f}")

best_name = max(results, key=lambda n: results[n]["f1"])
best = results[best_name]["model"]
print("En iyi model:", best_name)

# ---------- 4) METRİKLERİ VERİTABANINA YAZ ----------
for name, r in results.items():
    cur.execute("""INSERT INTO model_metrics (model_name, accuracy, precision_like, recall_like, f1_like,
                                              precision_at_10, is_best)
                   VALUES (%s, %s, %s, %s, %s, %s, %s)""",
                (name, round(r["accuracy"], 4), round(r["precision"], 4), round(r["recall"], 4),
                 round(r["f1"], 4), round(float(r["p_at_10"]), 4), name == best_name))

# ---------- 5) ÖNERİLERİ HESAPLA VE VERİTABANINA YAZ ----------
# Öneri yaparken artık bütün puanlar "geçmiş" olarak kullanılır.
top = recommend(best, ratings, movie_genres, ratings["user_id"].unique())
save_recommendations(cur, top, best_name)
conn.commit()
joblib.dump(best, "model.joblib")
print("Veritabanına yazılan öneri:", len(top), f"({top['user_id'].nunique()} kullanıcı x 10)")
conn.close()
