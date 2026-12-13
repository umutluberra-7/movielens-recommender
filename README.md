# Film Öneri Sistemi — PostgreSQL + Makine Öğrenmesi

MovieLens (ml-latest-small) verisi PostgreSQL'e aktarılır; model veriyi SQL ile çeker,
"kullanıcı bu filmi beğenir mi?" tahmini yapar ve her kullanıcıya 10 film önerisini
`recommendations` tablosuna geri yazar. Streamlit arayüzü her şeyi veritabanından gösterir.

## Çalıştırma
1. PostgreSQL 16 kur, `mldb` veritabanını oluştur (veya `docker compose up -d`).
2. `pip install -r requirements.txt`
3. https://grouplens.org/datasets/movielens/ → ml-latest-small.zip → `movies.csv`, `ratings.csv` dosyalarını bu klasöre koy.
4. Dosyalardaki `SIFREN` yerine PostgreSQL şifreni yaz.
5. `python load_data.py` → `python train.py` → `streamlit run app.py`
6. İlişkisel vs JSONB karşılaştırması: `benchmark.sql` (pgAdmin Query Tool)

Veri: F. M. Harper and J. A. Konstan, "The MovieLens Datasets: History and Context," ACM TiiS, 2015.
