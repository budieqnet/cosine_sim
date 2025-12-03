from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Dataset kalimat
kalimat = [
    "Saya suka kopi",
    "Aku gemar minum kopi",
    "Hari ini cuacanya cerah",
    "Saya minum teh setiap pagi",
    "Kopi membuatku semangat bekerja"
]

# Buat pipeline TF-IDF
text_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        stop_words=None,
        ngram_range=(1, 2)  # gunakan unigram dan bigram
    ))
])

# Fit pipeline ke semua kalimat database
X = text_pipeline.fit_transform(kalimat)

# Fungsi untuk mencari kemiripan kalimat baru
def cari_kemiripan(query):
    query_vec = text_pipeline.transform([query])
    sim_scores = cosine_similarity(query_vec, X).flatten()

    # urutkan dari yang paling mirip
    urutan = np.argsort(sim_scores)[::-1]

    print(f"\nQuery: {query}\n")
    print("Hasil kemiripan:")
    for i in urutan:
        print(f"- {kalimat[i]} (similarity: {sim_scores[i]:.3f})")

# Contoh query baru
cari_kemiripan("Aku sangat suka minum kopi")
