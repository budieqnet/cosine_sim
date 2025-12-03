from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

kalimat = [
    "Saya suka kopi",
    "Aku gemar minum kopi",
    "Hari ini cuacanya cerah"
]

# Ubah kalimat jadi vektor TF-IDF
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(kalimat)

# Hitung cosine similarity antar kalimat
sim_matrix = cosine_similarity(X)

print(sim_matrix)