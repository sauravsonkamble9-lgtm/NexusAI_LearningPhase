
import faiss
import json
import numpy as np
from sentence_transformers import SentenceTransformer


index = faiss.read_index("vector_store/index.faiss")

with open("vector_store/chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

model = SentenceTransformer("all-MiniLM-L6-v2")


def search(query, k=5):

    query_embedding = model.encode([query])
    query_embedding = np.array(query_embedding, dtype="float32")

    faiss.normalize_L2(query_embedding)

    scores, indexes = index.search(query_embedding, k)

    results = []

    for i in range(len(indexes[0])):

        idx = indexes[0][i]

        if idx == -1:
            continue

        chunk = chunks[idx]

        results.append({
            "text": chunk["text"],
            "metadata": chunk["metadata"],
            "score": float(scores[0][i])
        })

    return results
