
import json
import re
import faiss
import numpy as np

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder


index = faiss.read_index("vector_store/index.faiss")

with open("vector_store/chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

model = SentenceTransformer("all-MiniLM-L6-v2")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")



def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


all_text = []

for chunk in chunks:
    all_text.append(chunk["text"])

tokenized_chunks = []

for text in all_text:
    tokenized_chunks.append(tokenize(text))

bm25 = BM25Okapi(tokenized_chunks)



def semantic_search(query, k):
    query_embedding = model.encode([query])
    query_embedding = np.array(query_embedding, dtype="float32")

    faiss.normalize_L2(query_embedding)

    scores, indexes = index.search(query_embedding, k)

    results = []

    for i in range(len(indexes[0])):
        idx = indexes[0][i]

        if idx == -1:
            continue

        results.append({
            "index": int(idx),
            "text": chunks[idx]["text"],
            "metadata": chunks[idx]["metadata"],
            "score": float(scores[0][i])
        })

    return results



def keyword_search(query, k):
    words = tokenize(query)
    scores = bm25.get_scores(words)

    ranked = np.argsort(scores)[::-1]

    results = []

    for idx in ranked[:k]:
        results.append({
            "index": int(idx),
            "text": chunks[idx]["text"],
            "metadata": chunks[idx]["metadata"],
            "score": float(scores[idx])
        })

    return results



def combine_results(semantic_results, keyword_results):
    combined = {}

    for rank, result in enumerate(semantic_results):
        idx = result["index"]

        if idx not in combined:
            combined[idx] = {
                "index": idx,
                "text": result["text"],
                "metadata": result["metadata"],
                "rrf_score": 0
            }

        combined[idx]["rrf_score"] += 1 / (60 + rank + 1)

    for rank, result in enumerate(keyword_results):
        idx = result["index"]

        if idx not in combined:
            combined[idx] = {
                "index": idx,
                "text": result["text"],
                "metadata": result["metadata"],
                "rrf_score": 0
            }

        combined[idx]["rrf_score"] += 1 / (60 + rank + 1)

    results = list(combined.values())
    results.sort(key=lambda x: x["rrf_score"], reverse=True)

    return results



def rerank_results(query, results, top_k):
    if len(results) == 0:
        return []

    pairs = []

    for result in results:
        pairs.append([query, result["text"]])

    scores = reranker.predict(pairs)

    for i in range(len(results)):
        results[i]["rerank_score"] = float(scores[i])

    results.sort(key=lambda x: x["rerank_score"], reverse=True)

    return results[:top_k]



def search(query, queries=None, k=5, strategy="hybrid"):
    if queries is None or len(queries) == 0:
        queries = [query]

    candidates = {}

    search_k = min(len(chunks), max(k * 3, 10))

    for q in queries:

        if strategy == "semantic":
            results = semantic_search(q, search_k)

            for rank, result in enumerate(results):
                idx = result["index"]

                if idx not in candidates:
                    candidates[idx] = {
                        "index": idx,
                        "text": result["text"],
                        "metadata": result["metadata"],
                        "rrf_score": 0
                    }

                candidates[idx]["rrf_score"] += 1 / (60 + rank + 1)

        elif strategy == "keyword":
            results = keyword_search(q, search_k)

            for rank, result in enumerate(results):
                idx = result["index"]

                if idx not in candidates:
                    candidates[idx] = {
                        "index": idx,
                        "text": result["text"],
                        "metadata": result["metadata"],
                        "rrf_score": 0
                    }

                candidates[idx]["rrf_score"] += 1 / (60 + rank + 1)

        else:
            semantic_results = semantic_search(q, search_k)
            keyword_results = keyword_search(q, search_k)

            results = combine_results(semantic_results, keyword_results)

            for result in results:
                idx = result["index"]

                if idx not in candidates:
                    candidates[idx] = {
                        "index": idx,
                        "text": result["text"],
                        "metadata": result["metadata"],
                        "rrf_score": 0
                    }

                candidates[idx]["rrf_score"] += result["rrf_score"]

    results = list(candidates.values())
    results.sort(key=lambda x: x["rrf_score"], reverse=True)

   
    final_results = rerank_results(query, results, k)

    return final_results
