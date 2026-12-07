
import os
from dotenv import load_dotenv

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from google import genai

from retriever import search


load_dotenv()

api_key = os.getenv("gemini_key")

if not api_key:
    raise ValueError("GEMINI_API_KEY is not set in .env")

client = genai.Client(api_key=api_key)

app = FastAPI()


class Question(BaseModel):
    question: str
    top_k: int = 5
    strategy: str = "hybrid"



def expand_query(question):
    prompt = f"""
    Generate 3 alternate search queries for the question below.
    They should help find relevant information in a document collection.
    Keep the original meaning.
    Do not answer the question.

    Question: {question}

    Give only the queries, one per line.
    """

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )

        queries = []

        for line in response.text.strip().split("\n"):
            line = line.strip()
            line = line.lstrip("0123456789.-) ").strip()

            if line:
                queries.append(line)

        return [question] + queries[:3]

    except Exception:
        return [question]


@app.get("/")
def home():
    return {"message": "Research Assistant API is running"}


@app.post("/ask")
def ask(data: Question):
    question = data.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )

    if data.top_k < 1 or data.top_k > 15:
        raise HTTPException(
            status_code=400,
            detail="top_k must be between 1 and 15"
        )

    if data.strategy not in ["hybrid", "semantic", "keyword"]:
        raise HTTPException(
            status_code=400,
            detail="Invalid retrieval strategy"
        )

    queries = expand_query(question)


    try:
        results = search(
            question,
            queries=queries,
            k=data.top_k,
            strategy=data.strategy
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

    if not results:
        return {
            "answer": "I could not find relevant information in the documents.",
            "evidence": [],
            "queries": queries
        }

    context = ""

    for i, result in enumerate(results):
        metadata = result["metadata"]

        context += f"""
Chunk {i + 1}
Document ID: {metadata.get('document_id', 'Unknown')}
Chunk ID: {metadata.get('chunk_id', 'Unknown')}
Document name: {metadata.get('document_name', 'Unknown')}
Text: {result['text']}

"""

    prompt = f"""
    You are a research assistant answering questions using the provided documents.

    Answer the question using only the context below.

    Rules:
    1. Do not use outside knowledge.
    2. If the context does not contain enough information, clearly say so.
    3. If the question is ambiguous, mention what is unclear.
    4. Mention the document ID and chunk ID when using information from a source.
    5. Do not present allegations as proven facts.
    6. Do not make up facts or sources.
    7. Give a clear answer.

    Context:
    {context}

    Question:
    {question}
    """

    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt
        )

        answer = response.text

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Gemini error: {str(e)}"
        )

    
    evidence = []

    for result in results:
        metadata = result["metadata"]

        evidence.append({
            "text": result["text"],
            "document_id": metadata.get("document_id"),
            "chunk_id": metadata.get("chunk_id"),
            "title": metadata.get("document_name"),
            "document_type": metadata.get("document_type"),
            "reference_date": metadata.get("reference_date"),
            "source_urls": metadata.get("source_urls"),
            "rerank_score": result.get("rerank_score")
        })

    return {
        "answer": answer,
        "evidence": evidence,
        "queries": queries,
        "strategy": data.strategy,
        "top_k": data.top_k
    }
