
import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from google import genai

from retriever import search


app = FastAPI()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY is not set")

client = genai.Client(api_key=api_key)


class Question(BaseModel):
    question: str
    top_k: int = 5
    strategy: str = "hybrid"


def expand_query(question):
    prompt = f"""
    Give 3 different search queries for the following question.
    They should help retrieve relevant information from documents.
    Keep the meaning the same.
    Do not answer the question.

    Question: {question}

    Give only the queries, one per line.
    """

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )

        text = response.text.strip()
        queries = []

        for line in text.split("\n"):
            line = line.strip()

            if line:
                line = line.lstrip("0123456789.-) ")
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
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    if data.top_k < 1 or data.top_k > 15:
        raise HTTPException(
            status_code=400,
            detail="top_k must be between 1 and 15"
        )

    if data.strategy not in ["hybrid", "semantic", "keyword"]:
        raise HTTPException(
            status_code=400,
            detail="Strategy must be hybrid, semantic or keyword"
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
        raise HTTPException(status_code=500, detail=str(e))

    if len(results) == 0:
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
        Title: {metadata.get('title', 'Unknown')}
        Text: {result['text']}

        """

    prompt = f"""
    You are a research assistant answering questions using the provided documents.

    Answer the question using only the context below.

    Rules:
    1. Do not use outside knowledge.
    2. If the context does not contain enough information, clearly say that the documents do not provide enough information.
    3. If the question is ambiguous, mention what is unclear.
    4. Mention the document ID and chunk ID when using information from a source.
    5. Do not present allegations as proven facts.
    6. Do not make up facts or sources.
    7. Give a clear answer instead of repeating the context.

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
        raise HTTPException(status_code=500, detail=f"Gemini error: {str(e)}")

  
    evidence = []

    for result in results:
        metadata = result["metadata"]

        evidence.append({
            "text": result["text"],
            "document_id": metadata.get("document_id"),
            "chunk_id": metadata.get("chunk_id"),
            "title": metadata.get("title"),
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
