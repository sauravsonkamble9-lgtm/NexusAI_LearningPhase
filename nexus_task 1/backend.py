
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


@app.get("/")
def home():
    return {"message": "NexusAI backend is running"}


@app.post("/ask")
def ask(data: Question):

    query = data.question.strip()

    if query == "":
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    results = search(query, 5)

    if len(results) == 0:
        return {
            "answer": "I could not find relevant information in the provided documents.",
            "evidence": []
        }

    context = ""

    for result in results:

        meta = result["metadata"]

        context += "\n\nDocument ID: " + str(meta.get("document_id", "Unknown"))
        context += "\nChunk ID: " + str(meta.get("chunk_id", "Unknown"))
        context += "\nTitle: " + str(meta.get("title", "Unknown"))
        context += "\nText: " + result["text"]

    prompt = f"""
        You are an AI research assistant.
        
        Answer the user's question using ONLY the information
        present in the provided context.
        
        Rules:
        1. Do not use outside knowledge.
        2. Do not make up facts or information.
        3. If the context does not contain enough information,
           clearly say that the available documents do not provide
           enough evidence to answer the question.
        4. If the question is ambiguous, explain what is ambiguous.
        5. Give citations for your claims using document IDs
           and chunk IDs from the context.
        6. Do not treat allegations as proven facts.
        7. Do not assume that being mentioned in an offshore
           database means someone has committed wrongdoing.
        8. Keep the answer clear and direct.
        
        Context:
        {context}
        
        Question:
        {query}
        
        Answer:
        """

    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt
        )

        answer = response.text

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    evidence = []

    for result in results:

        meta = result["metadata"]

        evidence.append({
            "document_id": meta.get("document_id", "Unknown"),
            "chunk_id": meta.get("chunk_id", "Unknown"),
            "title": meta.get("title", "Unknown"),
            "text": result["text"],
            "score": result["score"],
            "source_urls": meta.get("source_urls", "")
        })

    return {
        "answer": answer,
        "evidence": evidence
    }
