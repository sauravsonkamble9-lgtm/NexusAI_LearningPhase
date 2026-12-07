# NexusAI - Research Assistant

## About

This project is a document-based RAG system built using the Panama Papers dataset.

The idea is to ask questions about the documents and get answers based on the information present in them. Instead of directly asking an LLM to answer everything, the system first searches the documents, retrieves useful text and then sends that text to Gemini.

The dataset contains 25 documents, along with metadata and sample questions.

## Technologies used

- Python
- FastAPI for the backend
- Streamlit for the frontend
- Sentence Transformers for generating embeddings
- FAISS for vector search
- BM25 for keyword search
- CrossEncoder for reranking
- Gemini API for query expansion and answer generation

## How the system works

1. Documents are read and their text is extracted.
2. The text is cleaned and divided into smaller chunks.
3. Each chunk is converted into an embedding using Sentence Transformers.
4. The embeddings are stored in FAISS. The chunk text and its metadata are saved in a JSON file.
5. When a user asks a question, the system generates alternate search queries using Gemini.
6. It searches using both semantic search and BM25 keyword search.
7. Reciprocal Rank Fusion combines the results from both searches.
8. A CrossEncoder reranks the retrieved chunks based on how relevant they are to the original question.
9. The best chunks are sent to Gemini as context.
10. Gemini generates an answer using the retrieved information.

## Retrieval methods

There are three retrieval options in the interface.

**Semantic search**

The question is converted into an embedding and compared with the stored document embeddings using FAISS. This helps find relevant information even when the wording of the question is different from the document.

**Keyword search**

BM25 looks for matching words in the document chunks. This is useful for specific names, terms and other exact keywords.

**Hybrid search**

This uses both semantic and keyword search. Reciprocal Rank Fusion combines their rankings, so the system can use the strengths of both methods.

After retrieval, a CrossEncoder checks the question and each retrieved chunk together and reranks them.

## Files

- `ingest.py` - Reads documents, processes the text, creates chunks and embeddings, and saves the vector index and chunk data.
- `retriever.py` - Performs semantic search, BM25 search, combines results and reranks them.
- `backend.py` - FastAPI backend. Handles questions, query expansion, retrieval and Gemini answer generation.
- `app.py` - Streamlit interface where users can ask questions and inspect retrieved evidence.
- `vector_store/` - Contains the saved FAISS index and chunk data.

## How chunks are stored

Each chunk is stored as a separate dictionary in `chunks.json`.

The text and metadata are stored together. The metadata includes:

- `chunk_id`
- `document_id`
- `document_name`
- `document_type`
- `reference_date`
- `source_urls`

This helps us identify which document a retrieved chunk came from.

## Some design choices

**Why chunks?**

Sending entire documents to the LLM would use a lot of context and may include unrelated information. Splitting documents into chunks makes it easier to retrieve only the relevant parts.

**Why use embeddings?**

A normal keyword search may miss a relevant passage if the question uses different words. Embeddings help find text with a similar meaning.

**Why BM25 as well?**

Semantic search is useful for meaning, but exact names and terms are also important in this dataset. BM25 helps with those keyword matches.

**Why RRF?**

BM25 and semantic search produce different kinds of scores. Instead of directly adding those scores, RRF combines their rankings.

**Why reranking?**

The first retrieval stage finds possible matches. Reranking checks those matches more closely against the original question and puts the more relevant chunks first.

**Why Gemini?**

Gemini is used to generate alternate search queries and to produce the final answer from the retrieved context.

## Running the project

First install the required packages:

```bash
pip install -r requirements.txt
```

Make sure the document ingestion step has been run and the `vector_store` folder contains `index.faiss` and `chunks.json`.

Create a `.env` file in the project folder:

```env
GEMINI_API_KEY=your_api_key
```

Start the backend:

```bash
uvicorn backend:app --reload
```

Open another terminal and start the frontend:

```bash
streamlit run app.py
```

## Things to keep in mind

- The top-k setting controls how many chunks are finally sent to Gemini.
- A larger top-k does not always mean a better answer. It can also bring in unrelated information.
- Query expansion can help retrieval, but generated alternate queries may not always be useful.
- The system asks Gemini to answer only from the retrieved context and mention when evidence is insufficient. This depends on the model following the prompt, so it should be tested.
- Retrieved evidence is displayed separately so the user can check where the answer came from.

## Future improvements

- Improve the way citations are linked to individual claims.
- Add a more reliable check for questions that have insufficient evidence.
- Test different chunk sizes and overlap values.
- Compare retrieval results using the sample benchmark questions.
- Evaluate how much BM25, query expansion and reranking improve retrieval quality.



VIDEO LINK -https://drive.google.com/drive/folders/19BlyMATh7GgYxqOJWqIWPSZjvxRt9lN6?usp=sharing
