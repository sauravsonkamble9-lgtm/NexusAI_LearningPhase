# NexusAI - Research Assistant

## About the project

This project is a RAG based research assistant made using the Panama Papers dataset given in the task.

The idea is simple. Instead of asking Gemini to answer everything from its own knowledge, we first search through the given documents and find the parts which are related to the question. These parts are then sent to Gemini so it can generate an answer using them.

The user can also see which documents and passages were used for the answer.

## Technologies used

- Python
- Sentence Transformers
- FAISS
- Gemini API
- FastAPI
- Streamlit

## How it works

There are mainly 3 parts in this project.

1. Document processing
2. Backend
3. Frontend

First we process all the documents and split their text into smaller chunks. We generate embeddings for these chunks and store them in FAISS.

When the user asks something, the question is also converted into an embedding. FAISS searches for the most similar chunks and returns them.

These chunks are sent to Gemini along with the question. Gemini generates an answer using the given context.

FastAPI handles this whole process and Streamlit is used for the interface.

## Files

### ingest.py

This file is used for processing the dataset.

It reads the documents, extracts their text and splits it into smaller chunks.

We also keep the document information along with each chunk, like document ID, title and other metadata. This is important because later we need to know where a particular chunk came from.

After that, Sentence Transformers generates embeddings for the chunks and they are stored in FAISS.

The chunk text and metadata are also saved separately in a JSON file.

### retriever.py

This file handles the retrieval part.

It loads the FAISS index, the saved chunks and the embedding model.

Whenever a question is asked, it converts the question into an embedding and searches FAISS for the top 5 similar chunks.

It then returns the actual text along with its metadata and similarity score.

We use FAISS because it makes searching through the embeddings easier. Since our dataset is relatively small, we are using a simple exact search instead of anything more complicated.

### backend.py

This file contains the FastAPI backend.

It has an `/ask` endpoint which receives the question from the frontend.

It calls the retriever to get the relevant chunks. These chunks are added to the prompt along with the question and sent to Gemini.

Gemini is instructed to answer using only the given context. It is also told to mention when there is not enough information to answer a question.

The backend then sends the answer and retrieved passages back to the frontend.

### app.py

This file contains the Streamlit interface.

The user can enter a question and submit it.

The question is sent to the FastAPI backend. Once the response is received, the answer is displayed.

Below the answer, the user can also open the retrieved passages and see their document IDs, chunk IDs, similarity scores and source links.

## Some design choices

### Why RAG?

Our task is to answer questions based on the provided documents. A normal LLM might answer using its existing knowledge, even if that information is not present in our dataset.

Using RAG helps us retrieve information from our own documents before generating an answer.

### Why Sentence Transformers?

We need to compare the meaning of a question with the meaning of document chunks.

Sentence Transformers converts text into embeddings, which are numerical representations of text.

This helps us find related passages even when the exact words used in the question are different.

### Why FAISS?

FAISS is used to store and search the embeddings.

We are using `IndexFlatIP`. Since we normalize the embeddings before storing and searching, the inner product gives us cosine similarity.

We chose this because our dataset is small and an exact search is enough for now.

### Why store chunks in JSON?

FAISS stores the vectors, but we also need the original text and document information.

So we store the chunks and their metadata in `chunks.json`.

The position of each chunk in this file matches its position in the FAISS index. This helps us get the original text whenever FAISS returns a matching index.

### Why FastAPI and Streamlit?

FastAPI handles the backend work like retrieval and calling Gemini.

Streamlit is used for the frontend because it lets us make a simple interface directly in Python.

Keeping them separate also means the frontend does not need to know how retrieval or answer generation works.

## Handling questions

We have instructed Gemini to use only the retrieved context and not make up information.

If the retrieved passages do not contain enough information, it is instructed to say that the documents do not provide enough evidence.

It is also instructed to explain when a question is ambiguous.

However, these instructions are given through the prompt. They do not guarantee that Gemini will always behave correctly. We need to test these cases using the sample questions.

## Running the project

First create and activate a virtual environment.

```bash
python3 -m venv venv
source venv/bin/activate
```

Install the required packages.

```bash
pip install -r requirements.txt
```

Set the Gemini API key.

```bash
export GEMINI_API_KEY="your_api_key"
```

Run the ingestion file to create the vector store.

```bash
python ingest.py
```

Start the backend.

```bash
uvicorn backend:app --reload
```

Open another terminal and start the frontend.

```bash
streamlit run app.py
```

## Things to improve

There are still some things which need to be tested properly.

- Check how well the retriever works on the given sample questions.
- Try different chunk sizes and see which gives better results.
- Check questions where the required information is spread across multiple chunks.
- Test irrelevant and unanswerable questions.
- Check whether the citations generated by Gemini actually match the retrieved passages.

The main thing is that the answer should be based on the documents and the user should be able to check the evidence behind it.
