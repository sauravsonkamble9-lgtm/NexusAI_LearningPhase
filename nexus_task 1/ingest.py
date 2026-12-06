
import csv
import json
import os

import faiss
import numpy as np

from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

DATASET_FOLDER = "NexusAI_Task1_Dataset"


VECTOR_FOLDER = "vector_store"
MODEL_NAME = "all-MiniLM-L6-v2"


def load_documents():

    documents = []
    metadata_path = os.path.join(DATASET_FOLDER, "metadata.csv")

    with open(metadata_path, "r", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            document_path = os.path.join(
                DATASET_FOLDER,
                row["filename"])

            with open(document_path, "r", encoding="utf-8") as document_file:
                text = document_file.read()

            document = {
                "document_id": row["document_id"],
                "title": row["title"],
                "document_type": row["document_type"],
                "reference_date": row["reference_date"],
                "source_urls": row["source_urls"],
                "text": text
               }

            documents.append(document)

    return documents


def clean_text(text):

    text = text.replace("\n", " ")
    text = text.replace("\t", " ")

    words = text.split()
    cleaned_text = " ".join(words)
    return cleaned_text


def create_chunks(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    all_chunks = []

    for document in documents:

        text = clean_text(document["text"])

        text_chunks = splitter.split_text(text)

        chunk_number = 0

        for chunk_text in text_chunks:

            chunk = {
                "chunk_id": document["document_id"] + "_chunk_" + str(chunk_number),
                "document_id": document["document_id"],
                "document_name": document["title"],
                "document_type": document["document_type"],
                "reference_date": document["reference_date"],
                "source_urls": document["source_urls"],
                "text": chunk_text}

            all_chunks.append(chunk)

            chunk_number = chunk_number + 1

    return all_chunks


def create_vector_store(chunks):

    model = SentenceTransformer(MODEL_NAME)

    texts = []

    for chunk in chunks:
        texts.append(chunk["text"])

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True)

    embeddings = np.array(embeddings, dtype="float32")

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    if not os.path.exists(VECTOR_FOLDER):
        os.makedirs(VECTOR_FOLDER)

    index_path = os.path.join(VECTOR_FOLDER, "index.faiss")

    faiss.write_index(index, index_path)

    chunks_path = os.path.join(VECTOR_FOLDER, "chunks.json")

    with open(chunks_path, "w", encoding="utf-8") as file:

        json.dump(
            chunks,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("Total documents:", len(chunks))
    print("Total chunks:", index.ntotal)
    print("Vector store created successfully.")


def main():

    print("Loading documents...")

    documents = load_documents()

    print("Documents loaded:", len(documents))

    print("Creating chunks...")

    chunks = create_chunks(documents)

    print("Chunks created:", len(chunks))

    print("Creating embeddings and vector store...")

    create_vector_store(chunks)


if __name__ == "__main__":
    main()
