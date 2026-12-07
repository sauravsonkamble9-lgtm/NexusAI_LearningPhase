
import streamlit as st
import requests


st.set_page_config(page_title="NexusAI Research Assistant", page_icon="📄")

st.title("NexusAI Research Assistant")
st.write("Ask questions about the Panama Papers documents.")

question = st.text_area("Enter your question")

col1, col2 = st.columns(2)

with col1:
    strategy = st.selectbox(
        "Retrieval method",
        ["hybrid", "semantic", "keyword"]
    )

with col2:
    top_k = st.selectbox(
        "Number of chunks",
        [3, 5, 7, 10, 15],
        index=1
    )


if st.button("Ask"):
    if not question.strip():
        st.warning("Please enter a question.")

    else:
        with st.spinner("Searching documents and generating answer..."):

            try:
                response = requests.post(
                    "http://127.0.0.1:8000/ask",
                    json={
                        "question": question,
                        "top_k": top_k,
                        "strategy": strategy
                    },
                    timeout=120
                )

                if response.status_code == 200:
                    data = response.json()

                    st.subheader("Answer")
                    st.write(data["answer"])

                    st.subheader("Search details")
                    st.write("Retrieval method:", data["strategy"])
                    st.write("Top K:", data["top_k"])

                    with st.expander("Expanded search queries"):
                        for query in data["queries"]:
                            st.write("- ", query)

                    st.subheader("Retrieved evidence")

                    for i, item in enumerate(data["evidence"]):
                        with st.expander(
                            f"{i + 1}. {item.get('title') or 'Document'}"
                        ):
                            st.write("Document ID:", item.get("document_id"))
                            st.write("Chunk ID:", item.get("chunk_id"))
                            st.write(item["text"])

                            st.write(
                                "Rerank score:",
                                round(item["rerank_score"], 4)
                            )

                            urls = item.get("source_urls")

                            if urls:
                                st.write("Source:", urls)

                else:
                    st.error(response.text)

            except requests.exceptions.ConnectionError:
                st.error("Could not connect to FastAPI. Start the backend first.")

            except requests.exceptions.Timeout:
                st.error("The request took too long. Try again.")

            except Exception as e:
                st.error(str(e))
