
import streamlit as st
import requests


st.title("NexusAI - Research Assistant")

st.write("Ask questions about the panama papers documents.")

question = st.text_area("Enter your qustion")

if st.button("Submit"):

    if question.strip() == "":
        st.warning("Please enter a question.")

    else:

        try:
            response = requests.post(
                "http://127.0.0.1:8000/ask",
                json={"question": question}
            )

            if response.status_code == 200:

                data = response.json()

                st.subheader("Answer")
                st.write(data["answer"])

                st.subheader("Retrieved Evidence")

                for item in data["evidence"]:

                    with st.expander(
                        item["title"]+" (" + item["document_id"] + ")"):

                        st.write("Chunk ID:", item["chunk_id"])
                        st.write("Similarity Score:", round(item["score"], 3))

                        st.write("Retrieved Passage:")
                        st.write(item["text"])

                        st.write("Sources:")

                        urls = item["source_urls"].split(" | ")

                        for url in urls:

                            if url.strip() != "":
                                st.markdown("- [" + url + "](" + url + ")")

            else:
                st.error(response.text)

        except requests.exceptions.ConnectionError:
            st.error("Could not connect to the backend. Start FastAPI first.")
