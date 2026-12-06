
from google import genai


def generate_answer(query, retrieved_chunks, api_key):

    client = genai.Client(api_key=api_key)

    context = ""

    for i in range(len(retrieved_chunks)):

        chunk = retrieved_chunks[i]

        context = context + "\n\n"
        context = context + "evidence " + str(i + 1) + "\n"
        context = context + "chunk ID: " + chunk["chunk_id"] + "\n"

        context = context + "document: " + chunk["document_name"] + "\n"

        context = context + "reference date: " + chunk["reference_date"] + "\n"

        context = context + "content:\n" + chunk["text"]

    ## weak prompt gave a little not so precise answer sometimes ,so got a stricter prompt from gemini
    prompt = """
        You are an evidence-based research assistant.

        Answer the user's question using ONLY the evidence provided below.
        Rules:

        1. Do not use your own internal knowledge to add facts.
        2. Do not invent information that is not present in the evidence.
        3. Support factual claims with citations using the exact chunk IDs.
        4. Use citations in this format: [chunk_id].
        5. If the evidence does not contain enough information, clearly
        say that the available documents do not provide sufficient evidence.
        6. If the question is ambiguous, explain what is ambiguous.
        Do not make unsupported assumptions.
        7. If the retrieved evidence is irrelevant to the question,
        do not force an answer.
        8. Preserve important qualifications, dates and distinctions.
        9. Do not treat allegations or database appearances as proof
        of wrongdoing.


        """ + context + """
        User question:
        """ + query + """
        give a clear answer.
        """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response.text
