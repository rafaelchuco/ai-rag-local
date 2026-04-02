import ollama
import numpy as np
import os

# --- 1. Leer archivo ---
base_dir = os.path.dirname(__file__)
file_path = os.path.join(base_dir, "../data/doc01.txt")

with open(file_path, "r", encoding="utf-8") as f:
    text = f.read()


# --- 2. Chunking ---
def chunk_text(text, size=200):
    chunks = []
    for i in range(0, len(text), size):
        chunks.append(text[i:i + size])
    return chunks


chunks = chunk_text(text)


# --- 3. Embeddings ---
def get_embedding(text):
    response = ollama.embeddings(
        model="nomic-embed-text",
        prompt=text
    )
    return response["embedding"]


print("Generando embeddings...")
embeddings = [get_embedding(chunk) for chunk in chunks]


# --- 4. Similaridad ---
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


# --- 5. Loop interactivo ---
while True:
    question = input("\nPregunta: ")

    if question.lower() == "salir":
        break

    # Embedding de la pregunta
    question_embedding = get_embedding(question)

    # Similaridad
    similarities = [
        cosine_similarity(question_embedding, emb)
        for emb in embeddings
    ]

    # --- 6. TOP-K ---
    top_k = 2
    top_indices = np.argsort(similarities)[-top_k:]

    selected_chunks = [chunks[i] for i in top_indices]
    context = "\n".join(selected_chunks)

    # --- 7. Prompt ---
    prompt = f"""
    Eres un asistente que responde SOLO con la información del contexto.
    Responde SIEMPRE en español.

    Contexto:
    {context}

    Pregunta: {question}

    Si la respuesta no está en el contexto, responde exactamente:
    "No tengo esa información"
    """

    # --- 8. Llamada al modelo ---
    response = ollama.chat(
        model="llama3",
        messages=[{"role": "user", "content": prompt}]
    )

    print("\nRespuesta:", response["message"]["content"])