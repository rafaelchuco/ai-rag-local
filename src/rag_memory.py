import ollama
import numpy as np
import os

# --- Cargar documentos ---
base_dir = os.path.dirname(__file__)
data_path = os.path.join(base_dir, "../data")

documents = []

for filename in os.listdir(data_path):
    if filename.endswith(".txt"):
        with open(os.path.join(data_path, filename), "r", encoding="utf-8") as f:
            documents.append(f.read())

# --- Chunking ---
def chunk_text(text, size=200):
    return [text[i:i + size] for i in range(0, len(text), size)]

chunks = []
for doc in documents:
    chunks.extend(chunk_text(doc))

# --- Embeddings ---
def get_embedding(text):
    return ollama.embeddings(
        model="nomic-embed-text",
        prompt=text
    )["embedding"]

print("⚡ Generando embeddings...")
embeddings = [get_embedding(chunk) for chunk in chunks]

# --- Similaridad ---
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# --- Memoria ---
chat_history = []

# --- Loop ---
while True:
    question = input("\n🧠 Pregunta: ")

    if question.lower() == "salir":
        break

    chat_history.append({"role": "user", "content": question})

    question_embedding = get_embedding(question)

    similarities = [
        cosine_similarity(question_embedding, emb)
        for emb in embeddings
    ]

    # TOP-K
    top_k = 5
    top_indices = np.argsort(similarities)[-top_k:][::-1]

    context = "\n".join([chunks[i] for i in top_indices])

    # --- Prompt con memoria ---
    messages = [
        {
            "role": "system",
            "content": """Eres un asistente experto en inteligencia artificial.

    Responde SIEMPRE en español.

    Usa SOLO la información del contexto cuando sea necesario.
    Puedes usar la conversación previa para dar continuidad.

    NO inventes información.
    NO agregues conocimiento externo.

    Si no sabes algo, responde exactamente:
    "No tengo esa información"
    """
        }
    ]

    # historial
    messages.extend(chat_history[-6:])  # últimas 6 interacciones

    # contexto como mensaje
    messages.append({
        "role": "user",
        "content": f"Contexto:\n{context}\n\nPregunta: {question}"
    })

    response = ollama.chat(
        model="llama3",
        messages=messages
    )

    reply = response["message"]["content"]

    print("\n🤖 Respuesta:", reply)

    chat_history.append({"role": "assistant", "content": reply})