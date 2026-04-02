import ollama
import numpy as np
import os

# --- 1. Cargar documentos ---
base_dir = os.path.dirname(__file__)
data_path = os.path.join(base_dir, "../data")

documents = []

for filename in os.listdir(data_path):
    if filename.endswith(".txt"):
        with open(os.path.join(data_path, filename), "r", encoding="utf-8") as f:
            documents.append({
                "name": filename,
                "content": f.read()
            })

print(f"📄 Documentos cargados: {len(documents)}")

# --- 2. Chunking ---
def chunk_text(text, size=200):
    return [text[i:i + size] for i in range(0, len(text), size)]

chunks = []

for doc in documents:
    for chunk in chunk_text(doc["content"]):
        chunks.append({
            "text": chunk,
            "source": doc["name"]
        })

print(f"🧩 Total chunks: {len(chunks)}")

# --- 3. Embeddings ---
def get_embedding(text):
    return ollama.embeddings(
        model="nomic-embed-text",
        prompt=text
    )["embedding"]

print("⚡ Generando embeddings...")
embeddings = [get_embedding(chunk["text"]) for chunk in chunks]

# --- 4. Similaridad ---
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# --- 5. Memoria ---
chat_history = []

# --- 6. Loop ---
while True:
    question = input("\n🧠 Pregunta: ")

    if question.lower() == "salir":
        break

    chat_history.append({"role": "user", "content": question})

    # Embedding de la pregunta
    question_embedding = get_embedding(question)

    similarities = [
        cosine_similarity(question_embedding, emb)
        for emb in embeddings
    ]

    # --- 7. TOP-K ---
    top_k = 5
    top_indices = np.argsort(similarities)[-top_k:][::-1]

    selected_chunks = [chunks[i] for i in top_indices]

    context = "\n\n".join(
        [f"[Fuente: {c['source']}]\n{c['text']}" for c in selected_chunks]
    )

    # --- 8. Construir mensajes ---
    messages = [
        {
            "role": "system",
            "content": """Eres un asistente experto en inteligencia artificial.

Responde SIEMPRE en español.

Usa SOLO la información del contexto.
NO deduzcas, NO supongas, NO inventes.

Si la respuesta no está explícitamente en el contexto, responde exactamente:
"No tengo esa información"
"""
        },
        {
            "role": "system",
            "content": f"""
Contexto disponible:
{context}

IMPORTANTE:
- Solo responde si la respuesta está explícitamente en el texto.
- No infieras relaciones que no están escritas.
"""
        }
    ]

    # --- 9. Agregar historial ---
    messages.extend(chat_history[-6:])  # últimas interacciones

    # --- 10. Llamar modelo ---
    response = ollama.chat(
        model="llama3",
        messages=messages,
        options={
            "temperature": 0.2
        }
    )

    reply = response["message"]["content"]

    print("\n🤖 Respuesta:", reply)

    chat_history.append({"role": "assistant", "content": reply})