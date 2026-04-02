import ollama
import numpy as np
import os

# --- 1. Leer todos los archivos ---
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
    doc_chunks = chunk_text(doc["content"])
    for chunk in doc_chunks:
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


# --- 5. Loop ---
while True:
    question = input("\n🧠 Pregunta: ")

    if question.lower() == "salir":
        break

    question_embedding = get_embedding(question)

    similarities = [
        cosine_similarity(question_embedding, emb)
        for emb in embeddings
    ]

    # --- 6. TOP-K ---
    top_k = 7
    top_indices = np.argsort(similarities)[-top_k:][::-1]

    selected_chunks = [chunks[i] for i in top_indices]

    context = "\n\n".join(
        [f"[Fuente: {c['source']}]\n{c['text']}" for c in selected_chunks]
    )

    # --- 7. Prompt ---
    prompt = f"""
    Eres un asistente experto en inteligencia artificial.

    Tu tarea es responder usando SOLO el contexto proporcionado.
    Puedes combinar información de múltiples fragmentos.

    Responde SIEMPRE en español y de forma clara.

    Contexto:
    {context}

    Pregunta: {question}

    Reglas:
    - Si la respuesta está parcialmente, intégrala.
    - Si no está en absoluto, responde: "No tengo esa información"
    """

    # --- 8. LLM ---
    response = ollama.chat(
        model="llama3",
        messages=[{"role": "user", "content": prompt}]
    )

    print("\n🤖 Respuesta:", response["message"]["content"])