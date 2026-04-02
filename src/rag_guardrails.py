import ollama
import numpy as np
import os
import re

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

# --- 5. Normalización ---
def normalize(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    return text.strip()

# --- 6. Detectar follow-up ---
def is_followup(question):
    keywords = ["eso", "esto", "lo anterior", "eso que dijiste"]
    return any(k in question.lower() for k in keywords)

# --- 7. Config ---
SIMILARITY_THRESHOLD = 0.55

# --- 8. Memoria simple ---
last_question = ""

# --- 9. Loop ---
while True:
    question = input("\n🧠 Pregunta: ")

    if question.lower() == "salir":
        break

    # --- 🔥 CONTEXTO CONVERSACIONAL ---
    if is_followup(question) and last_question:
        combined_question = last_question + " " + question
    else:
        combined_question = question

    # --- NORMALIZAR ---
    clean_question = normalize(combined_question)

    # --- EMBEDDING ---
    question_embedding = get_embedding(clean_question)

    similarities = [
        cosine_similarity(question_embedding, emb)
        for emb in embeddings
    ]

    max_similarity = max(similarities)
    print(f"🔎 Similaridad máxima: {max_similarity:.2f}")

    # --- 🚨 GUARDRAIL 1 ---
    if max_similarity < SIMILARITY_THRESHOLD:
        print("\n🤖 Respuesta: No tengo esa información")
        last_question = question
        continue

    # --- TOP-K ---
    top_k = 5
    top_indices = np.argsort(similarities)[-top_k:][::-1]

    selected_chunks = [chunks[i] for i in top_indices]

    context = "\n\n".join(
        [f"[Fuente: {c['source']}]\n{c['text']}" for c in selected_chunks]
    )

    # --- 🚨 GUARDRAIL 2 ---
    validation_prompt = f"""
La pregunta es:
"{question}"

¿Se puede responder usando SOLO este contexto?

{context}

Responde únicamente: SI o NO
"""

    validation = ollama.chat(
        model="llama3",
        messages=[{"role": "user", "content": validation_prompt}],
        options={"temperature": 0}
    )

    decision = validation["message"]["content"].strip().upper()

    if "NO" in decision:
        print("\n🤖 Respuesta: No tengo esa información")
        last_question = question
        continue

    # --- Prompt final ---
    messages = [
        {
            "role": "system",
            "content": """Eres un asistente experto en inteligencia artificial.

Responde SIEMPRE en español.

Usa SOLO la información del contexto.
NO inventes, NO supongas.

Si no está en el contexto, responde:
"No tengo esa información"
"""
        },
        {
            "role": "system",
            "content": f"Contexto disponible:\n{context}"
        },
        {
            "role": "user",
            "content": question
        }
    ]

    response = ollama.chat(
        model="llama3",
        messages=messages,
        options={"temperature": 0.2}
    )

    print("\n🤖 Respuesta:", response["message"]["content"])

    # --- Guardar última pregunta ---
    last_question = question