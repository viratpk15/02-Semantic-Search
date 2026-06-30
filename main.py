# # ----------- first replace code------------#
# # ---------------------------------------------------------
# # PROJECT 02 - SEMANTIC SEARCH
# # STEP 2 - Generate Our First Embedding
# # ---------------------------------------------------------

# from sentence_transformers import SentenceTransformer

# # Load the embedding model
# model = SentenceTransformer("all-MiniLM-L6-v2")

# print("✅ Model Loaded Successfully!\n")

# # ---------------------------------------------------------
# # Sentence to convert into an embedding
# # ---------------------------------------------------------
# sentence1 = "I love playing basketball."
# sentence2 = "Basketball is my favourite sport."

# embedding1 = model.encode(sentence1)
# embedding2 = model.encode(sentence2)

# print(sentence1)
# print(sentence2)

# print(len(embedding1))
# print(len(embedding2))
# # ---------------------------------------------------------
# # Generate embedding
# # ---------------------------------------------------------
# embedding = model.encode(sentence1)
# embedding = model.encode(sentence2)

# print("✅ Embedding generated!\n")

# # Length of the embedding vector
# print(f"Embedding Length: {len(embedding1)}")
# print(f"Embedding Length: {len(embedding2)}")

# # Data type
# print(f"Data Type: {type(embedding1)}")
# print(f"Data Type: {type(embedding2)}")

# # Print first 10 values
# print("\nFirst 10 numbers:")

# print(embedding1[:10])
# print(embedding2[:10])











# # ----------- second replace code------------#
# from sentence_transformers import SentenceTransformer
# from sentence_transformers.util import cos_sim

# # Load embedding model
# model = SentenceTransformer("all-MiniLM-L6-v2")

# # Two sentences
# sentence1 = "I love playing basketball."
# sentence2 = "I enjoy playing basketball every weekend."

# # Generate embeddings
# embedding1 = model.encode(sentence1)
# embedding2 = model.encode(sentence2)

# # Calculate cosine similarity
# similarity = cos_sim(embedding1, embedding2)

# print(f"\nSentence 1: {sentence1}")
# print(f"Sentence 2: {sentence2}")

# print("\nCosine Similarity:")
# print(similarity)
















# ----------- third replace code------------#
# ---------------------------------------------------------
# PROJECT 02 - MINI SEMANTIC SEARCH ENGINE
# ---------------------------------------------------------

# from sentence_transformers import SentenceTransformer
# from sentence_transformers.util import cos_sim

# # Load model
# model = SentenceTransformer("all-MiniLM-L6-v2")

# # Documents
# documents = [
#     "Basketball is my favourite sport.",
#     "I love programming in Python.",
#     "Pizza tastes amazing.",
#     "Artificial Intelligence is changing the world.",
#     "Football is played by millions of people."
# ]

# print("Generating document embeddings...\n")

# # Generate embeddings ONLY ONCE
# document_embeddings = model.encode(documents)

# print("✅ Document embeddings stored!\n")

# # User query
# query = "I enjoy playing basketball."

# query_embedding = model.encode(query)

# print(f"Query: {query}\n")

# best_score = -1
# best_document = ""

# # Compare query with stored embeddings
# for document, embedding in zip(documents, document_embeddings):

#     score = cos_sim(query_embedding, embedding).item()

#     print(f"{document}")
#     print(f"Similarity: {score:.4f}\n")

#     if score > best_score:
#         best_score = score
#         best_document = document

# print("-" * 50)
# print(f"Best Match: {best_document}")
# print(f"Score: {best_score:.4f}")
















# # ----------- fourth replace code. ------------#
# import chromadb
# from sentence_transformers import SentenceTransformer

# # Load our embedding model
# model = SentenceTransformer("all-MiniLM-L6-v2")

# # Create ChromaDB client
# client = chromadb.Client()

# # Create collection
# collection = client.create_collection("my_documents")

# # Documents
# documents = [
#     "Basketball is my favourite sport.",
#     "I love programming in Python.",
#     "Pizza tastes amazing.",
#     "Artificial Intelligence is changing the world.",
#     "Football is played by millions of people."
# ]

# # Generate embeddings ourselves
# embeddings = model.encode(documents).tolist()

# # Store documents + embeddings
# collection.add(
#     documents=documents,
#     embeddings=embeddings,
#     ids=["1","2","3","4","5"]
# )

# # User query
# query = "I enjoy playing basketball."

# # Generate query embedding ourselves
# query_embedding = model.encode(query).tolist()

# # Search
# results = collection.query(
#     query_embeddings=[query_embedding],
#     n_results=3
# )

# print("\nTop Results:\n")

# for i in range(len(results["documents"][0])):
#     print(results["documents"][0][i])
#     print(results["distances"][0][i])
#     print()












# # ----------- fifth replace code. ------------#
import os
import chromadb
from dotenv import load_dotenv
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------
# Load Environment Variables
# ---------------------------------------------------------
load_dotenv()

# ---------------------------------------------------------
# Load Embedding Model
# ---------------------------------------------------------
print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

print("✅ Embedding model loaded!")

# ---------------------------------------------------------
# Read PDF
# ---------------------------------------------------------
print("\nReading PDF...")

reader = PdfReader("data/sample.pdf")

text = ""

for page in reader.pages:
    extracted_text = page.extract_text()

    if extracted_text:
        text += extracted_text + "\n"

print("✅ PDF Loaded!")

# ---------------------------------------------------------
# Chunk the PDF
# ---------------------------------------------------------
CHUNK_SIZE = 500

chunks = []

for i in range(0, len(text), CHUNK_SIZE):
    chunks.append(text[i:i + CHUNK_SIZE])

print(f"✅ Created {len(chunks)} chunks")

# ---------------------------------------------------------
# Generate Embeddings
# ---------------------------------------------------------
print("\nGenerating embeddings...")

embeddings = model.encode(chunks).tolist()

print("✅ Embeddings generated!")

# ---------------------------------------------------------
# Create ChromaDB
# ---------------------------------------------------------
client = chromadb.Client()

collection = client.create_collection(
    name="aws_notes"
)

# ---------------------------------------------------------
# Store Chunks
# ---------------------------------------------------------
collection.add(
    ids=[str(i) for i in range(len(chunks))],
    documents=chunks,
    embeddings=embeddings
)

print("✅ Chunks stored in ChromaDB!")

# ---------------------------------------------------------
# Ask User Question
# ---------------------------------------------------------
query = input("\nAsk a question: ")

# ---------------------------------------------------------
# Generate Query Embedding
# ---------------------------------------------------------
query_embedding = model.encode(query).tolist()

# ---------------------------------------------------------
# Retrieve Top 3 Chunks
# ---------------------------------------------------------
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=3
)

# ---------------------------------------------------------
# Build Context
# ---------------------------------------------------------
context = "\n\n".join(results["documents"][0])

# ---------------------------------------------------------
# Groq Client
# ---------------------------------------------------------
client_groq = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

# ---------------------------------------------------------
# Ask LLM
# ---------------------------------------------------------
response = client_groq.chat.completions.create(

    model="llama-3.3-70b-versatile",

    messages=[
        {
            "role": "system",
            "content": """
You are a helpful AI assistant.

Answer ONLY using the provided context.

If the answer is not available in the context,
reply:

"I couldn't find that information in the PDF."
"""
        },
        {
            "role": "user",
            "content": f"""
Context:

{context}

Question:

{query}
"""
        }
    ]
)

# ---------------------------------------------------------
# Print Answer
# ---------------------------------------------------------
print("\n" + "=" * 70)
print("ANSWER")
print("=" * 70)

print(response.choices[0].message.content)