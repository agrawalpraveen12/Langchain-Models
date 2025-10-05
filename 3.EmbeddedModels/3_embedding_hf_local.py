from langchain_huggingface import HuggingFaceEmbeddings

# Initialize Hugging Face embedding model
embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# List of documents to embed
documents = [
    "Delhi is the capital of India",
    "Kolkata is the capital of West Bengal",
    "Paris is the capital of France"
]

# Generate embeddings for all documents
vectors = embedding.embed_documents(documents)

# Display result
for i, vec in enumerate(vectors):
    print(f"Document {i+1} embedding length: {len(vec)}")
    print(vec[:10], "...")  # print first 10 dimensions for readability


# C:\Users\praveen agarwal\Desktop\Langchain_Models\3.EmbeddedModels\3_embedding_hf_local.py