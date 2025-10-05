from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

# Load your OpenAI API key from .env
load_dotenv()

# Initialize embeddings model
# (Do not set `dimensions` unless absolutely required — the default full dimension is recommended)
embedding = OpenAIEmbeddings(model="text-embedding-3-large")

# List of documents to embed
documents = [
    "Delhi is the capital of India",
    "Kolkata is the capital of West Bengal",
    "Paris is the capital of France"
]

# Generate embeddings for documents
result = embedding.embed_documents(documents)

# Display the result
for i, vec in enumerate(result):
    print(f"Document {i+1} embedding length: {len(vec)}")
    print(vec[:10], "...")  # show only first 10 numbers for readability
