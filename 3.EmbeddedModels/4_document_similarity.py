from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Load API key from .env
load_dotenv()

# Initialize OpenAI embeddings model
# Note: `text-embedding-3-large` = 3072 dims by default
# You can use `dimensions` param (e.g., 512 or 1024) — avoid extremely low values like 300
embedding = OpenAIEmbeddings(model="text-embedding-3-large", dimensions=512)

# Documents
documents = [
    "Virat Kohli is an Indian cricketer known for his aggressive batting and leadership.",
    "MS Dhoni is a former Indian captain famous for his calm demeanor and finishing skills.",
    "Sachin Tendulkar, also known as the 'God of Cricket', holds many batting records.",
    "Rohit Sharma is known for his elegant batting and record-breaking double centuries.",
    "Jasprit Bumrah is an Indian fast bowler known for his unorthodox action and yorkers."
]

# Query
query = "tell me about bumrah"

# Create embeddings
doc_embeddings = embedding.embed_documents(documents)
query_embedding = embedding.embed_query(query)

# Compute cosine similarity
scores = cosine_similarity([query_embedding], doc_embeddings)[0]

# Get most similar document
best_index = int(np.argmax(scores))
best_score = scores[best_index]

# Output
print("Query:", query)
print("Most similar document:\n", documents[best_index])
print("Similarity score:", round(best_score, 4))


# C:\Users\praveen agarwal\Desktop\Langchain_Models\3.EmbeddedModels\4_document_similarity.py