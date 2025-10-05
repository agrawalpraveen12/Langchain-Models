from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

# Use a valid model. Don’t set dimensions unless API supports it and you understand the behavior.
embedding = OpenAIEmbeddings(model="text-embedding-3-large")

result = embedding.embed_query("Delhi is the capital of India")

print(result)
print("Length of embedding:", len(result))


# C:\Users\praveen agarwal\Desktop\Langchain_Models\3.EmbeddedModels\1_embedding_openai_query.py

# dont have openAI API key   