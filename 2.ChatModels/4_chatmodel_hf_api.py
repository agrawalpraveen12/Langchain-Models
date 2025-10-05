from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
import os

# Load .env
load_dotenv()

# Get token
hf_token = os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN")

#  Use a model actually available on Hugging Face Inference API
llm = HuggingFaceEndpoint(
    repo_id="mistralai/Mixtral-8x7B-Instruct-v0.1",  # Reliable, inference-supported
    huggingfacehub_api_token=hf_token,
    temperature=0.4,
    max_new_tokens=256
)

# Wrap in LangChain chat interface
model = ChatHuggingFace(llm=llm)

# Test a query
response = model.invoke("What is the capital of India?")

print(response.content)




# C:\Users\praveen agarwal\Desktop\Langchain_Models\2.ChatModels\4_chatmodel_hf_api.py


# run successfully 
