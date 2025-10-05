from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os

# Load .env file
load_dotenv()

# Initialize Gemini model (you can change to "gemini-2.5-pro" if you want)
model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

# Ask a question
response = model.invoke("What is the capital of India?")

# Print only the message text
print(response.content)


# C:\Users\praveen agarwal\Desktop\Langchain_Models\2.ChatModels\3_chatmodel_google.py

# This file works  beacuse we have the gemini API key  