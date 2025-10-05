from langchain_openai import OpenAI
from dotenv import load_dotenv

load_dotenv()  # load API key  

llm = OpenAI(model = 'gpt-3.5-turbo-instruct')

result = llm.invoke(" What is the capital of India")

print(result) 


# we dont have the openAI API key so this code throw an error this will not work 
  