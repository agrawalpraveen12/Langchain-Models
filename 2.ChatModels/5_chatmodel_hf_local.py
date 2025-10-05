from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace
from transformers import pipeline

# Create the pipeline (default cache location will be used)
pipe = pipeline(
    task='text-generation',
    model='TinyLlama/TinyLlama-1.1B-Chat-v1.0',
    temperature=0.5,
    max_new_tokens=100
)

# Wrap with LangChain
llm = HuggingFacePipeline(pipeline=pipe)
model = ChatHuggingFace(llm=llm)

# Ask a question
result = model.invoke("What is the capital of India?")
print(result.content)


# C:\Users\praveen agarwal\Desktop\Langchain_Models\2.ChatModels\5_chatmodel_hf_local.py

# successfully run 