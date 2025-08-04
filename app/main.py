from webpsych import initLLM, generatePrompts, RAG
from dotenv import load_dotenv
from typing import Union
from fastapi import FastAPI
import os

# Load environment variables
load_dotenv()

# Initialize the model and prompts
model = initLLM()
prompt, input_template, question_template = generatePrompts()

# Build the RAG pipeline graph
rag = RAG(model, prompt, input_template, question_template)

# create FastAPI object
app = FastAPI()

# API operations
@app.get("/")
def healthCheck():
    return {"status": "ok"}

@app.get("/info")
def info():
    return {'name': 'WebPsych RAG API', 'version': '1.0', 'description': 'A mental health diagnostic tool using RAG pipeline.'}

@app.get("/generate")
def generate(input: str):
    return rag.generateResponse(input)

