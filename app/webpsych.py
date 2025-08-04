#"""Importing Dependencies"""
import os
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain import hub
from langgraph.graph import START, StateGraph
from typing_extensions import List, TypedDict
from langchain.chat_models import init_chat_model
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain import hub
from langchain_core.prompts import ChatPromptTemplate
from langchain_chroma import Chroma

# Setup Firebase Firestore

PROJECT_ID = "webpsych-e8b08"
COLLECTION_NAME = "chat_history"

"""#Initializing Model, Embeddings, and DS"""
def initLLM():
  # Initiliazing LLMs
  gemini_model = init_chat_model("gemini-2.0-flash", model_provider="google_genai")
  # Initializing embeddings
  gemini_embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=os.environ.get("GOOGLE_API_KEY"))
  # Creating vector store
  gemini_vs = Chroma(
    collection_name="gemini_collection",
    embedding_function=gemini_embeddings,
    persist_directory='db/chroma_gemini_db/',
)

  model = {
    "gemini_model": gemini_model,
    "gemini_embeddings": gemini_embeddings,
    "gemini_vs": gemini_vs
  }

  return model


"""#Pulling RAG prompt"""
def generatePrompts():
  prompt = hub.pull("rlm/rag-prompt")

  template = "You are a friendly assistant for a mental diagnostic task. Analyze the following input for medical syptoms and then summarize the symptoms in a prompt format without additional text. \nInput: {user}"
  input_template = ChatPromptTemplate.from_template(template)

  template = "What mental disorder do the following symptoms describe, please describe the disorder. \nSymptoms: {input}"
  question_template = ChatPromptTemplate.from_template(template)
  
  return(prompt, input_template, question_template)

"""#Defining RAG Pipeline"""

class State(TypedDict):
  user: str
  input: str
  question: str
  context: List[Document]
  answer: str

class RAG():
  def __init__(self, model, prompt, input_template, question_template):
    self.model = model
    self.prompt = prompt
    self.input_template = input_template
    self.question_template = question_template
    self.graph = self.buildGraph()

  def retrieveSymptoms(self, state : State):
    message = self.input_template.invoke({"user": state["user"]})
    response = self.model["gemini_model"].invoke(message)
    question = self.question_template.invoke({"input": response.content}).messages[0].content # Extract content from the message list
    return {"question": question}

  def retrieveDocuments(self, state : State):
    retrieved_documents = self.model["gemini_vs"].similarity_search(state["question"])
    return {"context": retrieved_documents}


  def generate(self, state : State):
    docs_content = "\n\n".join(doc.page_content for doc in state["context"])
    messages = self.prompt.invoke({"question": state["question"], "context": docs_content})
    response = self.model["gemini_model"].invoke(messages)
    return {"answer": response.content}

  def buildGraph(self):
    graph_builder = StateGraph(State).add_sequence([self.retrieveSymptoms, self.retrieveDocuments, self.generate])
    graph_builder.add_edge(START, "retrieveSymptoms")
    graph = graph_builder.compile()
    return graph

  def generateResponse(self, input: str):
    result = self.graph.invoke({"user": input})
    return result