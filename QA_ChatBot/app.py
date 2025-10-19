import streamlit as st
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
from langchain_community.llms.ollama import Ollama
import os


load_dotenv()

##Langsmith Tracking
os.environ['LANGCHAIN_API_KEY'] = os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "Q&A ChatBot with Ollama"

##Prompt Template
prompt = ChatPromptTemplate.from_messages(
    [
        ("system","You are a helpful assistant. Please response to the user queries"),
        ("user","Question: {question}")
    ]
)

def generate_response(question,engine,temperature,max_tokens):
    '''What ever user queries come this will interact with the model and give us the response'''
    llm = Ollama(model=engine)

    chain = prompt|llm|StrOutputParser()

    response = chain.invoke({"question":question})
    return response

##Title of the App
st.title("Enhanced Q&A ChatBot with Ollama")

# st.sidebar.title("Settings")
# api_key = st.sidebar.text_input("Enter your Hugging Face API Key:",type="password")

##Drop down to select various HuggingFace Models
engine = st.sidebar.selectbox("Select an HuggingFace Model",["mistral","gemma3:1b"])

temperature = st.sidebar.slider("Temperature",min_value=0.0,max_value=1.0,value=0.7)
max_tokens = st.sidebar.slider("Max Tokens",min_value=50,max_value=300,value=150)

##Main Interface
st.write("Go ahead and ask any question")
user_input = st.text_input("You: ")

if user_input:
    response = generate_response(user_input,engine,temperature,max_tokens)
    st.write(response)
else:
    st.write("Please provide the query!")