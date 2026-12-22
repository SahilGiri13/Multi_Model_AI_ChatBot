import os
import streamlit as st
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama

from langchain_core.messages import (HumanMessage,AIMessage,SystemMessage)

## load the env variables
load_dotenv()

## streamlit page setub
st.set_page_config(
    page_title=" Multi Model ChatBot 🤖",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Multi Model Ai ChatBot 🤖")
st.write("Chat with different AI models using LangChain.")

## Model Selection
models = st.sidebar.selectbox(
    "Select Your AI Model",
    [
        "Groq - GPT OSS 20B",
        "Groq - GPT OSS 120B",
        "Ollama - Llama 3.2"
    ]
)

## Initializ selected model
def get_model(choice):

    if choice == "Groq - GPT OSS 20B":
        return ChatGroq(
            model="openai/gpt-oss-20b",
            temperature=0.3,
            api_key=os.getenv("GROQ_API_KEY")
        )

    elif choice ==  "Groq - GPT OSS 120B":
        return ChatGroq(
            model = "openai/gpt-oss-120b",
            temperature=0.3,
            api_key=os.getenv("GROQ_API_KEY")
        )

    elif choice == "Ollama - Llama 3.2":
        return ChatOllama(
            model="llama3.2",
            temperature=0.3
        )

## Initialize chat history
if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User input
user_prompt = st.chat_input("Ask me anything...")

if user_prompt:
    st.chat_message("user").markdown(user_prompt)
    st.session_state.chat_history.append({"role":"user","content":user_prompt})

## Generate Response
try:
    llm = get_model(models)

    chat_messages = [
        SystemMessage(content="You are a helpful AI assistant.")
    ]

    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            chat_messages.append(
                HumanMessage(content=msg["content"])
            )
        else:
            chat_messages.append(
                AIMessage(content=msg["content"])
            )
    with st.chat_message("assistant"):
        with st.spinner("Bot is thinking...."):
            response = llm.invoke(chat_messages)
            answer = response.content
            st.markdown(answer)

    st.session_state.chat_history.append({
        "role": "assistant",
        "content": answer
    })

except Exception as e:
    st.error(f"Error: {e}")
