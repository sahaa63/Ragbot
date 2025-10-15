import streamlit as st
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import openai
import os

# --- 1. SETUP & INITIALIZATION ---

st.set_page_config(page_title="Conversational Search (RAG)", layout="wide")
st.title("🤖 Conversational Search System")
st.markdown("This app demonstrates a Retrieval-Augmented Generation (RAG) system to answer questions based on a knowledge base.")

# Initialize session state to securely store the API key
if 'api_key' not in st.session_state:
    st.session_state.api_key = None

# Load the sentence-transformer model (cached for performance)
@st.cache_resource
def load_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

model = load_model()

# Load the FAISS index and documents (cached for performance)
@st.cache_resource
def load_knowledge_base():
    try:
        index = faiss.read_index('knowledge_base.index')
        with open('documents.txt', 'r') as f:
            documents = f.read().splitlines()
        return index, documents
    except FileNotFoundError:
        st.error("Knowledge base not found. Please run `build_knowledge_base.py` first.")
        return None, None

index, documents = load_knowledge_base()

# --- 2. CORE RAG LOGIC ---

def get_answer(query):
    """
    Performs the RAG process: Retrieve -> Augment -> Generate.
    Reads the API key from st.session_state.
    """
    if index is None or documents is None:
        return "Knowledge base is not loaded. Cannot process the query.", ""
    
    # Check for API key in session state
    if not st.session_state.api_key:
        st.error("OpenAI API Key is not set. Please set it in the sidebar.")
        return "API Key not set.", ""
        
    openai.api_key = st.session_state.api_key

    # --- Step A: Retrieve ---
    # 1. Embed the user's query
    query_embedding = model.encode([query], convert_to_tensor=False).astype('float32')
    
    # 2. Search the FAISS index for the top K most similar documents
    K = 3 # Retrieve top 3 most relevant chunks
    distances, indices = index.search(query_embedding, K)
    
    # 3. Get the actual text of the retrieved documents
    retrieved_context = [documents[i] for i in indices[0]]
    context_str = "\n\n---\n\n".join(retrieved_context)

    # --- Step B: Augment ---
    # Create the prompt for the LLM, including the retrieved context
    prompt = f"""
    You are a helpful AI assistant. Your task is to answer the user's question based *only* on the provided context.
    If the context does not contain the answer, you must state that you cannot answer with the given information.
    Do not use any external knowledge.

    **Provided Context:**
    {context_str}

    **User's Question:**
    {query}

    **Answer:**
    """

    # --- Step C: Generate ---
    # Call the OpenAI API to generate the final answer
    try:
        response = openai.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
        )
        return response.choices[0].message.content, context_str
    except openai.AuthenticationError:
         return "AuthenticationError: Your OpenAI API key is invalid. Please check and re-enter it.", context_str
    except Exception as e:
        return f"An error occurred: {e}", context_str

# --- 3. STREAMLIT UI ---

# --- Sidebar for API Key Management ---
st.sidebar.header("🔑 API Key Configuration")
st.sidebar.markdown("[Get an OpenAI API key](https://platform.openai.com/account/api-keys)")

api_key_input = st.sidebar.text_input(
    "Enter your OpenAI API Key:", 
    type="password", 
    help="Your API Key is stored securely in the session state and is not saved anywhere else."
)

if st.sidebar.button("Save API Key"):
    if api_key_input:
        st.session_state.api_key = api_key_input
        st.sidebar.success("API Key saved successfully!")
    else:
        st.sidebar.warning("Please enter an API Key.")

# Display a persistent status message about the API key
if st.session_state.api_key:
    st.sidebar.success("API Key is set.", icon="✔️")
else:
    st.sidebar.error("API Key is not set.", icon="❌")

# --- Main App Interface ---
if index is not None:
    st.sidebar.markdown("---")
    st.sidebar.info(f"✅ Knowledge base loaded with {len(documents)} documents.")

    query = st.text_input("Ask a question about the Chrono-Widget 5000:", value="How long does the battery last?")

    if st.button("Get Answer"):
        # Check for API key before proceeding
        if not st.session_state.api_key:
            st.error("Please enter and save your OpenAI API key in the sidebar first.")
        elif not query:
            st.warning("Please enter a question.")
        else:
            with st.spinner("Searching knowledge base and generating answer..."):
                answer, context = get_answer(query)
                st.subheader("📝 Answer")
                st.write(answer)

                with st.expander("🔍 Show Retrieved Context"):
                    st.text(context)
