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

def get_answer(query, api_key):
    """
    Performs the RAG process: Retrieve -> Augment -> Generate
    """
    if index is None or documents is None:
        return "Knowledge base is not loaded. Cannot process the query.", ""
        
    openai.api_key = api_key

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
    except Exception as e:
        return f"An error occurred with the OpenAI API: {e}", context_str

# --- 3. STREAMLIT UI ---

# Get OpenAI API key from user
api_key = st.sidebar.text_input("Enter your OpenAI API Key:", type="password")
st.sidebar.markdown("[Get an OpenAI API key](https://platform.openai.com/account/api-keys)")

if index is not None:
    st.sidebar.success(f"✅ Knowledge base loaded with {len(documents)} documents.")

    query = st.text_input("Ask a question about the Chrono-Widget 5000:", value="How long does the battery last?")

    if st.button("Get Answer"):
        if not api_key:
            st.error("Please enter your OpenAI API key in the sidebar.")
        elif not query:
            st.warning("Please enter a question.")
        else:
            with st.spinner("Searching knowledge base and generating answer..."):
                answer, context = get_answer(query, api_key)
                st.subheader("📝 Answer")
                st.write(answer)

                with st.expander("🔍 Show Retrieved Context"):
                    st.text(context)

---

### ## Step 4: How to Run

1.  **Set your OpenAI API Key:** It's best practice to set this as an environment variable, but for this app, you can just paste it into the sidebar.

2.  **Run the Offline Pipeline:** Open your terminal and run this command once.
    ```bash
    python build_knowledge_base.py
    ```
    You should see two new files appear: `knowledge_base.index` and `documents.txt`.

3.  **Run the Streamlit App:** Now, start the web server.
    ```bash
    streamlit run app.py
    ```
    Your web browser should open with the application running. Enter your API key, ask a question, and see the RAG pipeline in action!

This implementation provides a solid, demonstrable prototype that you can talk through confidently in your interview. Good luck!
