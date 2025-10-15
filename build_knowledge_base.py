import os
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

print("Starting the offline knowledge base creation process...")

# 1. Define your document data (your knowledge base)
# In a real system, this would come from a database, API, or files.
documents = [
    "The Chrono-Widget 5000 is a state-of-the-art time management device.",
    "To set the time on the Chrono-Widget 5000, press and hold the 'Mode' button for 3 seconds.",
    "The device features a durable titanium casing and a sapphire crystal display.",
    "The Chrono-Widget 5000 has a battery life of up to 7 days on a single charge.",
    "For technical support, please contact our helpline at 1-800-CHRONO-WIDGET.",
    "The warranty for the Chrono-Widget 5000 covers manufacturing defects for one year.",
    "You can sync the Chrono-Widget 5000 with your smartphone via the ChronoLink app.",
    "The ChronoLink app is available for both iOS and Android devices.",
    "To charge the device, use the provided magnetic charging cable."
]

# 2. Load a pre-trained sentence-transformer model
# This model is excellent for converting sentences into meaningful vector embeddings.
print("Loading the sentence-transformer model...")
model = SentenceTransformer('all-MiniLM-L6-v2')

# 3. Generate embeddings for the documents
print("Generating embeddings for all documents in the knowledge base...")
doc_embeddings = model.encode(documents, convert_to_tensor=False)

# 4. Build a FAISS index
# FAISS is a library for efficient similarity search.
print("Building the FAISS index...")
embedding_dimension = doc_embeddings.shape[1]
index = faiss.IndexFlatL2(embedding_dimension) # Using a simple L2 distance index
index.add(doc_embeddings.astype('float32')) # Add the document embeddings to the index

# 5. Save the index and the documents for later use
# We need to save both the FAISS index and the original documents
# so we can retrieve the text when we find a match.
print("Saving the FAISS index and documents...")
faiss.write_index(index, 'knowledge_base.index')

# Save documents in a simple text file, one per line
with open('documents.txt', 'w') as f:
    for doc in documents:
        f.write(f"{doc}\n")

print("Knowledge base created successfully! Files 'knowledge_base.index' and 'documents.txt' are ready.")