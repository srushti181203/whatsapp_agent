"""
RAG INGEST & RETRIEVAL - QUICK START GUIDE
==========================================

This guide shows how to use the RAG module for storing and retrieving data
from the vector database using ChromaDB and SentenceTransformer embeddings.
"""

# ==============================================================================
# FILE 1: test_rag_ingest_retrieval.py
# ==============================================================================
# 
# Comprehensive unit tests for RAG functionality
# 
# Run with:
#   python tests/test_rag_ingest_retrieval.py
#
# Tests included:
#   1. BasicIngestion - Test storing documents in vector DB
#   2. SemanticRetrieval - Test retrieving semantically similar documents
#   3. MultiResultRetrieval - Test getting top-K results
#   4. BatchOperations - Test bulk ingestion and querying
#   5. Persistence - Test data persists across connections
#   6. VectorDBClass - Test the VectorDB wrapper class
#   7. EdgeCases - Test error handling and unusual inputs


# ==============================================================================
# FILE 2: demo_rag_workflow.py
# ==============================================================================
#
# Practical demonstrations of RAG workflows
#
# Run with:
#   python tests/demo_rag_workflow.py
#
# Demos included:
#   1. BasicWorkflow - Shows complete ingest + retrieve cycle
#   2. SemanticSimilarity - Shows how semantic search works
#   3. MultiQueryRetrieval - Shows relevance ranking
#   4. VectorDBClass - Shows using the VectorDB class
#   5. ErrorHandling - Shows edge case handling


# ==============================================================================
# QUICK START: Using the RAG Module in Your Code
# ==============================================================================

# Import the required modules
from rag.vectordb import VectorDB
import chromadb
from sentence_transformers import SentenceTransformer

# Option 1: Using the VectorDB wrapper class
# ==========================================
vdb = VectorDB()

# Ingest a PDF (if you have one)
# vdb.ingest_pdf("path/to/document.pdf")

# Query the database
result = vdb.query("What is the main topic?")
print(result)


# Option 2: Using ChromaDB directly (for more control)
# ====================================================
client = chromadb.PersistentClient(path="./db/chroma_persistence")
collection = client.get_or_create_collection(name="my_collection")
model = SentenceTransformer('all-MiniLM-L6-v2')

# Ingest documents
documents = ["Document 1", "Document 2", "Document 3"]
ids = ["doc_1", "doc_2", "doc_3"]
embeddings = [model.encode(doc).tolist() for doc in documents]

collection.add(
    documents=documents,
    ids=ids,
    embeddings=embeddings
)

# Retrieve documents
query = "What is in the documents?"
query_embedding = model.encode(query).tolist()
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=1  # Get top 1 result
)

print(results['documents'][0][0])  # Print the best matching document


# ==============================================================================
# API REFERENCE
# ==============================================================================

# VectorDB Class Methods:
# -----------------------
# vdb = VectorDB()
#   - Initialize a new VectorDB instance
#   - Path: Uses environment variable VECTOR_DB_PATH or defaults to "./db/chroma"
#
# vdb.ingest_pdf(file_path)
#   - Extract text from PDF and store embeddings
#   - Parameters: file_path (str) - path to PDF file
#
# vdb.query(text)
#   - Query the database for similar documents
#   - Parameters: text (str) - query string
#   - Returns: str - concatenated relevant documents


# ChromaDB Collection Methods:
# ----------------------------
# collection.add(documents, ids, embeddings)
#   - Add documents to the collection
#   - documents: List[str] - document texts
#   - ids: List[str] - unique document IDs
#   - embeddings: List[List[float]] - embedding vectors
#
# collection.query(query_embeddings, n_results)
#   - Query the collection
#   - query_embeddings: List[List[float]] - embedding vectors of queries
#   - n_results: int - number of results to return
#   - Returns: dict with 'documents', 'ids', 'distances', 'metadatas'
#
# collection.get(ids)
#   - Get documents by ID
#   - ids: List[str] - document IDs to retrieve
#   - Returns: dict with documents and metadata
#
# collection.count()
#   - Get total number of documents
#   - Returns: int


# SentenceTransformer Methods:
# ----------------------------
# model = SentenceTransformer('all-MiniLM-L6-v2')
#   - Load a pre-trained embedding model
#   - Model runs locally (no API key needed)
#
# embedding = model.encode(text)
#   - Convert text to embedding vector
#   - text: str - text to embed
#   - Returns: numpy array of shape (384,)
#   - Use .tolist() to convert to Python list for ChromaDB


# ==============================================================================
# COMMON USE CASES
# ==============================================================================

# Use Case 1: Document Store & Search
# ====================================
def document_search_demo():
    vdb = VectorDB()
    
    # Store documents
    docs = [
        "The capital of France is Paris",
        "The capital of Germany is Berlin",
        "The capital of Spain is Madrid"
    ]
    
    # Query
    query = "What is the capital of France?"
    answer = vdb.query(query)
    print(answer)


# Use Case 2: Q&A System
# ======================
def qa_system_demo():
    client = chromadb.PersistentClient(path="./db/qa_system")
    collection = client.get_or_create_collection(name="knowledge_base")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    # Knowledge base
    knowledge = {
        "q1": "Python is a programming language",
        "q2": "Machine Learning is a subset of AI",
        "q3": "Deep Learning uses neural networks"
    }
    
    for key, value in knowledge.items():
        emb = model.encode(value).tolist()
        collection.add(documents=[value], ids=[key], embeddings=[emb])
    
    # Answer questions
    question = "What is Python?"
    q_emb = model.encode(question).tolist()
    answer = collection.query(query_embeddings=[q_emb], n_results=1)
    print(answer['documents'][0][0])


# Use Case 3: Retrieval Augmented Generation (RAG)
# ================================================
def rag_demo():
    # Step 1: Ingest knowledge
    vdb = VectorDB()
    
    # Step 2: Retrieve relevant context
    user_question = "How does machine learning work?"
    context = vdb.query(user_question)
    
    # Step 3: Send to LLM with context (use your LLM here)
    # prompt = f"Context: {context}\n\nQuestion: {user_question}\n\nAnswer:"
    # response = llm.generate(prompt)  # Use your LLM here
    
    print(f"Retrieved context: {context}")


# ==============================================================================
# TROUBLESHOOTING
# ==============================================================================

# Problem: "Module not found" errors
# Solution: Make sure you're in the project root directory
#   cd /path/to/agent
#   python tests/test_rag_ingest_retrieval.py

# Problem: "VECTOR_DB_PATH not found" 
# Solution: Create the db directory or set environment variable
#   mkdir -p db/chroma_persistence
#   export VECTOR_DB_PATH="./db/chroma_persistence"

# Problem: "SentenceTransformer model downloading slowly"
# Solution: First download happens automatically, subsequent loads use cache
#   Location: ~/.cache/huggingface/

# Problem: Memory issues with large documents
# Solution: Split documents into smaller chunks before ingestion
#   chunks = text.split("\n\n")  # Split by paragraphs
#   for chunk in chunks:
#       embeddings.append(model.encode(chunk).tolist())

# ==============================================================================
# PERFORMANCE TIPS
# ==============================================================================

# 1. Batch operations for better performance
#    Add multiple documents at once instead of one by one
#    collection.add(documents=large_list, ids=large_ids, embeddings=large_embs)

# 2. Use smaller embeddings model for faster processing
#    SentenceTransformer('all-MiniLM-L6-v2')  # 384 dimensions, fast
#    vs
#    SentenceTransformer('all-mpnet-base-v2')  # 768 dimensions, slower

# 3. Limit query results
#    collection.query(query_embeddings=q, n_results=3)  # Get top 3
#    Don't set n_results too high

# 4. Preprocess documents
#    - Remove stop words
#    - Normalize text (lowercase, remove special chars)
#    - Split long documents into chunks

# 5. Use filters if available
#    collection.query(..., where={'source': 'wikipedia'})


# ==============================================================================
# NEXT STEPS
# ==============================================================================

# 1. Run the test suite to verify everything works:
#    python tests/test_rag_ingest_retrieval.py

# 2. Run the demo to see practical examples:
#    python tests/demo_rag_workflow.py

# 3. Integrate into your application:
#    from rag.vectordb import VectorDB
#    vdb = VectorDB()
#    # Use vdb.ingest_pdf() and vdb.query()

# 4. Customize for your use case:
#    - Add your own documents
#    - Adjust query parameters
#    - Connect to your LLM for RAG applications

