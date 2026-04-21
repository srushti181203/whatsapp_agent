"""
Practical demonstration of RAG Ingest and Retrieval workflow.
Shows real-world usage: ingest documents, then retrieve relevant information.
"""

import os
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import chromadb
from sentence_transformers import SentenceTransformer
from rag.vectordb import VectorDB


def demo_basic_workflow():
    """Demonstrate basic ingest and retrieval workflow."""
    print("\n" + "="*70)
    print("DEMO 1: Basic Ingest & Retrieval Workflow")
    print("="*70)
    
    # Step 3: Persistence Check (ChromaDB)
    # Ensure absolute pathing for production stability
    client = chromadb.PersistentClient(path="C:/Users/Srushti245/agent_db/")
    collection = client.get_or_create_collection(name="demo_knowledge")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    # Step 1: Ingest sample documents
    print("\n📥 STEP 1: Ingesting Documents\n")
    
    sample_documents = {
        "python_intro": "Python is an interpreted, high-level programming language. It emphasizes code readability with its use of significant indentation. Python is dynamically typed and garbage-collected, supporting multiple programming paradigms.",
        "python_uses": "Python is used for web development, data analysis, machine learning, scientific computing, automation, and more. Popular frameworks include Django, Flask, NumPy, Pandas, and TensorFlow.",
        "ml_basics": "Machine Learning is a subset of artificial intelligence. ML algorithms enable computers to learn from data without being explicitly programmed. Common ML paradigms include supervised learning, unsupervised learning, and reinforcement learning.",
        "nlp_intro": "Natural Language Processing (NLP) is a branch of AI concerned with interactions between computers and human language. NLP techniques include tokenization, named entity recognition, sentiment analysis, and machine translation.",
        "dl_neural": "Deep Learning uses artificial neural networks with multiple layers. These networks can learn complex patterns in data. Applications include computer vision, speech recognition, and natural language understanding."
    }
    
    # Ingest documents
    for doc_id, doc_text in sample_documents.items():
        embedding = model.encode(doc_text).tolist()
        collection.add(
            documents=[doc_text],
            ids=[doc_id],
            embeddings=[embedding]
        )
        print(f"  ✅ Ingested: {doc_id}")
    
    print(f"\n📊 Total documents in collection: {collection.count()}")
    
    # Step 2: Retrieve information based on queries
    print("\n\n📤 STEP 2: Retrieving Information\n")
    
    queries = [
        "What is Python and why is it useful?",
        "Tell me about machine learning applications",
        "How is NLP used in AI?",
        "What are neural networks?"
    ]
    
    for query in queries:
        query_embedding = model.encode(query).tolist()
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=1
        )
        
        if results['documents'] and results['documents'][0]:
            retrieved_doc = results['documents'][0][0]
            print(f"🔍 Query: '{query}'")
            print(f"📄 Retrieved Document:\n   {retrieved_doc}\n")
    
    return client, collection


def demo_semantic_similarity():
    """Demonstrate semantic similarity search."""
    print("\n" + "="*70)
    print("DEMO 2: Semantic Similarity Search")
    print("="*70)
    
    client = chromadb.PersistentClient(path="./db/chroma_persistence")
    collection = client.get_or_create_collection(name="similarity_demo")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    # Sample documents about different topics
    documents = {
        "cat": "Cats are small carnivorous mammals that are popular as pets. They are known for their independent nature and agility.",
        "dog": "Dogs are domesticated carnivores that are often called man's best friend. They are loyal and social animals.",
        "python_lang": "Python is a programming language known for simplicity and readability.",
        "java_lang": "Java is an object-oriented programming language used for building large-scale applications.",
        "bicycle": "A bicycle is a human-powered vehicle with two wheels. It's an eco-friendly mode of transportation."
    }
    
    # Ingest documents
    for doc_id, doc_text in documents.items():
        embedding = model.encode(doc_text).tolist()
        collection.add(documents=[doc_text], ids=[doc_id], embeddings=[embedding])
    
    # Query with semantically similar terms
    print("\n🔍 Testing Semantic Similarity:\n")
    
    test_queries = [
        ("feline pet", "Should match 'cat' document"),
        ("programming language", "Should match Python or Java"),
        ("two-wheeled transport", "Should match 'bicycle'")
    ]
    
    for query, expected in test_queries:
        query_embedding = model.encode(query).tolist()
        results = collection.query(query_embeddings=[query_embedding], n_results=1)
        
        if results['documents'] and results['documents'][0]:
            print(f"  Query: '{query}'")
            print(f"  Expected: {expected}")
            print(f"  Retrieved: {results['documents'][0][0][:60]}...")
            print()


def demo_multi_query_retrieval():
    """Demonstrate retrieving multiple results for ranking/relevance."""
    print("\n" + "="*70)
    print("DEMO 3: Multi-Result Retrieval (Relevance Ranking)")
    print("="*70)
    
    client = chromadb.PersistentClient(path="./db/chroma_persistence")
    collection = client.get_or_create_collection(name="ranking_demo")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    # Documents about AI
    ai_documents = {
        "ai_general": "Artificial Intelligence (AI) is the simulation of human intelligence by machines. It includes learning, reasoning, and self-correction.",
        "ml_subset": "Machine Learning is a subset of AI where systems learn from data. It includes supervised and unsupervised learning.",
        "dl_neural": "Deep Learning is a subset of ML using neural networks with multiple layers for complex pattern recognition.",
        "nlp_field": "Natural Language Processing enables computers to understand and process human language through various techniques.",
        "cv_vision": "Computer Vision enables machines to interpret visual information from images and videos.",
        "robotics_ai": "Robotics combines AI with mechanical systems to create autonomous machines that can interact with the environment."
    }
    
    # Ingest
    for doc_id, doc_text in ai_documents.items():
        embedding = model.encode(doc_text).tolist()
        collection.add(documents=[doc_text], ids=[doc_id], embeddings=[embedding])
    
    # Query and retrieve top 3 results
    print("\n🔍 Query and Relevance Ranking:\n")
    
    query = "How do machines learn from data?"
    query_embedding = model.encode(query).tolist()
    
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3
    )
    
    print(f"Query: '{query}'")
    print(f"Top 3 Results (by relevance):\n")
    
    for i, (doc, dist) in enumerate(zip(results['documents'][0], results['distances'][0]), 1):
        print(f"{i}. Relevance Score: {1 - dist:.2%}")
        print(f"   Content: {doc[:70]}...\n")


def demo_vectordb_class():
    """Demonstrate using the VectorDB class."""
    print("\n" + "="*70)
    print("DEMO 4: Using the VectorDB Class")
    print("="*70)
    
    # Initialize VectorDB
    print("\n✅ Initializing VectorDB class...")
    vdb = VectorDB()
    
    # Add sample documents
    print("\n📥 Adding documents to VectorDB...\n")
    
    docs = [
        "The sky is blue and full of stars at night.",
        "Machine learning models require large amounts of training data.",
        "Python's simplicity makes it ideal for rapid development.",
        "Data science involves statistics, programming, and domain expertise.",
        "Cloud computing provides on-demand computing resources."
    ]
    
    doc_ids = [f"vdb_doc_{i}" for i in range(len(docs))]
    
    for doc_id, doc_text in zip(doc_ids, docs):
        embedding = vdb.embedding_fn([doc_text])[0]
        vdb.collection.add(
            documents=[doc_text],
            ids=[doc_id],
            embeddings=[embedding]
        )
        print(f"  ✅ Added: {doc_text[:50]}...")
    
    # Query using VectorDB
    print(f"\n📤 Querying VectorDB:\n")
    
    test_query = "What programming language is popular for data science?"
    print(f"Query: '{test_query}'")
    
    # Use the query method
    result = vdb.query(test_query)
    print(f"\nResult: {result[:100]}...")
    
    return vdb


def demo_error_handling():
    """Demonstrate handling common scenarios."""
    print("\n" + "="*70)
    print("DEMO 5: Error Handling & Edge Cases")
    print("="*70)
    
    client = chromadb.PersistentClient(path="./db/chroma_persistence")
    collection = client.get_or_create_collection(name="edge_cases_demo")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    try:
        # Edge case 1: Single character query
        print("\n1️⃣  Single Character Query:")
        query = "A"
        embedding = model.encode(query).tolist()
        collection.add(documents=["Test document"], ids=["test_1"], embeddings=[embedding])
        
        query_emb = model.encode(query).tolist()
        results = collection.query(query_embeddings=[query_emb], n_results=1)
        print(f"  ✅ Handled query: '{query}'")
        
        # Edge case 2: Large batch
        print("\n2️⃣  Large Batch Ingestion:")
        batch_docs = [f"Document number {i} with content about topic {i % 5}" for i in range(100)]
        batch_ids = [f"batch_{i}" for i in range(100)]
        batch_embeddings = [model.encode(doc).tolist() for doc in batch_docs]
        
        collection.add(documents=batch_docs, ids=batch_ids, embeddings=batch_embeddings)
        print(f"  ✅ Successfully ingested 100 documents")
        print(f"  📊 Collection size: {collection.count()} documents")
        
        # Edge case 3: Numeric queries
        print("\n3️⃣  Numeric Query:")
        numeric_query = "12345"
        numeric_emb = model.encode(numeric_query).tolist()
        results = collection.query(query_embeddings=[numeric_emb], n_results=1)
        print(f"  ✅ Handled numeric query: '{numeric_query}'")
        
        print("\n✅ All edge cases handled successfully!")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")


def main():
    """Run all demos."""
    print("\n" + "="*70)
    print("RAG INGEST & RETRIEVAL - PRACTICAL DEMONSTRATIONS")
    print("="*70)
    
    try:
        demo_basic_workflow()
        demo_semantic_similarity()
        demo_multi_query_retrieval()
        demo_vectordb_class()
        demo_error_handling()
        
        print("\n" + "="*70)
        print("✅ ALL DEMONSTRATIONS COMPLETED SUCCESSFULLY")
        print("="*70)
        print("\n📝 Summary of Demonstrations:")
        print("  1. Basic ingest and retrieval workflow")
        print("  2. Semantic similarity search")
        print("  3. Ranking results by relevance")
        print("  4. Using the VectorDB wrapper class")
        print("  5. Handling edge cases and errors")
        
    except Exception as e:
        print(f"\n❌ Error during demonstration: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
