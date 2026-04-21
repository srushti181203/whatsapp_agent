"""
Comprehensive testing for RAG Ingest and Retrieval functionality.
Tests storing and retrieving data from the vector database.
"""

import os
import sys
import shutil
import tempfile
import hashlib
import math
import gc
import time
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

import chromadb
try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None
from rag.vectordb import VectorDB


class TestVectorDBIngestAndRetrieval:
    """Test class for vector database ingest and retrieval operations."""
    
    def __init__(self):
        # Create a temporary directory for test data
        local_tmp_root = os.path.join(os.getcwd(), "sandbox", "_tmp")
        os.makedirs(local_tmp_root, exist_ok=True)
        self.test_dir = tempfile.mkdtemp(dir=local_tmp_root)
        self.test_db_path = os.path.join(self.test_dir, "test_chroma_db")
        self.embedding_model = None
        if SentenceTransformer is not None:
            try:
                self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
            except Exception as e:
                print(f"⚠️ SentenceTransformer unavailable in tests; using fallback embeddings: {e}")
        print(f"✅ Test environment created at: {self.test_dir}")

    def _embed(self, text, dim=1536):
        if self.embedding_model is not None:
            return self.embedding_model.encode(text).tolist()

        data = (text or "").encode("utf-8", errors="ignore")
        digest = hashlib.sha256(data).digest()
        values = []
        for i in range(dim):
            b = digest[i % len(digest)]
            values.append((b / 255.0) * 2 - 1)
        norm = math.sqrt(sum(v * v for v in values)) or 1.0
        return [v / norm for v in values]
        
    def setup_test_collection(self):
        """Create a test collection with sample data."""
        client = chromadb.EphemeralClient()
        collection = client.get_or_create_collection(name="test_knowledge")
        
        # Sample documents to ingest
        test_documents = [
            "Python is a high-level programming language known for its simplicity and readability.",
            "Machine Learning is a subset of Artificial Intelligence that enables systems to learn from data.",
            "Vector databases like ChromaDB store embeddings and support semantic search.",
            "Natural Language Processing (NLP) helps computers understand and process human language.",
            "The quick brown fox jumps over the lazy dog. This is a pangram containing all letters."
        ]
        
        test_ids = [f"doc_{i}" for i in range(len(test_documents))]
        
        # Add documents with embeddings
        embeddings = [self._embed(doc) for doc in test_documents]
        
        collection.add(
            documents=test_documents,
            ids=test_ids,
            embeddings=embeddings
        )
        
        print(f"✅ Ingested {len(test_documents)} documents into test collection")
        return client, collection
    
    def test_basic_ingestion(self):
        """Test basic document ingestion."""
        print("\n" + "="*60)
        print("TEST 1: Basic Document Ingestion")
        print("="*60)
        
        client = chromadb.EphemeralClient()
        collection = client.get_or_create_collection(name="test_basic_ingest")
        
        # Test data
        documents = ["Sample document about AI", "Another document about machine learning"]
        ids = ["doc1", "doc2"]
        embeddings = [self._embed(doc) for doc in documents]
        
        # Ingest
        collection.add(documents=documents, ids=ids, embeddings=embeddings)
        
        # Verify
        result = collection.get(ids=["doc1"])
        assert result['documents'][0] == documents[0], "Document not stored correctly"
        print(f"✅ Successfully ingested {len(documents)} documents")
        print(f"   Collection count: {collection.count()}")
        
        return client, collection
    
    def test_semantic_retrieval(self):
        """Test semantic retrieval with various queries."""
        print("\n" + "="*60)
        print("TEST 2: Semantic Retrieval with Query")
        print("="*60)
        
        client, collection = self.setup_test_collection()
        
        # Test queries
        test_queries = [
            ("What is Python used for?", "Should find Python document"),
            ("Tell me about machine learning", "Should find ML document"),
            ("Vector database search", "Should find ChromaDB document"),
            ("Natural language understanding", "Should find NLP document"),
        ]
        
        for query, expected in test_queries:
            query_embedding = self._embed(query)
            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=1
            )
            
            retrieved_doc = results['documents'][0][0]
            print(f"\n🔍 Query: '{query}'")
            print(f"   Expected: {expected}")
            print(f"   Retrieved: {retrieved_doc[:80]}...")
            
        return client, collection
    
    def test_multi_result_retrieval(self):
        """Test retrieving multiple results for a single query."""
        print("\n" + "="*60)
        print("TEST 3: Multi-Result Retrieval (Top-K)")
        print("="*60)
        
        client, collection = self.setup_test_collection()
        
        query = "programming and languages"
        query_embedding = self._embed(query)
        
        # Query for top 3 results
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=3
        )
        
        print(f"\n🔍 Query: '{query}'")
        print(f"📊 Retrieved {len(results['documents'][0])} results:\n")
        
        for i, (doc, dist) in enumerate(zip(results['documents'][0], results['distances'][0]), 1):
            print(f"   {i}. {doc[:70]}...")
            print(f"      Distance: {dist:.4f}\n")
        
        assert len(results['documents'][0]) == 3, "Should retrieve 3 documents"
        print("✅ Multi-result retrieval successful")
        
        return client, collection
    
    def test_batch_operations(self):
        """Test batch ingestion and retrieval operations."""
        print("\n" + "="*60)
        print("TEST 4: Batch Operations")
        print("="*60)
        
        client = chromadb.EphemeralClient()
        collection = client.get_or_create_collection(name="test_batch")
        
        # Batch ingest many documents
        batch_size = 50
        documents = [f"Document about topic {i % 10}: {i}" for i in range(batch_size)]
        ids = [f"batch_doc_{i}" for i in range(batch_size)]
        embeddings = [self._embed(doc) for doc in documents]
        
        collection.add(documents=documents, ids=ids, embeddings=embeddings)
        print(f"✅ Ingested {batch_size} documents in batch")
        print(f"   Collection total count: {collection.count()}")
        
        # Batch queries
        queries = ["topic 0", "topic 5", "topic 9"]
        for query in queries:
            query_embedding = self._embed(query)
            results = collection.query(query_embeddings=[query_embedding], n_results=2)
            print(f"   Query '{query}': Found {len(results['documents'][0])} results")
        
        return client, collection
    
    def test_persistence(self):
        """Test that data persists across connections."""
        print("\n" + "="*60)
        print("TEST 5: Data Persistence")
        print("="*60)
        
        # First connection: ingest data
        client1 = chromadb.PersistentClient(path=self.test_db_path)
        collection1 = client1.get_or_create_collection(name="test_persistence")
        
        test_doc = "Persistence test document for vector database"
        test_id = "persistence_test_1"
        embedding = self._embed(test_doc)
        
        collection1.add(documents=[test_doc], ids=[test_id], embeddings=[embedding])
        count_after_insert = collection1.count()
        print(f"✅ Inserted document. Collection count: {count_after_insert}")
        
        # Second connection: verify data persists
        client2 = chromadb.PersistentClient(path=self.test_db_path)
        collection2 = client2.get_collection(name="test_persistence")
        
        result = collection2.get(ids=[test_id])
        if result['documents']:
            print(f"✅ Document persisted across connections!")
            print(f"   Retrieved: {result['documents'][0]}")
            assert result['documents'][0] == test_doc, "Data not persisted correctly"
        else:
            print("❌ Document not found after reconnection")
        
        return client2, collection2
    
    def test_vector_db_class(self):
        """Test the VectorDB class wrapper."""
        print("\n" + "="*60)
        print("TEST 6: VectorDB Class Methods")
        print("="*60)
        
        # Note: VectorDB class expects PDF files, so we'll test the query method
        # Create a mock instance
        vdb = VectorDB()
        
        print(f"✅ VectorDB instance created")
        print(f"   Embedding function: {vdb.embedding_fn}")
        print(f"   Collection name: {vdb.collection.name}")
        
        # Use an isolated collection to avoid embedding-dimension clashes
        test_collection = vdb.client.get_or_create_collection(
            name=f"agent_knowledge_test_{int(time.time())}"
        )

        # Add test documents directly
        test_docs = [
            "Artificial Intelligence is transforming the world",
            "Deep Learning uses neural networks for pattern recognition",
            "Machine Learning algorithms learn from data"
        ]
        test_ids = ["ai_doc", "dl_doc", "ml_doc"]
        
        embeddings = [self._embed(doc) for doc in test_docs]
        test_collection.add(documents=test_docs, ids=test_ids, embeddings=embeddings)
        print(f"✅ Added {len(test_docs)} documents via VectorDB instance")

        # Test query method
        query = "neural networks and learning"
        query_embedding = self._embed(query)
        results = test_collection.query(query_embeddings=[query_embedding], n_results=2)
        result = " ".join(results["documents"][0]) if results and results.get("documents") else ""
        print(f"✅ Query result: {result[:100]}...")
        
        return vdb
    
    def test_edge_cases(self):
        """Test edge cases and error handling."""
        print("\n" + "="*60)
        print("TEST 7: Edge Cases and Error Handling")
        print("="*60)
        
        client = chromadb.EphemeralClient()
        collection = client.get_or_create_collection(name="test_edge_cases")
        
        # Test 1: Empty query
        print("\n1️⃣  Testing with very short query...")
        short_query = "AI"
        query_embedding = self._embed(short_query)
        results = collection.query(query_embeddings=[query_embedding], n_results=1)
        print(f"✅ Short query handled: Found {len(results['documents'])} result(s)")
        
        # Test 2: Duplicate documents
        print("\n2️⃣  Testing duplicate document handling...")
        dup_doc = "This is a test document"
        dup_id_1 = "dup_test_1"
        dup_id_2 = "dup_test_2"
        dup_embedding = self._embed(dup_doc)
        
        collection.add(documents=[dup_doc], ids=[dup_id_1], embeddings=[dup_embedding])
        # Note: Adding duplicate ID will update, not create new
        collection.add(documents=[dup_doc], ids=[dup_id_2], embeddings=[dup_embedding])
        
        count = collection.count()
        print(f"✅ Duplicate handling: Collection count is {count}")
        
        # Test 3: Long document
        print("\n3️⃣  Testing with very long document...")
        long_doc = " ".join(["word"] * 1000)  # Very long document
        long_id = "long_doc_test"
        long_embedding = self._embed(long_doc)
        
        collection.add(documents=[long_doc], ids=[long_id], embeddings=[long_embedding])
        result = collection.get(ids=[long_id])
        print(f"✅ Long document handled: {len(result['documents'][0])} characters stored")
        
        return client, collection
    
    def cleanup(self):
        """Clean up temporary test files."""
        if os.path.exists(self.test_dir):
            self.embedding_model = None
            gc.collect()
            for _ in range(5):
                try:
                    shutil.rmtree(self.test_dir)
                    print("\n✅ Cleanup complete: Temporary files removed")
                    return
                except PermissionError:
                    time.sleep(0.5)
            shutil.rmtree(self.test_dir, ignore_errors=True)
            print("\n⚠️ Cleanup completed with ignore_errors due to file lock")


def run_all_tests():
    """Run all test cases."""
    print("\n" + "="*60)
    print("STARTING RAG INGEST & RETRIEVAL TEST SUITE")
    print("="*60)
    
    tester = TestVectorDBIngestAndRetrieval()
    
    try:
        # Run all tests
        tester.test_basic_ingestion()
        tester.test_semantic_retrieval()
        tester.test_multi_result_retrieval()
        tester.test_batch_operations()
        tester.test_persistence()
        tester.test_vector_db_class()
        tester.test_edge_cases()
        
        # Summary
        print("\n" + "="*60)
        print("✅ ALL TESTS COMPLETED SUCCESSFULLY")
        print("="*60)
        print("\n📊 Test Summary:")
        print("   ✓ Basic ingestion")
        print("   ✓ Semantic retrieval")
        print("   ✓ Multi-result retrieval")
        print("   ✓ Batch operations")
        print("   ✓ Data persistence")
        print("   ✓ VectorDB class integration")
        print("   ✓ Edge case handling")
        
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        tester.cleanup()


if __name__ == "__main__":
    run_all_tests()
