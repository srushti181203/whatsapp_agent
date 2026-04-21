from llm.azure_openai import get_embedding
import chromadb
import os

class AzureEmbeddingFunction:
    def __call__(self, input):
        # ChromaDB calls this method with input
        if isinstance(input, str):
            return get_embedding(input)
        elif isinstance(input, list):
            return get_embedding(input)
        else:
            raise ValueError(f"Unsupported input type: {type(input)}")

    def embed_query(self, input):
        return get_embedding(input)

    def embed_documents(self, input):
        return get_embedding(input)

    def name(self):
        return "azure_openai"

class VectorDB:
    def __init__(self):
        # Using Azure OpenAI for embeddings (text-embedding-3-small)
        self.embedding_fn = AzureEmbeddingFunction()
        self.client = chromadb.PersistentClient(path=os.getenv("VECTOR_DB_PATH", "./db/chroma"))
        self.collection = self.client.get_or_create_collection(
            name="agent_knowledge", 
            embedding_function=self.embedding_fn
        )

    def ingest_pdf(self, file_path):
        try:
            import pymupdf4llm
        except ImportError as exc:
            raise ImportError(
                "pymupdf4llm is required for ingest_pdf(). Install it with: pip install pymupdf4llm"
            ) from exc

        # Extract PDF content as Markdown
        md_text = pymupdf4llm.to_markdown(file_path)
        # Split into chunks (simple split for testing)
        chunks = md_text.split("\n\n")
        
        # Fix: Use filename in ID to prevent overwriting previous PDFs
        base_name = os.path.basename(file_path)
        ids = [f"{base_name}_chunk_{i}" for i in range(len(chunks))]
        
        self.collection.add(documents=chunks, ids=ids)
        print(f"✅ Ingested {len(chunks)} sections from PDF.")

    def query(self, text):
        # Check if collection has any documents
        if self.collection.count() == 0:
            return "No documents ingested yet. Use ingest_pdf() to add PDF documents for context."
        
        results = self.collection.query(query_texts=[text], n_results=2)
        if results and results.get('documents') and results['documents'][0]:
            # Return the most relevant document chunks
            return " ".join(results['documents'][0])
        
        return "No relevant context found in documents."


    
