import hashlib
import math

import chromadb


def _fallback_embed(text, dim=1536):
    """Deterministic local embedding to keep tests offline-safe."""
    data = (text or "").encode("utf-8", errors="ignore")
    digest = hashlib.sha256(data).digest()
    values = []
    for i in range(dim):
        b = digest[i % len(digest)]
        values.append((b / 255.0) * 2 - 1)
    norm = math.sqrt(sum(v * v for v in values)) or 1.0
    return [v / norm for v in values]


def test_retrieval_returns_indexed_document():
    client = chromadb.EphemeralClient()
    collection = client.get_or_create_collection(name="pdf_knowledge_test")

    doc = "Invoice total amount due is 2,596.00 USD."
    query = "What is the total amount due on the invoice?"

    collection.add(
        ids=["inv_1"],
        documents=[doc],
        embeddings=[_fallback_embed(doc)],
    )

    results = collection.query(
        query_embeddings=[_fallback_embed(query)],
        n_results=1,
    )

    assert results["documents"][0]
    assert "invoice" in results["documents"][0][0].lower()
