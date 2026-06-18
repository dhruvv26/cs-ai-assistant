# pipeline.py
from retriever import Retriever
from embedder import Embedder
import numpy as np

class CSPipeline:
    def __init__(self):
        self.embedder = Embedder()
        self.retriever = Retriever(self.embedder)  # pass embedder here ✅

    def query(self, text, top_k=5):
        # Step 1: Retrieve documents
        results = self.retriever.search(text, top_k)

        # Step 2: Get embeddings for query + results
        query_vec = self.embedder.embed([text])[0]
        doc_texts = [r.get('snippet') or r.get('body') or r.get('content') or r.get('title', '') for r in results]
        doc_vecs = self.embedder.embed(doc_texts)

        # Step 3: Compute cosine similarity
        sims = self._cosine_similarity(query_vec, doc_vecs)

        # Step 4: Attach similarity scores
        for i, r in enumerate(results):
            r['similarity'] = float(sims[i])

        # Step 5: Sort by similarity
        ranked = sorted(results, key=lambda x: x['similarity'], reverse=True)
        return ranked

    def _cosine_similarity(self, vec, mat):
        vec = vec / np.linalg.norm(vec)
        mat = mat / np.linalg.norm(mat, axis=1, keepdims=True)
        return np.dot(mat, vec)

if __name__ == "__main__":
    pipeline = CSPipeline()
    query = "Python decorators example"
    ranked_results = pipeline.query(query, top_k=5)

    for r in ranked_results:
        title = r.get('title', 'N/A')
        url = r.get('url') or r.get('link') or r.get('href') or 'N/A'
        snippet = r.get('snippet') or r.get('body') or r.get('content') or 'N/A'
        score = r.get('similarity', 0.0)

        print(f"\nTitle: {title}")
        print(f"URL: {url}")
        print(f"Score: {score:.4f}")
        print(f"Snippet: {snippet}")


