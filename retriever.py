# retriever.py
from typing import List, Dict
import numpy as np

try:
    from ddgs import DDGS
except Exception as e:
    DDGS = None  # we'll raise later if user tries to search

class Retriever:
    """
    Retriever wraps a web search (DuckDuckGo via ddgs) and does lightweight
    passage splitting + embedding + ranking using the provided Embedder.
    main.py expects Retriever(embedder) and a .retrieve(query, top_k_passages=5).
    """

    def __init__(self, embedder, max_results: int = 10):
        """
        embedder: instance of your Embedder class (from embedder.py)
        max_results: how many top search hits to request from DDG
        """
        if embedder is None:
            raise ValueError("embedder must be provided to Retriever(embedder)")
        self.embedder = embedder
        self.max_results = max_results
        if DDGS is None:
            # warn but don't crash on import — crash when search is attempted
            self._ddgs_available = False
        else:
            self._ddgs_available = True

    def _split_to_passages(self, title: str, body: str, url: str, max_chars: int = 800):
        """
        Split a long body into smaller passages, keeping the title attached to the first passage.
        Returns list of dicts with keys: title, text, url
        """
        if not body:
            return [{"title": title or "", "text": "", "url": url}]
        passages = []
        start = 0
        text = body.strip()
        # simple char-based chunking; can be improved with sentence splitting
        while start < len(text):
            chunk = text[start:start + max_chars]
            # try to cut at last newline or space for nicer chunks
            last_break = max(chunk.rfind("\n"), chunk.rfind(" "), chunk.rfind("."))
            if last_break > int(max_chars*0.6):
                chunk = text[start:start + last_break + 1]
                start = start + last_break + 1
            else:
                start = start + max_chars
            passages.append({"title": title or "", "text": chunk.strip(), "url": url})
        return passages

    def search(self, query: str, max_results: int = None) -> List[Dict]:
        """Low-level search wrapper that returns raw ddg results (title, body, href)."""
        if not self._ddgs_available:
            raise RuntimeError("ddgs package not installed. Install with `pip install ddgs` or use an alternative search.")
        max_results = max_results or self.max_results
        results = []
        with DDGS() as ddgs:
            # ddgs.text yields dicts with keys such as 'title','body','href'
            for r in ddgs.text(query, max_results=max_results):
                results.append({
                    "title": r.get("title"),
                    "body": r.get("body"),
                    "href": r.get("href"),
                })
        return results

    def retrieve(self, query: str, top_k_passages: int = 5, max_results: int = None) -> List[Dict]:
        """
        High-level retrieval: search -> split into passages -> embed -> score -> return top_k_passages.
        Each returned passage is a dict: {title, text, url, score}
        """
        max_results = max_results or self.max_results

        # 1) search
        try:
            try:
                hits = self.search(query, max_results=max_results)
            except Exception as e:
                print("Search failed:", e)
                return []
        except Exception as e:
            # bubble up helpful message
            raise RuntimeError(f"Search failed: {e}")

        if not hits:
            return []

        # 2) split hits into passages
        passages = []
        for h in hits:
            title = h.get("title") or ""
            body = h.get("body") or ""
            url = h.get("href") or ""
            parts = self._split_to_passages(title, body, url)
            passages.extend(parts)

        # If no textual content, return the top hits as 1-passage each
        if not passages:
            return []

        # 3) embed query and passages
        texts = [p["text"] or p["title"] for p in passages]  # prefer text, fallback to title
        # ensure not empty strings for embedder
        texts = [t if t.strip() else " " for t in texts]

        # embed query and passages using the provided embedder
        query_emb = self.embedder.embed([query])[0]  # shape (d,)
        passage_embs = self.embedder.embed(texts)    # shape (n, d)

        # 4) score passages via cosine similarity
        # use embedder's cosine matrix if available, else compute manually
        try:
            sim_matrix = self.embedder.cosine_similarity_matrix(
                query_emb.reshape(1, -1), passage_embs
            )  # shape (1, n)
            sims = sim_matrix[0].tolist()
        except Exception:
            # fallback manual
            qn = query_emb / (np.linalg.norm(query_emb) + 1e-9)
            pnorm = passage_embs / (np.linalg.norm(passage_embs, axis=1, keepdims=True) + 1e-9)
            sims = (pnorm @ qn).tolist()

        # attach scores
        for p, s in zip(passages, sims):
            p["score"] = float(s)
            # unify key names expected by main.py
            p["title"] = p.get("title", "")
            p["text"] = p.get("text", "")
            p["url"] = p.get("url", "")

        # 5) sort and return top_k_passages
        passages_sorted = sorted(passages, key=lambda x: x["score"], reverse=True)
        return passages_sorted[:top_k_passages]


if __name__ == "__main__":
    # quick manual test
    # requires ddgs installed and internet access
    from embedder import Embedder
    emb = Embedder()
    r = Retriever(emb)
    q = "Python decorators example"
    res = r.retrieve(q, top_k_passages=3, max_results=5)
    print(f"🔍 Top results for: {q}\n")
    for i, p in enumerate(res, start=1):
        print(f"{i}. {p['title']}")
        print(f"   score: {p['score']:.3f}")
        print(f"   {p['text'][:300]}...")
        print(f"   {p['url']}\n")
