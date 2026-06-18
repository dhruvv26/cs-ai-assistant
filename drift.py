# drift.py
import numpy as np
import json
from typing import List

def mean_embedding(embeddings: List[np.ndarray]) -> np.ndarray:
    if not embeddings:
        return None
    return np.mean(np.stack(embeddings), axis=0)

def cosine(a, b):
    a = a / (np.linalg.norm(a) + 1e-9)
    b = b / (np.linalg.norm(b) + 1e-9)
    return float(np.dot(a, b))

def detect_drift(baseline_emb, recent_emb, threshold=0.85):
    if baseline_emb is None or recent_emb is None:
        return False, 1.0
    sim = cosine(baseline_emb, recent_emb)
    return (sim < threshold), sim


# Example: Load past + recent results and compare drift
if __name__ == "__main__":
    with open("results.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    print("Loaded query:", data["query"])
    print("Top result:", data["results"][0]["title"])
    # In a real setup, you’d load multiple queries and compare their embeddings
