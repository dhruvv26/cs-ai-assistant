from sentence_transformers import SentenceTransformer
import numpy as np

class Embedder:
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def embed(self, texts):
        return np.array(self.model.encode(texts))
if __name__ == "__main__":
    emb = Embedder()
    vectors = emb.embed(["Hello world", "Python decorators"])
    print(vectors.shape)
