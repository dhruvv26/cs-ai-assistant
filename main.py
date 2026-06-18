# main.py
import argparse
from embedder import Embedder
from retriever import Retriever
from user_profile import load_profile, save_profile
from drift import detect_drift, mean_embedding
from trainer import fine_tune_embedder, load_training_data
import numpy as np
import os
import json

HISTORY_EMB_PATH = "query_embeddings.npy"
HISTORY_QUERIES_PATH = "query_history.json"
RELEVANCE_HISTORY_PATH = "relevance_history.json"

def load_history():
    if os.path.exists(HISTORY_EMB_PATH):
        embs = np.load(HISTORY_EMB_PATH, allow_pickle=True)
        return list(embs)
    return []

def save_history(embs):
    np.save(HISTORY_EMB_PATH, np.array(embs, dtype=object), allow_pickle=True)

# Updated re_train function in main.py
def re_train(embedder_instance):
    """
    Triggers the re-training process with collected user data.
    """
    print("\n\n*** Re-training started... ***")
    
    training_data = []
    
    history = []
    if os.path.exists(HISTORY_QUERIES_PATH):
        with open(HISTORY_QUERIES_PATH, "r") as f:
            history = json.load(f)

    for item in history[-10:]: # Use the last 10 queries
        if item.get('top_passage') and item.get('top_passage').get('text'):
            training_data.append({
                "query": item['query'],
                "positive": item['top_passage']['text']
            })

    if not training_data:
        print("No training data provided. Skipping fine-tuning.")
        return

    # Prepare data for fine-tuning
    from sentence_transformers import InputExample
    train_examples = []
    for item in training_data:
        train_examples.append(InputExample(texts=[item['query'], item['positive']]))
    
    from torch.utils.data import DataLoader
    train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=16)

    from sentence_transformers import losses
    train_loss = losses.MultipleNegativesRankingLoss(embedder_instance.model)

    # Call the fit() method on the SentenceTransformer model
    embedder_instance.model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        epochs=1,
        warmup_steps=100,
        output_path="./fine_tuned_embedder",
        show_progress_bar=True
    )
    
    print("Fine-tuned model saved to ./fine_tuned_embedder")
    
    # Reset history
    save_history([])
    if os.path.exists(HISTORY_QUERIES_PATH):
        os.remove(HISTORY_QUERIES_PATH)
    
    print("*** Re-training complete. The assistant has adapted. ***")
        
def append_query_history(query, passages):
    h = []
    if os.path.exists(HISTORY_QUERIES_PATH):
        with open(HISTORY_QUERIES_PATH, "r") as f:
            h = json.load(f)
    
    top_passage = {"text": passages[0]['text'], "title": passages[0]['title']} if passages else None
    h.append({"query": query, "top_passage": top_passage})
    
    with open(HISTORY_QUERIES_PATH, "w") as f:
        json.dump(h, f, indent=2)

# --- Updated make_prompt function to include chat history ---
def make_prompt(query, context_passages, profile, chat_history):
    system = "You are an assistant specialized in Computer Science and coding. Answer concisely and accurately. Use the context when relevant."
    persona = ""
    if profile.get("name"):
        persona += f"User: {profile['name']}\n"
    if profile.get("expertise_keywords"):
        persona += "User expertise: " + ", ".join(profile["expertise_keywords"]) + "\n"
    persona += "Preferred style: " + profile.get("preferred_style","concise") + "\n"
    
    is_conversational_query = any(word in query.lower() for word in ["last question", "last answer", "previous question", "previous answer", "what was that"])

    from embedder import Embedder
    # Use the embedder's tokenizer for accurate token counting
    embedder = Embedder()
    
    context = ""
    MAX_CONTEXT_TOKENS = 300
    current_tokens = 0
    
    if not is_conversational_query:
        for i, p in enumerate(context_passages):
            passage_text = f"[{i+1}] (score={p['score']:.3f}) {p['title']}\n{p['text']}\nSource: {p['url']}\n\n"
            
            # Use the tokenizer to get an accurate token count
            passage_tokens = len(embedder.model.tokenize(passage_text)['input_ids'])
            
            if current_tokens + passage_tokens > MAX_CONTEXT_TOKENS:
                break
            
            context += passage_text
            current_tokens += passage_tokens
        
        context = "\n\n--- Retrieved passages ---\n" + context

    history_string = ""
    if chat_history:
        history_string = "\n\n--- Conversation History ---\n"
        for h in chat_history[-2:]:
            history_string += f"User: {h['query']}\nAssistant: {h['answer']}\n"

    prompt = f"{system}\n{persona}\n{history_string}\nGiven the query: {query}\nUse the retrieved context to answer. If context is insufficient, be honest and give pointers."

    if not is_conversational_query:
        prompt = prompt + "\n\n" + context
    
    return prompt

def main_loop():
    profile = load_profile()
    
    try:
        embedder = Embedder(model_name="./fine_tuned_embedder")
        print("Using fine-tuned embedder model.")
    except Exception:
        embedder = Embedder()
        print("Using default embedder model.")
        
    retriever = Retriever(embedder)

    history_embs = load_history()
    baseline_emb = None
    if history_embs:
        baseline_emb = mean_embedding(history_embs)
    
    re_train_count = 0
    
    # --- New: Initialize chat history here ---
    chat_history = [] 

    print("CS Assistant (retrieval prototype). Type 'profile' to edit profile, 'quit' to exit.")
    while True:
        q = input("\nAsk (computer science / coding): ").strip()
        if q.lower() in ["quit", "exit"]:
            break
        if q.lower() == "profile":
            print("Current profile:", profile)
            k = input("Set name (or Enter to skip): ").strip()
            if k:
                profile["name"] = k
            ks = input("Comma-separated expertise keywords (or Enter skip): ").strip()
            if ks:
                profile["expertise_keywords"] = [s.strip() for s in ks.split(",") if s.strip()]
            save_profile(profile)
            continue

        passages = retriever.retrieve(q, top_k_passages=2)
        if not passages:
            print("No passages found. Try a different query.")
            continue

        print("\nTop passages (ranked):\n")
        for i, p in enumerate(passages):
            print(f"--- Passage {i+1} (score {p['score']:.3f}) ---")
            print(p['title'] or "")
            print(p['text'][:800].strip() + ("..." if len(p['text']) > 800 else ""))
            print(f"Source: {p['url']}\n")

        use_llm = True
        if use_llm:
            from model_adapter import generate_with_llama
            prompt = make_prompt(q, passages, profile, chat_history) # Pass history to function
            ans = generate_with_llama(prompt, model_path="mistral-7b-instruct-v0.2.Q4_K_M.gguf")
            print("\n=== Answer (LLM) ===\n", ans)
            
            # --- New: Append to chat history ---
            chat_history.append({"query": q, "answer": ans})
        else:
            print("\nNo local LLM configured. The assistant returned top-ranked passages for you to read.")
            print("If you want the assistant to synthesize an answer, configure a local LLM and enable it in main.py")

        q_emb = embedder.embed([q])[0]
        history_embs.append(q_emb)
        save_history(history_embs)
        
        append_query_history(q, passages)

        if len(history_embs) >= 8:
            if baseline_emb is None:
                baseline_emb = mean_embedding(history_embs)
            
            recent = mean_embedding(history_embs[-8:])
            is_drift, sim = detect_drift(baseline_emb, recent, threshold=0.82)
            
            if is_drift:
                print(f"\n*** Drift detected (similarity to baseline {sim:.3f} < threshold). Re-training... ***")
                re_train(embedder)
                
                embedder = Embedder(model_name="./fine_tuned_embedder")
                history_embs = load_history()
                baseline_emb = mean_embedding(history_embs)
                re_train_count += 1
            else:
                print(f"(No drift: similarity to baseline {sim:.3f})")

if __name__ == "__main__":
    main_loop()