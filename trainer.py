# trainer.py
from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader
from typing import List, Dict
import os
import json

def load_training_data(file_path: str) -> List[Dict]:
    """
    Loads training data from a JSON file.
    The file should be a list of dictionaries, where each dict has 'query' and 'positive' keys.
    Example: [{"query": "python decorators", "positive": "Python Decorators (With Examples) - Programiz"}]
    """
    if not os.path.exists(file_path):
        return []
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def fine_tune_embedder(model: SentenceTransformer, training_data: List[Dict], epochs: int = 1, output_path: str = None):
    """
    Fine-tunes the provided SentenceTransformer model on the new data.
    
    Args:
        model (SentenceTransformer): The pre-trained model instance to fine-tune.
        training_data (List[Dict]): A list of dictionaries with 'query' and 'positive' keys.
        epochs (int): The number of training epochs. Default is 1.
        output_path (str): Directory to save the fine-tuned model. If None, the model is not saved.
    """
    if not training_data:
        print("No training data provided. Skipping fine-tuning.")
        return

    # Convert the data into InputExample objects, a format required by Sentence-Transformers
    train_examples = []
    for item in training_data:
        train_examples.append(InputExample(texts=[item['query'], item['positive']]))
    
    # Create a DataLoader to iterate over the data
    train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=16)

    # Define the loss function
    # MultipleNegativesRankingLoss is a good choice for fine-tuning with (query, positive) pairs
    train_loss = losses.MultipleNegativesRankingLoss(model)

    # Call the fit() method to start the fine-tuning process
    print(f"Starting fine-tuning with {len(train_examples)} examples for {epochs} epochs...")
    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        epochs=epochs,
        warmup_steps=100,
        output_path=output_path,
        show_progress_bar=True
    )
    print("Fine-tuning complete.")

if __name__ == "__main__":
    # This is a test block to demonstrate how the trainer works
    # In a real scenario, main.py would call this function with real data
    from embedder import Embedder

    # Use a dummy Embedder instance
    embedder_instance = Embedder() 

    # Dummy data for demonstration purposes. This would be your collected user data.
    dummy_data = [
        {"query": "best way to learn pandas", "positive": "Pandas is a popular data analysis library. The official documentation is a great place to start."},
        {"query": "explain python decorators", "positive": "A decorator in Python is a design pattern that allows a user to add new functionality to an existing object without modifying its structure."},
    ]

    # Fine-tune the model with the dummy data
    print("--- Running trainer.py in standalone test mode ---")
    fine_tune_embedder(embedder_instance.model, dummy_data, epochs=1)
    
    # You can save the model to a local directory after training if you want
    # fine_tune_embedder(embedder_instance.model, dummy_data, epochs=1, output_path="./fine_tuned_model")