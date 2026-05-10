import pandas as pd
from datasets import load_dataset
from transformers import AutoTokenizer

def load_fake_news_dataset():
    """
    Loads the Fake News dataset from Hugging Face.
    Labels: 0: Real, 1: Fake (Binary)
    """
    print("Loading Fake News dataset...")
    dataset = load_dataset("GonzaloA/fake_news")
    return dataset

def preprocess_data(tokenizer_name="distilroberta-base"):
    """
    Tokenizes the dataset and prepares it for training.
    """
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    dataset = load_fake_news_dataset()

    def tokenize_function(examples):
        # We use the 'text' column for this dataset
        return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=128)

    print(f"Tokenizing dataset with {tokenizer_name}...")
    tokenized_datasets = dataset.map(tokenize_function, batched=True)
    
    # Remove columns that are not needed for the model
    tokenized_datasets = tokenized_datasets.remove_columns(["text", "title"])
    tokenized_datasets = tokenized_datasets.rename_column("label", "labels")
    tokenized_datasets.set_format("torch")
    
    return tokenized_datasets, tokenizer

if __name__ == "__main__":
    # Test locally (without downloading full dataset if not needed)
    tokenized_datasets, tokenizer = preprocess_data()
    print("Preprocessing complete.")
    print(f"Train samples: {len(tokenized_datasets['train'])}")
