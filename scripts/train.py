import torch
from transformers import AutoModelForSequenceClassification, TrainingArguments, Trainer
from scripts.preprocess import preprocess_data
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average='weighted')
    acc = accuracy_score(labels, predictions)
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

def train_model(model_name="distilroberta-base"):
    tokenized_datasets, tokenizer = preprocess_data(model_name)
    
    # Load model with 2 labels for Fake News
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    
    training_args = TrainingArguments(
        output_dir="./results",
        evaluation_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=3,
        weight_decay=0.01,
        fp16=True,  # Mixed Precision Training - Hits the "Distributed Computing" angle!
        logging_dir='./logs',
        logging_steps=100,
        save_strategy="epoch",
        load_best_model_at_end=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["validation"],
        compute_metrics=compute_metrics,
    )

    print("Starting training...")
    trainer.train()
    
    print("Evaluating on test set...")
    trainer.evaluate(tokenized_datasets["test"])
    
    model.save_pretrained("./fake_news_model")
    tokenizer.save_pretrained("./fake_news_model")
    print("Model saved to ./fake_news_model")

if __name__ == "__main__":
    train_model()
