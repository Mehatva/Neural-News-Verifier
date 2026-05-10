import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import shap
import pandas as pd
from datasets import load_dataset

def explain_model(model_path="./fake_news_model"):
    print("Loading model and tokenizer for explainability...")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    
    # Define labels for Fake News
    labels = ["Real", "Fake"]

    def predict(texts):
        inputs = tokenizer(texts.tolist(), return_tensors="pt", padding=True, truncation=True, max_length=128)
        with torch.no_grad():
            outputs = model(**inputs)
        return torch.nn.functional.softmax(outputs.logits, dim=-1).detach().cpu().numpy()

    # Use a small sample of the test set for SHAP
    dataset = load_dataset("GonzaloA/fake_news")
    test_samples = pd.DataFrame(dataset["test"])["text"][:5].values
    
    print("Initializing SHAP Explainer (this may take a minute)...")
    explainer = shap.Explainer(predict, tokenizer)
    shap_values = explainer(test_samples)
    
    # Plotting is usually done in a notebook environment
    # shap.plots.text(shap_values)
    print("SHAP explainability analysis ready. You can now visualize which words influence the model.")
    return shap_values

if __name__ == "__main__":
    # This requires the model to be saved first
    try:
        explain_model()
    except Exception as e:
        print(f"Note: Ensure model is saved at ./fake_news_model. Error: {e}")
