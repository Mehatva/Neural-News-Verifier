# 🛡️ Neural News Verifier

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![Transformers](https://img.shields.io/badge/%F0%9F%A4%97-Transformers-orange.svg)](https://huggingface.co/docs/transformers/index)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An end-to-end misinformation detection pipeline leveraging state-of-the-art **NLP Transformers** and **Explainable AI (XAI)**. This system doesn't just predict if a news article is fake; it uses **SHAP** and **LIME** to explain *why*, providing human-interpretable insights into model decision-making.

---

## 🚀 Key Features

- **Transformer-based Classification**: Utilizes advanced pre-trained models (BERT/RoBERTa) for high-accuracy news classification.
- **Explainable AI (XAI)**: Integrated SHAP and LIME visualizations to highlight specific words and phrases that contribute to a "fake" or "real" score.
- **Interactive Dashboard**: A clean, modern **Streamlit** UI for real-time inference.
- **REST API**: Built with **FastAPI** for high-performance service delivery.
- **Robust Preprocessing**: Custom pipeline for handling noisy web-scraped data.

## 🛠️ Tech Stack

- **Core**: Python, PyTorch, Hugging Face Transformers
- **XAI**: SHAP, LIME
- **API/Web**: FastAPI, Streamlit, Uvicorn
- **Data**: Pandas, Scikit-learn, Datasets

## 📂 Project Structure

```text
├── data/               # Dataset storage
├── notebooks/          # Exploratory Data Analysis & Model Training
├── scripts/
│   ├── preprocess.py   # Data cleaning & tokenization
│   ├── train.py        # Model fine-tuning script
│   ├── explain.py      # XAI (SHAP/LIME) implementation
│   └── baselines.py    # Traditional ML baseline comparisons
├── requirements.txt    # Project dependencies
└── README.md           # Project documentation
```

## ⚙️ Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/Mehatva/Neural-News-Verifier.git
   cd Neural-News-Verifier
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## 🚦 Usage

### 1. Training the Model
```bash
python scripts/train.py
```

### 2. Launching the Dashboard (Streamlit)
```bash
streamlit run app.py
```

### 3. Running the API (FastAPI)
```bash
uvicorn scripts.main:app --reload
```

## 🔍 Explainability in Action

The system provides local explanations for individual predictions. By highlighting linguistic patterns and suspicious metadata, it empowers users to understand the model's logic, moving away from "black-box" AI.

---

## 📄 License
Distributed under the MIT License. See `LICENSE` for more information.

## 🤝 Contributing
Contributions are welcome! Please open an issue or submit a pull request for any improvements.
