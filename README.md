# RAG Framework for Hallucination Detection and Trust-Based Response Verification

A research project implementing an enhanced Retrieval-Augmented Generation (RAG) system with hallucination detection and trust-aware response verification.

---

## Abstract

This project proposes an enhanced RAG framework that integrates document ingestion, semantic retrieval, LLM-based response generation, and a novel trust scoring mechanism using NLI-based entailment checking and semantic similarity. Low-confidence responses are automatically corrected through a re-generation loop.

---

## Project Structure

```
rag-hallucination-detection/
├── data/                   # Sample documents
├── src/
│   ├── ingestion.py        # Document loading & chunking
│   ├── embeddings.py       # Embedding generation + FAISS vectorstore
│   ├── retrieval.py        # Semantic retrieval
│   ├── generation.py       # LLM response generation
│   ├── hallucination.py    # Hallucination detection + trust scoring
│   ├── correction.py       # Response correction mechanism
│   └── pipeline.py         # End-to-end orchestration
├── app.py                  # Streamlit UI
├── requirements.txt
├── .env.example
└── README.md
```

---

## Setup

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/rag-hallucination-detection.git
cd rag-hallucination-detection
```

### 2. Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Set your API key
```bash
cp .env.example .env
# Edit .env and add your OpenAI API key
```

---

## Running the App

```bash
streamlit run app.py
```

Then open http://localhost:8501 in your browser.

---

## Trust Score Formula

```
Trust Score = 0.6 × Entailment Score + 0.4 × Semantic Similarity
```

- **Entailment Score**: Fraction of response sentences entailed by the retrieved context (DeBERTa NLI model)
- **Semantic Similarity**: Cosine similarity between response and context embeddings
- **Threshold**: Default 0.55 — responses below this are flagged and corrected

---

## Tech Stack

| Component | Tool |
|---|---|
| Document loading | LangChain loaders |
| Chunking | RecursiveCharacterTextSplitter |
| Embeddings | sentence-transformers/all-MiniLM-L6-v2 |
| Vector DB | FAISS |
| LLM | OpenAI GPT-3.5/4 |
| NLI Model | cross-encoder/nli-deberta-v3-small |
| UI | Streamlit |

---

## License

MIT
