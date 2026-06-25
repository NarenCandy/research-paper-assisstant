# Research Paper Assistant 🔍

A fully local, free-stack RAG (Retrieval-Augmented Generation) pipeline that searches and answers questions over 200 ArXiv research papers.

Built as a learning project inspired by the [Oracle AI Developer Hub - Information Retrieval to RAG Workshop](https://github.com/oracle-devrel/oracle-ai-developer-hub/tree/main/workshops/information_retrieval_to_RAG), reimplemented using open-source and free alternatives.

---

## What It Does

Ask a natural language question. The system retrieves the most relevant research papers and generates a cited, grounded answer using an LLM.

```
User: "What do we know about gravitational wave backgrounds?"
       ↓
RRF Hybrid Search (Vector + BM25)
       ↓
Top 5 relevant papers retrieved
       ↓
Groq LLM generates cited answer
       ↓
"According to [1], the gravitational wave background from..."
```

---

## Tech Stack

| Component | Tool | Purpose |
|---|---|---|
| Dataset | HuggingFace `nick007x/arxiv-papers` | 200 ArXiv papers |
| Embeddings | `nomic-ai/nomic-embed-text-v1.5` | Semantic vector generation |
| Vector Store | ChromaDB | Fast HNSW similarity search |
| Keyword Search | BM25 (rank_bm25) | Exact term matching |
| Hybrid Fusion | RRF (Reciprocal Rank Fusion) | Combines vector + keyword results |
| LLM | Groq API (llama-3.1-8b-instant) | Answer generation |

---

## Retrieval Strategies

**Vector Search** - Finds papers by semantic meaning using cosine similarity. "AI" and "machine learning" are close in vector space so both get retrieved even if exact words differ.

**BM25 Keyword Search** - Finds papers containing exact query terms. Fast and precise for specific terminology.

**RRF Hybrid Search** - Combines both ranked lists using the formula `1/(60 + rank)`. Papers scoring well in both strategies get promoted. Best overall retrieval quality.

---

## Project Structure

```
research-paper-assistant/
├── research_assistant.py   # Main pipeline
├── .env                    # API keys (not pushed to GitHub)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Setup

**1. Clone the repo**
```bash
git clone https://github.com/YOURUSERNAME/research-paper-assistant.git
cd research-paper-assistant
```

**2. Create virtual environment**
```bash
python -m venv venv
venv\Scripts\activate  # Windows
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Set up environment variables**

Create a `.env` file:
```
GROQ_API_KEY=your_groq_api_key_here
```

Get a free Groq API key at [groq.com](https://groq.com)

**5. Run**
```bash
python research_assistant.py
```

First run downloads the embedding model and generates embeddings (~3 mins). Every run after that loads from disk instantly.

---

## How RAG Works

Traditional LLMs answer from training data alone which can be outdated or wrong. RAG fixes this by:

1. Converting the user query into a vector
2. Finding the most semantically similar documents
3. Sending those documents as context to the LLM
4. LLM generates an answer grounded in real retrieved data with citations

The LLM cannot hallucinate because it is instructed to use only the provided papers.

---

## Key Concepts Learned

- **Embeddings** - Dense vector representations of text that capture semantic meaning
- **HNSW Index** - Hierarchical Navigable Small World graph for O(log n) similarity search
- **Asymmetric Embedding** - Using `search_document:` prefix for papers and `search_query:` prefix for queries improves retrieval quality
- **BM25** - Probabilistic keyword ranking that accounts for term frequency and document length
- **RRF** - Rank fusion technique that combines multiple retrieval signals without tuning weights
- **RAG Pipeline** - Retrieve then generate pattern that grounds LLM answers in real data

---

## Credits

This project is inspired by and built upon the concepts from the **Oracle AI Developer Hub**:

> [oracle-devrel/oracle-ai-developer-hub](https://github.com/oracle-devrel/oracle-ai-developer-hub)  
> Information Retrieval to RAG Workshop by the Oracle AI Developer Experience team.

The original workshop uses Oracle AI Database, OCI GenAI, and Oracle Vector Store. This implementation replaces those with free and open source alternatives (ChromaDB, BM25, Groq) to make the concepts accessible without enterprise infrastructure.

---

## Author

**Naren**  
MCA Graduate 
Targeting: AI Agent Developer / Prompt Engineer

[LinkedIn](https://www.linkedin.com/in/naren-m-s-570677248/) | [GitHub](https://github.com/NarenCandy)

---

## Next Steps

- [ ] Add agent loop with tool use (From RAG to Agents workshop)
- [ ] Add session memory for multi-turn conversations
- [ ] Build a simple chat UI
- [ ] Expand to larger dataset