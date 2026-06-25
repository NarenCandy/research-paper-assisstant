import os
import numpy as np
from datasets import load_dataset
import pandas as pd
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
import chromadb
from rank_bm25 import BM25Okapi
from groq import Groq

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
print(os.environ.get("GROQ_API_KEY"))
NUM_PAPERS = 200

# ── Part 1: Load papers ──────────────────────────────
print("Loading papers from HuggingFace...")
ds_stream = load_dataset("nick007x/arxiv-papers", split="train", streaming=True)

sampled = []
for i, item in enumerate(ds_stream):
    if i >= NUM_PAPERS:
        break
    title = item.get("title", "").strip()
    abstract = item.get("abstract", "").strip()
    authors = item.get("authors", [])
    if isinstance(authors, str):
        authors = [a.strip() for a in authors.split(",") if a.strip()]
    elif isinstance(authors, list):
        authors = [str(a).strip() for a in authors if str(a).strip()]
    else:
        authors = []
    sampled.append({
        "id": item.get("id", f"arxiv_{i}"),
        "arxiv_id": item.get("arxiv_id", f"unknown_{i}"),
        "title": title,
        "abstract": abstract,
        "authors": authors,
        "text": f"{title} — {abstract}"
    })

df = pd.DataFrame(sampled)
print(f"Loaded {len(df)} papers successfully!")

# ── Part 2: Embeddings ───────────────────────────────
embedding_model = SentenceTransformer("nomic-ai/nomic-embed-text-v1.5", trust_remote_code=True)

if os.path.exists("embeddings.npy"):
    print("Loading embeddings from disk (skipping generation)...")
    embeddings = np.load("embeddings.npy")
else:
    print("Generating embeddings for first time, please wait...")
    texts = df["text"].tolist()
    embeddings = embedding_model.encode(texts, show_progress_bar=True, normalize_embeddings=True)
    np.save("embeddings.npy", embeddings)
    print("Embeddings saved to disk!")

print(f"Embeddings shape: {embeddings.shape}")
print("Done!")


# ── Part 3: Store in ChromaDB ────────────────────────
print("Setting up ChromaDB...")
chroma_client = chromadb.PersistentClient(path="./chroma_db")

try:
    collection = chroma_client.get_collection("arxiv_papers")
    print(f"Loaded existing collection with {collection.count()} papers")
except:
    collection = chroma_client.create_collection(name="arxiv_papers", metadata={
        "hnsw:space": "cosine"

    })
    print("Created new collection")

if collection.count() == 0:
    #add data to collection
    print("Adding papers to ChromaDB...")
    ids = df["arxiv_id"].tolist()  # Unique IDs
    documents = df["text"].tolist()  # Full text for context
    metadatas = []
    for _, row in df.iterrows():
        metadatas.append({
            "title": row["title"],
            "abstract": row["abstract"],
            "authors": ", ".join(row["authors"])  # List → String
        })
    collection.add(ids=ids, embeddings=embeddings.tolist(), documents=documents, metadatas=metadatas)
    print(f"Added {collection.count()} papers successfully!")

else:
    print(f"Collection already has {collection.count()} papers , skipping insertion...")

# ── Part 4: BM25 Index ───────────────────────────────
tokenized_corpus = [doc.lower().split() for doc in df["text"].tolist()]
bm25 = BM25Okapi(tokenized_corpus)
print("BM25 index built!")

def vector_search(query, top_k=5):
    query_embedding = embedding_model.encode(
        [f"search_query: {query}"],
        normalize_embeddings=True
    )[0]
    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=top_k,
        include=["metadatas", "documents", "distances"]
    )
    return [
        {
            "title": m["title"],
            "abstract": m["abstract"],
            "score": round(1 - d, 4)
        }
        for m, d in zip(
            results["metadatas"][0],
            results["distances"][0]
        )
    ]

def keyword_search(query, top_k=5):
    tokenized_query = query.lower().split()
    scores = bm25.get_scores(tokenized_query)
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [
        {
            "title": df.iloc[idx]["title"],
            "abstract": df.iloc[idx]["abstract"],
            "score": round(float(scores[idx]), 4)
        }
        for idx in top_indices
    ]

def rrf_search(query, top_k=5):
    vector_results = vector_search(query, top_k=10)
    keyword_results = keyword_search(query, top_k=10)
    
    rrf_scores = {}
    rrf_abstracts = {}
    
    for rank, r in enumerate(vector_results):
        title = r["title"]
        rrf_scores[title] = rrf_scores.get(title, 0) + 1/(60 + rank)
        rrf_abstracts[title] = r["abstract"]
    
    for rank, r in enumerate(keyword_results):
        title = r["title"]
        rrf_scores[title] = rrf_scores.get(title, 0) + 1/(60 + rank)
        rrf_abstracts[title] = r["abstract"]
    
    sorted_results = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    
    return [
        {
            "title": title,
            "abstract": rrf_abstracts[title],
            "score": round(score, 4)
        }
        for title, score in sorted_results[:top_k]
    ]

# Quick test
#results = rrf_search("gravitational wave background")
#for i, r in enumerate(results):
 #   print(f"{i+1}. {r['title'][:60]}... | Score: {r['score']}")



groq_client = Groq(api_key=GROQ_API_KEY)


def rag_pipeline(user_query, top_k=5):
    print(f"\nQuestion: {user_query}")
    print("Retrieving relevant papers...")
    results=rrf_search(user_query, top_k=top_k)
    context=""
    for i,r in enumerate(results):
        context+=f"[{i+1}] {r['title']}\n{r['abstract']}\n\n"

    prompt = f"""You are a research paper assistant. 
                Answer the user's question using ONLY the research papers provided below.
                Cite papers using [1], [2] etc.
                If the papers don't contain relevant information, say so honestly.
                **Try to synthesize information from multiple papers when possible.**

                Research Papers:
                {context}

                User Question: {user_query}

                Answer:"""
    response = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{
            "role":"user",
            "content":prompt
        }]
    )
    answer = response.choices[0].message.content
    print("\nAnswer:")
    print(answer)
    return answer



# Test it
rag_pipeline("What do we know about gravitational wave backgrounds?")