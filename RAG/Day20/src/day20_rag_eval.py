"""Day 20: hybrid retrieval + cross-encoder reranking. Run from Day20: python src/day20_rag_eval.py"""
import os, json
from pathlib import Path
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI

DAY20 = Path(__file__).resolve().parents[1]
ROOT = DAY20.parent
DB_PATH = ROOT / "Day18" / "vectorstore"
COLLECTION = "retailmind_knowledge_base"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
LLM_MODEL = "gemini-3.5-flash"
load_dotenv(DAY20 / ".env")
load_dotenv(ROOT / ".env")

PROMPT = ChatPromptTemplate.from_messages([
("system", """You are RetailMind, an assistant for retail staff.
Use retrieved passages as evidence. Combine relevant passages when useful.
For product searches, give close matches and state which requested attributes
are not available. For policy questions, never invent missing rules or timelines.
Give supported partial answers and clearly identify missing details.
Cite passages as [Source 1], [Source 2]. Be concise."""),
("human", "Retrieved context:\\n{context}\\n\\nQuestion: {question}\\nAnswer with source citations.")
])

def connect_store():
    if not DB_PATH.exists():
        raise FileNotFoundError(f"Day 18 vector store not found: {DB_PATH}")
    emb = HuggingFaceEmbeddings(model_name=EMBED_MODEL,
        model_kwargs={"device":"cpu"}, encode_kwargs={"normalize_embeddings":True})
    return Chroma(collection_name=COLLECTION, persist_directory=str(DB_PATH), embedding_function=emb)

def load_corpus(store):
    data = store.get(include=["documents", "metadatas"])
    docs = [Document(page_content=t, metadata=m or {}) for t,m in zip(data["documents"], data["metadatas"]) if t]
    if not docs: raise ValueError("No documents in Chroma collection. Check collection name.")
    return docs

def merge_unique(*groups):
    seen, out = set(), []
    for group in groups:
        for d in group:
            key = d.page_content
            if key not in seen: seen.add(key); out.append(d)
    return out

def hybrid_retrieve(question, store, corpus, bm25, k=8):
    vector_docs = store.similarity_search(question, k=k)
    keyword_docs = bm25.get_top_n(question.lower().split(), corpus, n=k)
    return merge_unique(vector_docs, keyword_docs)

def rerank(question, docs, cross_encoder, k=4):
    if not docs: return []
    scores = cross_encoder.predict([[question, d.page_content] for d in docs])
    return [d for _,d in sorted(zip(scores,docs), key=lambda x: float(x[0]), reverse=True)[:k]]

def make_context(docs):
    blocks=[]
    for i,d in enumerate(docs,1):
        meta=d.metadata or {}
        source=meta.get("source_file") or meta.get("source") or meta.get("source_type") or "Knowledge base"
        blocks.append(f"[Source {i}] {source}\\n{d.page_content}")
    return "\\n\\n".join(blocks) if blocks else "No relevant passages retrieved."

def main():
    if not os.getenv("GOOGLE_API_KEY"): raise EnvironmentError("Set GOOGLE_API_KEY in Day20/.env or repository-root .env")
    store=connect_store()
    corpus=load_corpus(store)
    bm25=BM25Okapi([d.page_content.lower().split() for d in corpus])
    cross=CrossEncoder(RERANK_MODEL)
    llm=ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=0)
    chain=PROMPT | llm | StrOutputParser()
    print(f"Loaded {len(corpus)} chunks from {DB_PATH}. Type exit to stop.")
    while True:
        q=input("\\nQuestion: ").strip()
        if q.lower() in ("exit","quit"): break
        if not q: continue
        docs=rerank(q, hybrid_retrieve(q,store,corpus,bm25), cross)
        print("\\nAnswer:\\n", chain.invoke({"question":q,"context":make_context(docs)}))
        print("\\nSupporting passages:")
        for i,d in enumerate(docs,1): print(f"\\n[Source {i}] {d.metadata}\\n{d.page_content}")

if __name__ == "__main__": main()
