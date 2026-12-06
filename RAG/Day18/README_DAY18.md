# Day 18 — RAG Foundations: Persistent Vector Database

## Overview

Implemented the foundational Retrieval-Augmented Generation (RAG) pipeline for **RetailMind AI**, transforming fashion product catalogue data and retail policy documents into a searchable semantic knowledge base.

The system uses locally generated Hugging Face embeddings and ChromaDB for persistent vector storage, enabling natural-language retrieval across product information and store policies.

## Key Features

- **Product Data Ingestion:** Loads the Fashion Product Images Small `styles.csv` dataset.
- **Policy Document Ingestion:** Automatically processes `.md` and `.txt` files from the policies directory.
- **Document Processing:** Converts source data into LangChain Documents and generates overlapping text chunks.
- **Local Embeddings:** Uses `sentence-transformers/all-MiniLM-L6-v2` to generate normalized embeddings without external embedding API calls.
- **Vector Database:** Stores embeddings in a persistent ChromaDB collection.
- **Semantic Search:** Retrieves relevant products and policy information using natural-language queries.
- **Metadata Preservation:** Maintains source information and product identifiers for filtering and attribution.
- **Safe Reruns:** Uses deterministic chunk IDs and upsert operations to avoid duplicate records.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| Pandas | Product data processing |
| LangChain | Document processing and chunking |
| Hugging Face | Local embedding generation |
| Sentence Transformers | `all-MiniLM-L6-v2` |
| ChromaDB | Persistent vector database |
| Jupyter Notebook | Development and experimentation |

## Project Structure

```text
Day18/
│
├── data/
│   ├── styles.csv
│   └── policies/
│       ├── returns.md
│       ├── shipping.md
│       └── faq.md
│
├── vector_store/
│   └── chroma/
│
├── notebooks/
│   └── day18_rag_foundations.ipynb
│
├── src/
│   └── retailmind/
│       └── rag/
│           ├── __init__.py
│           └── ...
│
├── requirements-day18.txt
└── README.md
```

## Dataset Setup

Download the Fashion Product Images Small dataset from Kaggle.

Place the `styles.csv` file inside:

```text
data/styles.csv
```

Add retail policy and FAQ documents inside:

```text
data/policies/
```

Supported formats:
- Markdown (`.md`)
- Text (`.txt`)

## Installation

Create and activate the Conda environment:

```bash
conda create -n retailmind-rag python=3.11 -y
conda activate retailmind-rag
```

Install dependencies:

```bash
pip install -r requirements-day18.txt
```

Register the Jupyter kernel:

```bash
python -m ipykernel install --user --name retailmind-rag --display-name "Python (RetailMind RAG)"
```

## Running the Pipeline

Open:

```text
notebooks/day18_rag_foundations.ipynb
```

Execute all notebook cells sequentially.

The pipeline performs:

1. Dataset and policy document validation.
2. Product catalogue and policy ingestion.
3. Document conversion and text chunking.
4. Local embedding generation.
5. ChromaDB collection creation and indexing.
6. Persistent vector storage.
7. Semantic similarity search and retrieval.

## Reusable RAG Components

Implementation is organized under `src/retailmind/rag/`.

| Component | Functionality |
|---|---|
| `RAGConfig` | Centralized configuration |
| `build_corpus` | Combines product and policy documents |
| `load_product_documents` | Loads catalogue data |
| `load_policy_documents` | Loads policy documents |
| `chunk_documents` | Splits documents into overlapping chunks |
| `SentenceTransformerEmbedder` | Generates local embeddings |
| `ChromaVectorStore` | Manages persistent vector storage |
| `build_knowledge_base` | Builds and updates the knowledge base |
| `search_knowledge_base` | Performs semantic retrieval |

## Example Semantic Queries

```text
comfortable black running shoes
```

```text
What is the return policy?
```

```text
How long does standard shipping take?
```

```text
Show me casual blue shirts for men.
```

The retrieval system uses cosine similarity, where a lower distance indicates a closer semantic match.

## Vector Database Persistence

**Database:** ChromaDB

**Collection:** `retailmind_knowledge_base`

**Storage:** `vector_store/chroma/`

The database persists locally across notebook sessions. Deterministic chunk IDs and upsert operations support safe reruns without duplicating identical chunk IDs.

For a clean rebuild, use the `reset=True` option supported by `build_knowledge_base`.

## Day 18 Deliverables

- Persistent ChromaDB vector database.
- Fashion product catalogue ingestion.
- Retail policy and FAQ ingestion.
- Local Hugging Face embedding pipeline.
- Document chunking and metadata preservation.
- Semantic similarity search.
- Reusable RAG components for future integration.

## Next Increment

**Day 19 — Retrieval-Augmented Generation:** Connect the persistent knowledge base with an LLM to generate context-aware responses grounded in retrieved product and policy information.

---

**RetailMind AI | Building Intelligent Retail Experiences**