"""
engine.py — Offline Expert System: Core Inference Engine
=========================================================
Handles: Data ingestion → Chunking → Embedding → RAG → LLM Inference → Mermaid extraction

Requirements:
    pip install -r requirements.txt

Usage (standalone test):
    python engine.py --file data/sample.csv --query "Show the decision process"
"""

import re
import json
import argparse
import pandas as pd
from pypdf import PdfReader
from pathlib import Path
from typing import Optional

# LangChain components
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# Ollama Python client
import ollama


# ─────────────────────────────────────────────────────────────
# CONFIGURATION — Tune these for your hardware
# ─────────────────────────────────────────────────────────────

CONFIG = {
    "model": "llama3:8b",           # Change to "mistral:7b" or "phi3:mini" for lower RAM
    "temperature": 0.1,             # Low = deterministic diagrams
    "max_tokens": 2048,             # Increase for large flowcharts
    "chunk_size": 500,              # Characters per chunk
    "chunk_overlap": 50,            # Overlap prevents context loss
    "top_k": 5,                     # Number of relevant chunks to retrieve
    "embedding_model": "all-MiniLM-L6-v2",  # 90 MB local embedding model
    "chroma_persist_dir": "./chroma_db",     # Where vector DB lives on disk
}

# ─────────────────────────────────────────────────────────────
# STEP 1: DATA LOADER
# Supports CSV, JSON, and plain TXT files
# ─────────────────────────────────────────────────────────────

def load_data(file_path: str) -> str:
    """
    Load a local data file and return its content as a single string.
    Supports: .csv, .json, .txt, .md
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {file_path}")

    suffix = path.suffix.lower()

    if suffix == ".pdf":
        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
        text = f"Document: {path.name}\nTotal pages: {len(pages)}\n\n"
        text += "\n\n".join(pages)
        print(f"  [Loader] Extracted {len(pages)} pages from PDF.")
        return text

    if suffix == ".csv":
        df = pd.read_csv(path)
        text = f"Dataset: {path.name}\nColumns: {', '.join(df.columns.tolist())}\n\n"
        text += df.to_string(index=False)
        return text

    elif suffix == ".json":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return json.dumps(data, indent=2)

    elif suffix in (".txt", ".md"):
        with open(path, "r", encoding="utf-8") as f:
            return f.read()

    else:
        raise ValueError(f"Unsupported file type: {suffix}. Use .csv, .json, or .txt")


# ─────────────────────────────────────────────────────────────
# STEP 2: CHUNKER
# ─────────────────────────────────────────────────────────────

def chunk_text(text: str) -> list[str]:
    """Split document text into overlapping chunks for embedding."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CONFIG["chunk_size"],
        chunk_overlap=CONFIG["chunk_overlap"],
        separators=["\n\n", "\n", ".", ",", " "],
    )
    chunks = splitter.split_text(text)
    print(f"  [Chunker] Created {len(chunks)} chunks from document.")
    return chunks


# ─────────────────────────────────────────────────────────────
# STEP 3 & 4: EMBEDDER + VECTOR STORE
# ─────────────────────────────────────────────────────────────

def build_vector_store(chunks: list[str], collection_name: str = "expert_kb") -> Chroma:
    """
    Embed text chunks using a local model and index them in ChromaDB.
    ChromaDB runs in-process; data persists to ./chroma_db/
    """
    print(f"  [Embedder] Loading local embedding model: {CONFIG['embedding_model']}")
    embeddings = HuggingFaceEmbeddings(
        model_name=CONFIG["embedding_model"],
        model_kwargs={"device": "cpu"},   # CPU embedding (Ollama handles GPU for LLM)
    )

    print(f"  [VectorDB] Building ChromaDB index with {len(chunks)} chunks...")
    vector_store = Chroma.from_texts(
        texts=chunks,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory=CONFIG["chroma_persist_dir"],
    )
    print("  [VectorDB] Index ready.")
    return vector_store


# ─────────────────────────────────────────────────────────────
# STEP 5 & 6: RAG RETRIEVAL
# ─────────────────────────────────────────────────────────────

def retrieve_context(vector_store: Chroma, query: str) -> str:
    """Retrieve top-k most relevant chunks from the vector store."""
    docs = vector_store.similarity_search(query, k=CONFIG["top_k"])
    context_parts = [doc.page_content for doc in docs]
    context = "\n\n---\n\n".join(context_parts)
    print(f"  [RAG] Retrieved {len(docs)} relevant chunks for query.")
    return context


# ─────────────────────────────────────────────────────────────
# STEP 7: PROMPT BUILDER — The If-Then Extractor
# ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a flowchart architect analyzing domain-specific data.

Your task:
1. Carefully read the provided Data Context.
2. Extract ALL decision points, conditional paths, IF-THEN-ELSE logic, and sequential steps.
3. Represent this as a valid Mermaid.js flowchart (flowchart TD or flowchart LR).
4. Output ONLY the Mermaid code block — no explanations, no text outside the code block.
5. Use concise node labels (max 6 words per node).
6. Use these Mermaid elements correctly:
   - [Process Step] for actions
   - {{Decision?}} for yes/no branches
   - ([Start/End]) for terminals
   - --> for flow arrows
   - -->|Yes| and -->|No| for branching

Data Context:
{context}
"""

def build_prompt(context: str, query: str) -> list[dict]:
    """Build the message list for the Ollama chat API."""
    system_msg = SYSTEM_PROMPT.format(context=context)
    user_msg = f"User Request: {query}\n\nGenerate the Mermaid flowchart now."
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]


# ─────────────────────────────────────────────────────────────
# STEP 8: LLM INFERENCE — Calls local Ollama
# ─────────────────────────────────────────────────────────────

def run_inference(messages: list[dict]) -> str:
    """Blocking inference — returns a plain string. Used by CLI and run_pipeline."""
    print(f"  [LLM] Calling {CONFIG['model']} via Ollama...")
    response = ollama.chat(
        model=CONFIG["model"],
        messages=messages,
        options={
            "temperature": CONFIG["temperature"],
            "num_predict": CONFIG["max_tokens"],
        },
    )
    return response["message"]["content"]


def run_inference_streaming(messages: list[dict]):
    """Generator — yields tokens for Streamlit st.write_stream."""
    print(f"  [LLM] Streaming {CONFIG['model']} via Ollama...")
    for chunk in ollama.chat(
        model=CONFIG["model"],
        messages=messages,
        stream=True,
        options={
            "temperature": CONFIG["temperature"],
            "num_predict": CONFIG["max_tokens"],
        },
    ):
        yield chunk["message"]["content"]


# ─────────────────────────────────────────────────────────────
# STEP 9: MERMAID EXTRACTOR
# ─────────────────────────────────────────────────────────────

MERMAID_PATTERN = re.compile(r"```mermaid\s*(.*?)```", re.DOTALL | re.IGNORECASE)
GRAPHVIZ_PATTERN = re.compile(r"```(?:dot|graphviz)\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_diagram_code(llm_output: str) -> tuple[str, str]:
    """
    Extract diagram code from LLM response.
    Returns: (diagram_type, diagram_code)
    """
    mermaid_match = MERMAID_PATTERN.search(llm_output)
    if mermaid_match:
        return "mermaid", mermaid_match.group(1).strip()

    graphviz_match = GRAPHVIZ_PATTERN.search(llm_output)
    if graphviz_match:
        return "graphviz", graphviz_match.group(1).strip()

    # Fallback: raw mermaid without code fences
    if llm_output.strip().startswith(("flowchart", "graph", "sequenceDiagram")):
        return "mermaid", llm_output.strip()

    print("  [Warning] Could not extract diagram code. Returning raw output.")
    return "unknown", llm_output.strip()


def validate_mermaid(code: str) -> bool:
    """Basic structural validation for Mermaid flowchart code."""
    required_keywords = ["flowchart", "graph", "-->"]
    return any(kw in code for kw in required_keywords)


# ─────────────────────────────────────────────────────────────
# MASTER PIPELINE — Orchestrates all steps end-to-end
# ─────────────────────────────────────────────────────────────

def run_pipeline(
    file_path: str,
    query: str = "Extract all decision logic and generate a complete flowchart.",
    stream: bool = False,
) -> dict:
    """
    Full end-to-end pipeline: File → Chunks → Embeddings → RAG → LLM → Mermaid Code

    Returns:
        {
            "raw_data": str,
            "diagram_type": str,
            "diagram_code": str,
            "llm_raw_output": str,
            "is_valid": bool,
        }
    """
    print("\n" + "="*60)
    print("  OFFLINE EXPERT SYSTEM — INFERENCE PIPELINE")
    print("="*60)

    print("\n[1/5] Loading data file...")
    raw_data = load_data(file_path)
    print(f"  Loaded {len(raw_data):,} characters.")

    print("\n[2/5] Chunking and indexing...")
    chunks = chunk_text(raw_data)
    vector_store = build_vector_store(chunks)

    print("\n[3/5] Retrieving relevant context (RAG)...")
    context = retrieve_context(vector_store, query)

    print("\n[4/5] Building inference prompt...")
    messages = build_prompt(context, query)

    print("\n[5/5] Running local LLM inference...")
    llm_output = run_inference(messages)

    print("\n[Done] Extracting diagram code...")
    diagram_type, diagram_code = extract_diagram_code(llm_output)
    is_valid = validate_mermaid(diagram_code) if diagram_type == "mermaid" else True

    print(f"  Diagram type : {diagram_type}")
    print(f"  Valid        : {is_valid}")
    print(f"  Code length  : {len(diagram_code)} chars")
    print("="*60 + "\n")

    return {
        "raw_data": raw_data,
        "diagram_type": diagram_type,
        "diagram_code": diagram_code,
        "llm_raw_output": llm_output,
        "is_valid": is_valid,
    }


def render_to_png(mermaid_code: str, output_path: str = "flowchart.png") -> str | None:
    """
    Render Mermaid flowchart code to a PNG image using matplotlib + networkx.
    Pure Python — no browser, no mmdc, fully offline.

    Returns the output PNG path on success, or None on failure.
    """
    import matplotlib
    import matplotlib.pyplot as plt
    plt.switch_backend("Agg")   # works even after pyplot is already imported
    import networkx as nx

    try:
        # ── 1. Clean up code fences ──────────────────────────────
        code = mermaid_code.strip()
        code = re.sub(r"^```[a-z]*\n?", "", code, flags=re.IGNORECASE)
        code = re.sub(r"```$", "", code).strip()

        # ── 2. Parse edges from Mermaid arrow syntax ─────────────
        # Handles: A --> B  |  A --> |label| B  |  A-->|label|B
        edge_pattern = re.compile(
            r"(.+?)\s*-->\s*(?:\|([^|]*)\|)?\s*(.+)"
        )
        lines = code.splitlines()
        edges = []
        for line in lines:
            line = line.strip()
            if "-->" not in line:
                continue
            m = edge_pattern.search(line)
            if m:
                src   = re.sub(r"\|[^|]*\|", "", m.group(1)).strip().strip("[](){} ")
                label = (m.group(2) or "").strip()
                dst   = re.sub(r"\|[^|]*\|", "", m.group(3)).strip().strip("[](){} ")
                if src and dst and src != dst:
                    edges.append((src, dst, label))

        if not edges:
            print("  [PNG] No edges found to render.")
            return None

        # ── 3. Build directed graph ───────────────────────────────
        G = nx.DiGraph()
        edge_labels = {}
        for src, dst, label in edges:
            G.add_edge(src, dst)
            if label:
                edge_labels[(src, dst)] = label

        # ── 4. Layout ─────────────────────────────────────────────
        try:
            pos = nx.nx_agraph.graphviz_layout(G, prog="dot")
        except Exception:
            pos = nx.spring_layout(G, seed=42, k=3.5)

        # ── 5. Draw ───────────────────────────────────────────────
        n = len(G.nodes)
        fig_w = max(14, n * 2)
        fig_h = max(8, n * 1.2)
        fig, ax = plt.subplots(figsize=(fig_w, fig_h))
        fig.patch.set_facecolor("#0e1117")
        ax.set_facecolor("#0e1117")

        node_colors = []
        for node in G.nodes:
            nl = node.lower()
            if nl in ("start", "begin"):
                node_colors.append("#2ecc71")
            elif nl in ("end", "stop", "finish"):
                node_colors.append("#e74c3c")
            elif "?" in node or "check" in nl or "valid" in nl:
                node_colors.append("#f39c12")
            else:
                node_colors.append("#3498db")

        nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors,
                               node_size=3000, node_shape="o", alpha=0.92)
        nx.draw_networkx_labels(G, pos, ax=ax, font_color="white",
                                font_size=9, font_weight="bold")
        nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#7f8c8d",
                               arrows=True, arrowsize=25, arrowstyle="-|>",
                               connectionstyle="arc3,rad=0.08", width=2,
                               min_source_margin=25, min_target_margin=25)
        if edge_labels:
            nx.draw_networkx_edge_labels(
                G, pos, edge_labels=edge_labels, ax=ax,
                font_color="#ecf0f1", font_size=8,
                bbox=dict(boxstyle="round,pad=0.2", fc="#1a1a2e", ec="none", alpha=0.7),
            )

        ax.axis("off")
        plt.title("AI-Generated Flowchart", color="white", fontsize=14, pad=16)
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight",
                    facecolor="#0e1117", edgecolor="none")
        plt.close(fig)
        print(f"  [PNG] Saved: {output_path}")
        return output_path

    except Exception as e:
        import traceback
        print(f"  [PNG] Render failed: {e}\n{traceback.format_exc()}")
        return None




# ─────────────────────────────────────────────────────────────
# CLI ENTRY POINT
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Offline Expert System Engine")
    parser.add_argument("--file", required=True, help="Path to data file (CSV/JSON/TXT/PDF)")
    parser.add_argument(
        "--query",
        default="Extract all decision logic and generate a complete Mermaid flowchart.",
        help="Natural language query / instruction",
    )
    parser.add_argument("--model", default=None, help=f"Override model (default: {CONFIG['model']})")
    args = parser.parse_args()

    if args.model:
        CONFIG["model"] = args.model

    result = run_pipeline(file_path=args.file, query=args.query)

    print("\n── EXTRACTED DIAGRAM CODE ──")
    print(result["diagram_code"])

    stem = Path(args.file).stem

    # Save raw .mmd file
    mmd_path = stem + "_flowchart.mmd"
    with open(mmd_path, "w", encoding="utf-8") as f:
        f.write(result["diagram_code"])
    print(f"\n✅ Mermaid code saved → {mmd_path}")

    # Render to PNG automatically
    if result["diagram_type"] == "mermaid":
        png_path = stem + "_flowchart.png"
        out = render_to_png(result["diagram_code"], png_path)
        if out:
            print(f"🖼️  PNG image saved  → {out}")
            # Open the image with default viewer on Windows
            import os
            os.startfile(os.path.abspath(out))
        else:
            print("⚠️  PNG rendering failed — check mmdc is installed.")
