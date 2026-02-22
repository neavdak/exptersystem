"""
app.py — Offline Expert System: Streamlit Dashboard
=====================================================
Split-panel UI:  Left = Raw Data Preview  |  Right = Live Flowchart

Run with:
    streamlit run app.py
"""

import streamlit as st
import tempfile
import os
import time
from pathlib import Path

from engine import run_pipeline, CONFIG, render_to_png

# ─────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Offline Expert System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .stApp { background-color: #0e1117; }
    .panel-header {
        background: linear-gradient(135deg, #1e3a5f, #0d2137);
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 16px;
        border-left: 4px solid #4a90d9;
    }
    .panel-header h3 { color: #e0f0ff; margin: 0; font-size: 1rem; }
    .badge-online  { color: #4caf50; font-weight: bold; }
    .badge-offline { color: #f44336; font-weight: bold; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("🧠 Expert System")
    st.caption("100% Offline · No Cloud APIs")
    st.divider()

    st.subheader("⚙️ Model Configuration")

    selected_model = st.selectbox(
        "Local LLM Model",
        options=["llama3:8b", "mistral:7b", "phi3:mini", "llama3:70b"],
        index=0,
        help="Must be pulled via: ollama pull <model-name>",
    )
    CONFIG["model"] = selected_model

    temperature = st.slider("Temperature", 0.0, 1.0, 0.1, 0.05,
                            help="Lower = more deterministic diagrams")
    CONFIG["temperature"] = temperature

    top_k = st.slider("RAG Top-K Chunks", 1, 10, 5,
                      help="How many document chunks feed the LLM")
    CONFIG["top_k"] = top_k

    st.divider()
    st.subheader("🔌 Ollama Status")
    try:
        import ollama as _ollama
        models = _ollama.list()
        # ollama >= 0.2 returns a ListResponse object with .models (list of Model objects)
        # older versions returned a plain dict
        if hasattr(models, "models"):
            pulled = [m.model for m in models.models]
        else:
            pulled = [m["name"] for m in models.get("models", [])]
        st.markdown('<span class="badge-online">● CONNECTED</span>', unsafe_allow_html=True)
        st.caption(f"Models: {', '.join(pulled) if pulled else 'None pulled yet'}")
    except Exception as e:
        st.markdown('<span class="badge-offline">● OLLAMA NOT RUNNING</span>', unsafe_allow_html=True)
        st.caption(f"Error: {e}")

    st.divider()
    st.caption("v1.0 · Offline Expert System")
    st.caption("Data never leaves your machine.")


# ─────────────────────────────────────────────────────────────
# MAIN — Two-column split panel
# ─────────────────────────────────────────────────────────────

st.markdown("## 🧠 Offline Expert System — Live Flowchart Generator")
st.markdown("Upload a local data file → AI parses the logic → Live flowchart renders in real-time.")
st.divider()

col_left, col_right = st.columns([1, 1], gap="large")

# ── LEFT PANEL ────────────────────────────────────────────────
with col_left:
    st.markdown(
        '<div class="panel-header"><h3>📂 Data Input — Raw Knowledge File</h3></div>',
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader(
        "Upload your knowledge file",
        type=["csv", "json", "txt", "md", "pdf"],
        help="CSV · JSON · TXT · Markdown",
    )

    query = st.text_area(
        "Analysis Query",
        value="Extract all decision logic, conditional paths, and generate a complete Mermaid flowchart.",
        height=80,
        help="Tell the AI what to focus on",
    )

    analyze_btn = st.button(
        "⚡ Analyze & Generate Flowchart",
        type="primary",
        use_container_width=True,
        disabled=(uploaded_file is None),
    )

    if uploaded_file:
        st.markdown("#### 👁️ Raw Data Preview")
        file_suffix = Path(uploaded_file.name).suffix.lower()
        raw_content = uploaded_file.read()

        if file_suffix == ".pdf":
            st.info(f"📄 PDF loaded: **{uploaded_file.name}** ({len(raw_content):,} bytes)")
            st.caption("PDF text will be extracted automatically during analysis.")
        elif file_suffix == ".csv":
            import pandas as pd
            import io
            df = pd.read_csv(io.BytesIO(raw_content))
            st.dataframe(df, use_container_width=True, height=300)
            st.caption(f"Shape: {df.shape[0]} rows × {df.shape[1]} columns")
        else:
            text_preview = raw_content.decode("utf-8", errors="replace")
            st.text_area(
                "File Content",
                value=text_preview[:3000] + ("\n...[truncated]" if len(text_preview) > 3000 else ""),
                height=300,
                disabled=True,
            )
            st.caption(f"Size: {len(text_preview):,} characters")

        uploaded_file.seek(0)


# ── RIGHT PANEL ───────────────────────────────────────────────
with col_right:
    st.markdown(
        '<div class="panel-header"><h3>🔀 Live Flowchart — AI-Generated Visualization</h3></div>',
        unsafe_allow_html=True,
    )

    if "diagram_code" not in st.session_state:
        st.session_state.diagram_code = None
        st.session_state.diagram_type = None

    # ── TRIGGER ANALYSIS ────────────────────────────────────
    if analyze_btn and uploaded_file:
        with tempfile.NamedTemporaryFile(
            delete=False, suffix=Path(uploaded_file.name).suffix
        ) as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name

        progress_container = st.empty()
        with progress_container.container():
            progress_bar = st.progress(0, text="Starting pipeline...")
            status_text = st.empty()
            steps = [
                ("📂 Loading data file...", 0.15),
                ("✂️  Chunking document...", 0.30),
                ("🔢 Building vector index...", 0.50),
                ("🔍 Retrieving context (RAG)...", 0.65),
                ("🤖 Running LLM inference...", 0.85),
            ]
            try:
                for msg, pct in steps:
                    progress_bar.progress(pct, text=msg)
                    status_text.info(msg)
                    time.sleep(0.25)

                result = run_pipeline(file_path=tmp_path, query=query)

                progress_bar.progress(1.0, text="✅ Complete!")
                status_text.success("✅ Flowchart generated!")
                time.sleep(0.5)

                st.session_state.diagram_code = result["diagram_code"]
                st.session_state.diagram_type = result["diagram_type"]
                st.session_state.llm_raw = result["llm_raw_output"]
                st.session_state.is_valid = result["is_valid"]

                # Auto-render PNG
                if result["diagram_type"] == "mermaid":
                    progress_bar.progress(0.97, text="🖼️ Rendering PNG image...")
                    png_path = tmp_path + "_flowchart.png"
                    rendered = render_to_png(result["diagram_code"], png_path)
                    if rendered and Path(rendered).exists():
                        st.session_state.png_bytes = Path(rendered).read_bytes()
                        Path(rendered).unlink(missing_ok=True)
                    else:
                        st.session_state.png_bytes = None

            except Exception as e:
                status_text.error(f"❌ Error: {str(e)}")
                st.exception(e)
            finally:
                os.unlink(tmp_path)
                progress_container.empty()

    # ── RENDER DIAGRAM ───────────────────────────────────────
    if st.session_state.diagram_code:
        diagram_code = st.session_state.diagram_code
        diagram_type = st.session_state.diagram_type

        if not st.session_state.get("is_valid", True):
            st.warning("⚠️ Diagram may have syntax issues. Showing best-effort output.")

        if diagram_type == "mermaid":
            # If PNG is available, show it as the primary visual
            png_bytes = st.session_state.get("png_bytes")
            if png_bytes:
                st.image(png_bytes, caption="AI-Generated Flowchart", use_container_width=True)
            else:
                # Fallback: render Mermaid inline
                try:
                    from streamlit_mermaid import st_mermaid
                    st_mermaid(diagram_code, height=500)
                except ImportError:
                    mermaid_html = f"""
                    <div class="mermaid">{diagram_code}</div>
                    <script src="https://cdn.jsdelivr.net/npm/mermaid/dist/mermaid.min.js"></script>
                    <script>mermaid.initialize({{startOnLoad:true, theme:'dark'}});</script>
                    """
                    st.components.v1.html(mermaid_html, height=500, scrolling=True)

        elif diagram_type == "graphviz":
            try:
                st.graphviz_chart(diagram_code)
            except Exception as e:
                st.error(f"Graphviz error: {e}")
                st.code(diagram_code, language="dot")
        else:
            st.code(diagram_code, language="text")

        st.divider()
        c1, c2, c3 = st.columns(3)
        with c1:
            # PNG download (primary)
            png_bytes = st.session_state.get("png_bytes")
            if png_bytes:
                st.download_button(
                    "🖼️ Download PNG",
                    data=png_bytes,
                    file_name="flowchart.png",
                    mime="image/png",
                    use_container_width=True,
                    type="primary",
                )
            else:
                st.download_button(
                    "⬇️ Download .mmd",
                    data=diagram_code,
                    file_name="flowchart.mmd",
                    mime="text/plain",
                    use_container_width=True,
                )
        with c2:
            if st.button("🔄 Regenerate", use_container_width=True):
                st.session_state.diagram_code = None
                st.rerun()
        with c3:
            if st.button("📋 Copy Code", use_container_width=True):
                st.toast("Copy the code from the expander below ↓")

        with st.expander("🔍 View Raw Mermaid Code"):
            st.code(diagram_code, language="mermaid")

        if st.checkbox("Show full LLM output (debug)"):
            with st.expander("🤖 LLM Raw Response"):
                st.text(st.session_state.get("llm_raw", "N/A"))

    else:
        st.markdown("""
        <div style="
            display:flex; flex-direction:column; align-items:center;
            justify-content:center; height:420px;
            border:2px dashed #2a3a5a; border-radius:12px;
            color:#4a6a8a; text-align:center; padding:32px;">
            <div style="font-size:4rem;">🔀</div>
            <div style="font-size:1.2rem; margin-top:16px;">Flowchart will appear here</div>
            <div style="font-size:0.85rem; margin-top:8px; color:#3a5a7a;">
                Upload a data file and click Analyze to begin
            </div>
        </div>
        """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────
st.divider()
st.markdown(
    "<center><small>🔒 100% Offline · All processing on your machine · No data transmitted</small></center>",
    unsafe_allow_html=True,
)
