"""
app.py — Query Interface: Streamlit UI + CLI fallback
------------------------------------------------------
FIXED VERSION: resolves blank screen, import guard issues, and Streamlit detection.

Run Streamlit UI:  streamlit run app.py
Run CLI mode:      python app.py --cli --query "person near entrance"
"""

import os
import sys
import json
import time
import logging
import argparse
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# ─── Detect Streamlit environment reliably ────────────────────────────────────
def _is_streamlit() -> bool:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        return get_script_run_ctx() is not None
    except Exception:
        return False

# ─── CLI mode ─────────────────────────────────────────────────────────────────
def run_cli(
    query: str,
    index_dir: str = "index",
    top_k: int = 10,
    start_time: Optional[str] = None,
    end_time: Optional[str] = None,
    rerank: bool = False,
    output_path: str = "results/results.json",
):
    os.makedirs("logs", exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] — %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler("logs/query.log", mode="a"),
        ],
    )

    from query import search, save_results, print_results

    print(f"\n🔍 Searching: \"{query}\"")
    if start_time or end_time:
        print(f"   Time window: {start_time or '0'} → {end_time or 'end'}")

    results = search(
        query=query,
        index_dir=index_dir,
        top_k=top_k,
        start_time=start_time,
        end_time=end_time,
        rerank=rerank,
    )

    print_results(results, query)
    saved = save_results(results, output_path, query)
    print(f"💾 Results saved to: {saved}")
    return results


# ─── Streamlit UI ─────────────────────────────────────────────────────────────
def run_streamlit():
    import streamlit as st

    # ── Page config (must be first Streamlit call) ──
    st.set_page_config(
        page_title="VideoSearch AI",
        page_icon="🎥",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # ── Custom CSS ──
    st.markdown("""
    <style>
      @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Syne:wght@400;800&display=swap');
      html, body, [class*="css"] { font-family: 'Syne', sans-serif; }
      h1, h2, h3 { font-family: 'Syne', sans-serif !important; font-weight: 800; }

      .stApp { background: #09090b; color: #fafafa; }
      [data-testid="stSidebar"] { background: #111113; border-right: 1px solid #27272a; }

      .result-card {
        background: #111113;
        border: 1px solid #27272a;
        border-radius: 10px;
        padding: 12px;
        margin-bottom: 10px;
        transition: border-color 0.2s;
      }
      .result-card:hover { border-color: #6366f1; }

      .score-badge {
        display: inline-block;
        background: #6366f1;
        color: white;
        padding: 2px 8px;
        border-radius: 4px;
        font-size: 0.75rem;
        font-family: 'JetBrains Mono', monospace;
      }
      .ts-badge {
        display: inline-block;
        background: #052e16;
        color: #22c55e;
        padding: 2px 8px;
        border-radius: 4px;
        font-size: 0.8rem;
        font-family: 'JetBrains Mono', monospace;
        margin-right: 6px;
        border: 1px solid #166534;
      }
      .stButton > button {
        background: #6366f1;
        color: white;
        border: none;
        border-radius: 8px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.85rem;
      }
      .stButton > button:hover { background: #4f46e5; }
      .stTextInput > div > div > input {
        background: #18181b;
        color: #fafafa;
        border: 1px solid #3f3f46;
        border-radius: 8px;
        font-family: 'JetBrains Mono', monospace;
      }
      .metric-box {
        background: #111113;
        border: 1px solid #27272a;
        border-radius: 8px;
        padding: 14px;
        text-align: center;
      }
    </style>
    """, unsafe_allow_html=True)

    # ── Header ──
    st.markdown("## 🎥 VideoSearch AI")
    st.markdown("*Natural language search over your video archive*")
    st.divider()

    # ── Lazy imports — catch missing packages gracefully ──
    try:
        from index import get_index_stats
        from pipeline import run_indexing_pipeline
        from query import search, save_results
        imports_ok = True
    except ImportError as e:
        st.error(f"⚠️ Missing dependency: `{e}`. Run `pip install -r requirements.txt` first.")
        st.code("pip install -r requirements.txt", language="bash")
        imports_ok = False

    # ── Sidebar ──
    with st.sidebar:
        st.markdown("### ⚙️ Index")
        index_dir = st.text_input("Index directory", value="index")

        if imports_ok:
            try:
                stats = get_index_stats(index_dir)
            except Exception:
                stats = {"index_exists": False}
        else:
            stats = {"index_exists": False}

        if stats.get("index_exists"):
            st.success("✅ Index ready")
            c1, c2 = st.columns(2)
            with c1:
                st.metric("Frames", stats.get("num_vectors", "?"))
            with c2:
                st.metric("Videos", stats.get("num_videos", "?"))
            st.caption(f"Size: {stats.get('index_size_mb', '?')} MB")
        else:
            st.warning("No index found — build one below.")

        st.divider()
        st.markdown("### 📥 Build Index")
        input_path = st.text_input("Video path / folder", placeholder="/path/to/video.mp4")
        fps = st.slider("Sampling rate (fps)", 0.5, 5.0, 1.0, 0.5)
        batch_size = st.select_slider("Batch size", [8, 16, 32, 64], value=32)
        use_scene = st.checkbox("Scene-change detection")

        if st.button("⚡ Start Indexing"):
            if not input_path:
                st.error("Enter a video path first.")
            elif not os.path.exists(input_path):
                st.error(f"Path not found: {input_path}")
            elif not imports_ok:
                st.error("Fix missing dependencies first.")
            else:
                with st.spinner("Indexing… this may take a minute."):
                    try:
                        os.makedirs("logs", exist_ok=True)
                        bench = run_indexing_pipeline(
                            input_path=input_path,
                            fps=fps,
                            batch_size=batch_size,
                            use_scene_detection=use_scene,
                        )
                        st.success(
                            f"Done! {bench['total_frames_extracted']} frames in "
                            f"{bench['total_pipeline_time_sec']}s"
                        )
                        st.rerun()
                    except Exception as e:
                        st.error(f"Indexing failed: {e}")

        # Show benchmark
        bench_path = "results/benchmark.json"
        if os.path.exists(bench_path):
            with open(bench_path) as f:
                bench = json.load(f)
            st.divider()
            st.markdown("### 📊 Last Benchmark")
            st.caption(f"Throughput: **{bench.get('embedding_throughput_fps', '?')} fps**")
            st.caption(f"Peak memory: **{bench.get('peak_memory_mb', '?')} MB**")
            st.caption(f"Total time: **{bench.get('total_pipeline_time_sec', '?')}s**")

    # ── Main area: guard if index missing ──
    if not stats.get("index_exists"):
        st.info("👈 Build or load a video index from the sidebar to start searching.")
        st.markdown("**Quick start:**")
        st.code("""
# 1. Install dependencies
pip install -r requirements.txt

# 2. Index a video
python pipeline.py /path/to/your_video.mp4

# 3. Then reload this page
        """, language="bash")
        return

    if not imports_ok:
        return

    # ── Search UI ──
    query = st.text_input(
        "Search your archive",
        placeholder="e.g. person carrying a bag near the entrance",
        label_visibility="collapsed",
    )

    col1, col2, col3, col4 = st.columns([1, 1, 1, 1])
    with col1:
        top_k = st.number_input("Top K", 1, 50, 5)
    with col2:
        start_time = st.text_input("Start time", placeholder="00:10:00")
    with col3:
        end_time = st.text_input("End time", placeholder="00:20:00")
    with col4:
        rerank = st.checkbox("Re-rank", value=False)

    st.caption(
        "Examples: `person near entrance` &nbsp; `two people talking` &nbsp; "
        "`red vehicle parked` &nbsp; `unusual activity in corridor`"
    )

    if st.button("🔍 Search", use_container_width=False):
        if not query.strip():
            st.warning("Enter a search query first.")
            return

        with st.spinner(f'Searching for "{query}"…'):
            t0 = time.time()
            try:
                results = search(
                    query=query,
                    index_dir=index_dir,
                    top_k=top_k,
                    start_time=start_time or None,
                    end_time=end_time or None,
                    rerank=rerank,
                )
                latency_ms = (time.time() - t0) * 1000
            except Exception as e:
                st.error(f"Search error: {e}")
                logger.exception("Search failed")
                return

        if not results:
            st.warning("No results found. Try a different query or remove time filters.")
            return

        st.success(f"Found **{len(results)}** results in **{latency_ms:.0f}ms**")

        # Save results
        os.makedirs("results", exist_ok=True)
        result_path = "results/results.json"
        save_results(results, result_path, query)

        st.divider()

        # Results grid
        try:
            from PIL import Image
            pil_ok = True
        except ImportError:
            pil_ok = False

        cols_per_row = 3
        rows = [results[i:i+cols_per_row] for i in range(0, len(results), cols_per_row)]

        for row in rows:
            cols = st.columns(cols_per_row)
            for col, result in zip(cols, row):
                with col:
                    frame_path = result.get("frame_path", "")
                    ts = result.get("timestamp_str", "??:??:??")
                    score = result.get("score", 0)
                    video_name = Path(result.get("video_path", "unknown")).name

                    if frame_path and os.path.exists(frame_path) and pil_ok:
                        try:
                            img = Image.open(frame_path)
                            st.image(img, use_container_width=True)
                        except Exception:
                            st.markdown("🖼️ *Thumbnail unavailable*")
                    else:
                        st.markdown(
                            "<div style='background:#18181b;aspect-ratio:16/9;"
                            "border-radius:6px;display:flex;align-items:center;"
                            "justify-content:center;color:#3f3f46;font-size:12px;"
                            "font-family:monospace'>Frame not extracted yet</div>",
                            unsafe_allow_html=True,
                        )

                    st.markdown(
                        f'<span class="ts-badge">⏱ {ts}</span>'
                        f'<span class="score-badge">{score:.4f}</span>',
                        unsafe_allow_html=True,
                    )
                    st.caption(f"📹 {video_name}")

        # Download button
        st.divider()
        if os.path.exists(result_path):
            with open(result_path) as f:
                results_json = f.read()
            st.download_button(
                "⬇️ Download results.json",
                data=results_json,
                file_name="results.json",
                mime="application/json",
            )


# ─── Entry point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if _is_streamlit():
        run_streamlit()
    else:
        parser = argparse.ArgumentParser(description="VideoSearch AI")
        parser.add_argument("--cli", action="store_true")
        parser.add_argument("--query", type=str)
        parser.add_argument("--index-dir", default="index")
        parser.add_argument("--top-k", type=int, default=10)
        parser.add_argument("--start-time", type=str)
        parser.add_argument("--end-time", type=str)
        parser.add_argument("--rerank", action="store_true")
        parser.add_argument("--output", default="results/results.json")
        args = parser.parse_args()

        if args.cli:
            if not args.query:
                print("Error: --query is required in CLI mode.")
                sys.exit(1)
            run_cli(
                query=args.query,
                index_dir=args.index_dir,
                top_k=args.top_k,
                start_time=args.start_time,
                end_time=args.end_time,
                rerank=args.rerank,
                output_path=args.output,
            )
        else:
            print("Run with: streamlit run app.py")
            print("Or CLI:   python app.py --cli --query 'your query'")

# ── Streamlit direct-run entrypoint ──────────────────────────────────────────
# When invoked as `streamlit run app.py`, Streamlit executes the module at
# top level — NOT through __main__. This block handles that case.
else:
    # Only execute if we're actually inside a Streamlit runtime
    if _is_streamlit():
        run_streamlit()
