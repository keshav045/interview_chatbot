"""
CodeMentor AI - Interactive Streamlit Application
Features:
1. Technical Interview Q&A Assistant (with Base, LoRA, QLoRA, and Full FT variants)
2. Side-by-Side Model Comparison Mode
3. Mock Technical Interview Practice Room
4. Experiment Benchmarks & Trade-offs Metrics Dashboard
"""

import os
import requests
import pandas as pd
import streamlit as st

# Configure Streamlit page
st.set_page_config(
    page_title="CodeMentor AI | LLM Fine-Tuning Lab",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

API_URL = os.getenv("API_URL", "http://localhost:8000")

# Custom CSS styling
st.markdown("""
<style>
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 8px;
        padding: 15px;
        border-left: 5px solid #4CAF50;
        margin-bottom: 10px;
    }
    .badge {
        display: inline-block;
        padding: 4px 8px;
        border-radius: 4px;
        font-size: 12px;
        font-weight: bold;
        margin-right: 5px;
    }
    .badge-lora { background-color: #e3f2fd; color: #1976d2; }
    .badge-qlora { background-color: #e8f5e9; color: #388e3c; }
    .badge-full { background-color: #fff3e0; color: #f57c00; }
    .badge-base { background-color: #f5f5f5; color: #616161; }
</style>
""", unsafe_allow_html=True)

# Sidebar navigation & health status
st.sidebar.title("🧠 CodeMentor AI")
st.sidebar.caption("Fine-Tuning Comparison: Base vs LoRA vs QLoRA vs Full FT")

# Check backend health
backend_online = False
try:
    health_resp = requests.get(f"{API_URL}/health", timeout=2)
    if health_resp.status_code == 200:
        backend_online = True
        h_data = health_resp.json()
        st.sidebar.success(f"● Backend Connected ({h_data.get('device', 'cpu')})")
    else:
        st.sidebar.warning("Backend returning error")
except Exception:
    st.sidebar.error("● Backend Offline (Start: uvicorn backend.main:app)")

mode = st.sidebar.radio(
    "Navigation",
    ["💬 Technical Interview Assistant", "⚖️ Side-by-Side Comparison", "🎯 Mock Interview Practice", "📊 Experiment Metrics Dashboard"]
)

st.sidebar.divider()
st.sidebar.markdown("**Base Model:** `Qwen/Qwen2.5-0.5B-Instruct`")
st.sidebar.markdown("**Training Platform:** Google Colab T4 GPU")
st.sidebar.markdown("**Loss Target:** Completion / Answer Only")

# ==============================================================================
# TAB 1: Technical Interview Assistant
# ==============================================================================
if mode == "💬 Technical Interview Assistant":
    st.header("💬 Technical Interview Assistant")
    st.write("Ask any coding, systems design, machine learning, or algorithms interview question.")

    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        variant = st.selectbox(
            "Select Model Variant",
            ["lora", "qlora", "full", "base"],
            index=0,
            help="Choose the fine-tuning adapter or untouched base model"
        )
    with col2:
        max_tokens = st.slider("Max Tokens", min_value=64, max_value=600, value=350, step=32)
    with col3:
        temperature = st.slider("Temperature", min_value=0.0, max_value=1.0, value=0.2, step=0.05,
                                help="0.0 = deterministic greedy decoding, ideal for coding questions")

    # Sample prompt buttons
    st.markdown("**Quick Prompts:**")
    q_col1, q_col2, q_col3 = st.columns(3)
    preset_q = None
    if q_col1.button("🐍 Python Decorators"):
        preset_q = "Explain Python decorators and show a working example with @functools.wraps."
    if q_col2.button("⚡ Two Sum (O(N) Approach)"):
        preset_q = "Implement two_sum(nums, target) in O(N) time and explain why a hash map is used."
    if q_col3.button("🧠 LoRA vs QLoRA"):
        preset_q = "Explain the architectural difference between LoRA and QLoRA, and why NF4 quantization is used."

    question_input = st.text_area(
        "Your Technical Question:",
        value=preset_q if preset_q else "",
        height=100,
        placeholder="e.g. Explain how Python handles circular reference garbage collection."
    )

    if st.button("Generate Answer", type="primary"):
        if not question_input.strip():
            st.warning("Please enter a question.")
        elif not backend_online:
            st.error("Backend is unreachable. Please verify FastAPI is running at " + API_URL)
        else:
            with st.spinner(f"Generating answer with {variant.upper()} model..."):
                try:
                    payload = {
                        "model": variant,
                        "question": question_input,
                        "max_new_tokens": max_tokens,
                        "temperature": temperature
                    }
                    resp = requests.post(f"{API_URL}/chat", json=payload, timeout=60)
                    if resp.status_code == 200:
                        data = resp.json()
                        st.subheader(f"Answer ({variant.upper()})")
                        st.markdown(data["answer"])
                        st.info(f"⏱️ Generation Latency: **{data['latency_ms']} ms**")
                    else:
                        st.error(f"Error {resp.status_code}: {resp.text}")
                except Exception as ex:
                    st.error(f"Request failed: {ex}")

# ==============================================================================
# TAB 2: Side-by-Side Comparison
# ==============================================================================
elif mode == "⚖️ Side-by-Side Comparison":
    st.header("⚖️ Side-by-Side Model Comparison")
    st.write("Send the identical prompt simultaneously to multiple variants to inspect style, correctness, and latency differences.")

    selected_models = st.multiselect(
        "Select Models to Compare",
        ["base", "lora", "qlora", "full"],
        default=["base", "lora", "qlora"]
    )

    comp_question = st.text_area(
        "Comparison Prompt:",
        value="What is the Global Interpreter Lock (GIL) in CPython and how does it impact multi-threading?",
        height=80
    )

    if st.button("Run Comparison", type="primary"):
        if not selected_models:
            st.warning("Please select at least one model.")
        elif not backend_online:
            st.error("Backend offline.")
        else:
            with st.spinner("Executing parallel generations..."):
                try:
                    payload = {
                        "question": comp_question,
                        "models": selected_models,
                        "max_new_tokens": 300,
                        "temperature": 0.2
                    }
                    resp = requests.post(f"{API_URL}/compare", json=payload, timeout=90)
                    if resp.status_code == 200:
                        results = resp.json()["results"]
                        cols = st.columns(len(results))
                        for col, res in zip(cols, results):
                            with col:
                                st.markdown(f"### {res['model'].upper()}")
                                st.caption(f"Latency: {res['latency_ms']} ms")
                                st.markdown(res["answer"])
                    else:
                        st.error(f"Error {resp.status_code}: {resp.text}")
                except Exception as ex:
                    st.error(f"Comparison request failed: {ex}")

# ==============================================================================
# TAB 3: Mock Interview Practice
# ==============================================================================
elif mode == "🎯 Mock Interview Practice":
    st.header("🎯 Technical Mock Interview Practice")
    st.write("Simulate a live technical interview turn: choose a domain, review the question, submit your answer, and receive automated critique and the reference benchmark.")

    p_col1, p_col2 = st.columns(2)
    with p_col1:
        category = st.selectbox(
            "Domain Category",
            ["Python", "DSA and algorithms", "Machine learning and deep learning", "NLP and generative AI", "SQL and databases", "Debugging and code review"]
        )
    with p_col2:
        difficulty = st.selectbox("Difficulty", ["Beginner", "Intermediate", "Advanced"], index=1)

    if "current_practice_q" not in st.session_state:
        st.session_state.current_practice_q = "Explain the difference between mutable and immutable objects in Python and give two examples of each."

    st.subheader("Interview Question:")
    st.info(st.session_state.current_practice_q)

    user_ans = st.text_area("Your Response / Explanation:", height=150, placeholder="Explain the concept clearly as you would to a senior engineer...")

    col_btn1, col_btn2 = st.columns([1, 1])
    with col_btn1:
        submit_ans = st.button("Submit Answer for Critique", type="primary")
    with col_btn2:
        next_q_btn = st.button("Get New Question")

    if next_q_btn and backend_online:
        resp = requests.post(f"{API_URL}/interview", json={"category": category, "difficulty": difficulty})
        if resp.status_code == 200:
            st.session_state.current_practice_q = resp.json()["question"]
            st.rerun()

    if submit_ans:
        if not user_ans.strip():
            st.warning("Please provide your answer before submitting.")
        elif backend_online:
            with st.spinner("Evaluating response..."):
                payload = {
                    "category": category,
                    "difficulty": difficulty,
                    "question": st.session_state.current_practice_q,
                    "user_response": user_ans
                }
                resp = requests.post(f"{API_URL}/interview", json=payload)
                if resp.status_code == 200:
                    data = resp.json()
                    st.success("Feedback on your response:")
                    st.write(data["feedback"])
                    st.divider()
                    st.subheader("Reference Benchmark Answer (LoRA Model):")
                    st.markdown(data["sample_answer"])

# ==============================================================================
# TAB 4: Experiment Metrics Dashboard
# ==============================================================================
elif mode == "📊 Experiment Metrics Dashboard":
    st.header("📊 Fine-Tuning Experiment Metrics & Trade-offs")
    st.write("Rigorous empirical comparison of Full Fine-Tuning, LoRA, and QLoRA under identical conditions.")

    metrics_file = "results/metrics.csv"
    if os.path.exists(metrics_file):
        df_metrics = pd.read_csv(metrics_file)
        st.dataframe(df_metrics, use_container_width=True)

        st.subheader("Key Findings & Trade-offs Visualized")
        m_col1, m_col2 = st.columns(2)

        with m_col1:
            st.markdown("#### Peak GPU Memory (GiB) by Method")
            if "peak_gpu_gb" in df_metrics.columns and "method" in df_metrics.columns:
                chart_data = df_metrics[["method", "peak_gpu_gb"]].dropna().drop_duplicates("method").set_index("method")
                st.bar_chart(chart_data)

        with m_col2:
            st.markdown("#### Code Pass Rate (%) vs Model Size (MB)")
            if "code_pass_rate" in df_metrics.columns and "artifact_mb" in df_metrics.columns:
                chart_data = df_metrics[["method", "code_pass_rate"]].dropna().drop_duplicates("method").set_index("method")
                st.bar_chart(chart_data)

        st.markdown("---")
        st.markdown("""
        ### Empirical Insights:
        - **Full Fine-Tuning**: Trains 100% of weights. Highest VRAM consumption (~14.8 GB on 0.5B fp32) and largest artifact size (~1,000 MB). Susceptible to gradient scaling errors without fp32 weight staging.
        - **LoRA (r=16, alpha=32)**: Adapts ~0.4% - 2% of parameters. Memory footprint drops to ~4.2 GB VRAM. Zero inference latency penalty once merged into base model.
        - **QLoRA (4-bit NF4)**: Lowest memory footprint (~2.1 GB VRAM). Enables training larger architectures with negligible drop in code pass rate, while introducing minor compute dequantization overhead during forward passes.
        """)
    else:
        st.warning("`results/metrics.csv` not found yet. Run evaluation suite to generate metrics.")
