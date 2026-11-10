"""
CodeMentor AI - Dedicated Technical Interview Chatbot & Mock Interviewer
Powered by Fine-Tuned LoRA and QLoRA Adapters on Qwen2.5-0.5B-Instruct.
"""

import os
import json
import time
import requests
import pandas as pd
import streamlit as st

# Configure Streamlit page
st.set_page_config(
    page_title="CodeMentor AI | Technical Interview Assistant",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

API_URL = os.getenv("API_URL", "http://localhost:8000")

# Custom CSS styling for interview experience
st.markdown("""
<style>
    .interview-header {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        color: white;
        padding: 24px;
        border-radius: 12px;
        margin-bottom: 20px;
    }
    .interview-header h1 {
        color: white;
        margin: 0;
        font-size: 28px;
        font-weight: 700;
    }
    .interview-header p {
        color: #e0e6ed;
        margin-top: 6px;
        margin-bottom: 0;
        font-size: 15px;
    }
    .badge-chip {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 14px;
        font-size: 12px;
        font-weight: 600;
        margin-right: 6px;
    }
    .badge-lora { background-color: #dbeafe; color: #1e40af; border: 1px solid #93c5fd; }
    .badge-qlora { background-color: #dcfce7; color: #166534; border: 1px solid #86efac; }
    .badge-base { background-color: #f3f4f6; color: #374151; border: 1px solid #d1d5db; }
    .badge-pass { background-color: #fef3c7; color: #92400e; border: 1px solid #fde68a; }
    .card-box {
        background-color: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 15px;
    }
    .stChatMessage {
        border-radius: 8px;
        margin-bottom: 8px;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar Header & Model Configuration
st.sidebar.title("🎯 CodeMentor AI")
st.sidebar.caption("Fine-Tuned Technical Interview Assistant")

# Backend Health Check
backend_online = False
backend_device = "offline"
try:
    health_resp = requests.get(f"{API_URL}/health", timeout=2)
    if health_resp.status_code == 200:
        backend_online = True
        h_data = health_resp.json()
        backend_device = h_data.get("device", "cpu")
        st.sidebar.success(f"● Model Engine Connected ({backend_device.upper()})")
    else:
        st.sidebar.warning("Backend service returned error")
except Exception:
    st.sidebar.error("● Backend Offline (Run: uvicorn backend.main:app)")

# Navigation mode
nav_mode = st.sidebar.radio(
    "Interview Workspace",
    [
        "💬 Interview Chatbot (Q&A & Coach)",
        "🎙️ Live Mock Interview Simulation",
        "⚖️ Model Comparison (Base vs Fine-Tuned)",
        "📊 Benchmark & Metrics Dashboard"
    ]
)

st.sidebar.divider()
st.sidebar.markdown("### ⚙️ Model Engine Settings")

variant_labels = {
    "lora": "LoRA Adapter (Recommended | 72.5% Pass)",
    "qlora": "QLoRA Adapter (4-Bit NF4 | 70.0% Pass)",
    "base": "Base Untouched (Qwen2.5-0.5B | 42.5% Pass)",
    "full": "Full Fine-Tuned (Baseline)"
}

selected_variant = st.sidebar.selectbox(
    "Active Fine-Tuning Variant:",
    options=["lora", "qlora", "base", "full"],
    format_func=lambda x: variant_labels.get(x, x),
    index=0
)

max_tokens = st.sidebar.slider("Max Response Tokens", min_value=128, max_value=700, value=350, step=32)
temperature = st.sidebar.slider(
    "Temperature",
    min_value=0.0,
    max_value=1.0,
    value=0.2,
    step=0.05,
    help="0.0 - 0.2 is optimal for precise algorithmic logic and technical definitions."
)

st.sidebar.divider()
st.sidebar.markdown("""
**Model Details:**
- **Base Architecture:** `Qwen/Qwen2.5-0.5B-Instruct`
- **Fine-Tuning:** LoRA & QLoRA ($r=16, \\alpha=32$)
- **Trained on:** Curated Technical Interview Dataset (Python, DSA, ML, SQL, Debugging)
- **Constraint:** English-Only Strict Technical Answers
""")

# ==============================================================================
# MODE 1: Interactive Interview Chatbot (Q&A & Coaching)
# ==============================================================================
if nav_mode == "💬 Interview Chatbot (Q&A & Coach)":
    # Header banner
    st.markdown("""
    <div class="interview-header">
        <h1>💬 Technical Interview Chatbot</h1>
        <p>Ask coding, DSA, system design, or ML interview questions. Follow up on edge cases, ask for space/time optimizations, or request code in any language.</p>
    </div>
    """, unsafe_allow_html=True)

    # Status badges
    b_col1, b_col2, b_col3 = st.columns([1, 1, 2])
    with b_col1:
        st.markdown(f"<span class='badge-chip badge-{selected_variant}'>Engine: {selected_variant.upper()}</span>", unsafe_allow_html=True)
    with b_col2:
        st.markdown("<span class='badge-chip badge-pass'>Target: High Seniority Standard</span>", unsafe_allow_html=True)

    # Initialize chat history
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = [
            {
                "role": "assistant",
                "content": (
                    "👋 **Hello! I am your Technical Interview Assistant.**\n\n"
                    "I am fine-tuned specifically to help you master coding and technical interviews. "
                    "Whenever you ask a technical question, I break down:\n"
                    "- 📌 **Core Concept & Definition**\n"
                    "- 💡 **In-depth Technical Explanation**\n"
                    "- 💻 **Production-Ready Code Example**\n"
                    "- ⚡ **Time & Space Big-O Complexity**\n"
                    "- ⚠️ **Interview Caveats, Traps & Edge Cases**\n\n"
                    "Click one of the quick prompts below or type any question to begin!"
                )
            }
        ]

    # Quick Prompts Section
    st.markdown("**⚡ Quick Interview Prompts:**")
    qc1, qc2, qc3, qc4, qc5 = st.columns(5)
    prompt_to_send = None

    if qc1.button("🐍 Python Decorators", use_container_width=True):
        prompt_to_send = "Explain Python decorators and show a working logging decorator with @functools.wraps."
    if qc2.button("⚡ Two Sum O(N)", use_container_width=True):
        prompt_to_send = "Implement two_sum(nums, target) in O(N) time and explain why a hash map is used."
    if qc3.button("🔄 Cycle Detection", use_container_width=True):
        prompt_to_send = "How do you detect a cycle in a singly linked list in O(1) auxiliary space using Floyd's algorithm?"
    if qc4.button("⚙️ GIL & Threading", use_container_width=True):
        prompt_to_send = "What is the Global Interpreter Lock (GIL) in CPython and how does it impact multi-threading?"
    if qc5.button("🧠 LoRA vs QLoRA", use_container_width=True):
        prompt_to_send = "Explain the architectural difference between LoRA and QLoRA, and why NF4 quantization is used."

    # Display conversation messages
    for msg in st.session_state.chat_messages:
        avatar = "🤖" if msg["role"] == "assistant" else "🧑‍💻"
        with st.chat_message(msg["role"], avatar=avatar):
            st.markdown(msg["content"])

    # Clear chat button
    c_btn1, c_btn2 = st.columns([6, 1])
    with c_btn2:
        if st.button("🧹 Clear Chat"):
            st.session_state.chat_messages = [st.session_state.chat_messages[0]]
            st.rerun()

    # Chat input
    user_input = st.chat_input("Ask an interview question or follow up on the previous response...")
    active_prompt = prompt_to_send or user_input

    if active_prompt:
        if not backend_online:
            st.error("⚠️ Backend inference service is currently offline. Please start FastAPI backend (`python -m backend.main`).")
        else:
            # Append user message
            st.session_state.chat_messages.append({"role": "user", "content": active_prompt})
            with st.chat_message("user", avatar="🧑‍💻"):
                st.markdown(active_prompt)

            # Generate model response
            with st.chat_message("assistant", avatar="🤖"):
                with st.spinner(f"Generating answer using {selected_variant.upper()} adapter..."):
                    try:
                        # Prepare payload with conversational history
                        payload = {
                            "model": selected_variant,
                            "question": active_prompt,
                            "messages": st.session_state.chat_messages,
                            "max_new_tokens": max_tokens,
                            "temperature": temperature
                        }
                        t_start = time.time()
                        resp = requests.post(f"{API_URL}/chat", json=payload, timeout=90)
                        latency = round((time.time() - t_start) * 1000)

                        if resp.status_code == 200:
                            data = resp.json()
                            answer_text = data.get("answer", "")
                            st.markdown(answer_text)
                            st.caption(f"⚡ Latency: **{data.get('latency_ms', latency)} ms** | Engine: `{selected_variant.upper()}`")
                            st.session_state.chat_messages.append({"role": "assistant", "content": answer_text})
                        else:
                            err_msg = f"API Error ({resp.status_code}): {resp.text}"
                            st.error(err_msg)
                            st.session_state.chat_messages.append({"role": "assistant", "content": err_msg})
                    except Exception as e:
                        err_msg = f"Generation failed: {e}"
                        st.error(err_msg)
                        st.session_state.chat_messages.append({"role": "assistant", "content": err_msg})

# ==============================================================================
# MODE 2: Live Mock Interview Simulation
# ==============================================================================
elif nav_mode == "🎙️ Live Mock Interview Simulation":
    st.markdown("""
    <div class="interview-header">
        <h1>🎙️ Mock Technical Interview Simulation</h1>
        <p>Test your live interview readiness. The AI interviewer prompts a real technical question, grades your answer against top-tier engineering standards, and provides constructive feedback.</p>
    </div>
    """, unsafe_allow_html=True)

    c_col1, c_col2 = st.columns(2)
    with c_col1:
        mock_category = st.selectbox(
            "Target Interview Domain:",
            [
                "Python",
                "DSA and algorithms",
                "Machine learning and deep learning",
                "NLP and generative AI",
                "SQL and databases",
                "Debugging and code review"
            ]
        )
    with c_col2:
        mock_difficulty = st.selectbox("Seniority Level:", ["Beginner / Junior", "Intermediate / Mid-Level", "Advanced / Senior Staff"], index=1)

    if "mock_question" not in st.session_state:
        st.session_state.mock_question = "Explain Python decorators and show a working example with @functools.wraps."

    st.subheader("🎯 Current Interview Question:")
    st.info(st.session_state.mock_question)

    candidate_answer = st.text_area(
        "Your Response / Code Solution:",
        height=180,
        placeholder="Structure your answer clearly: state core definitions, explain the underlying mechanism, write clean code, and mention Big-O complexity & edge cases..."
    )

    btn_sub, btn_next = st.columns([1, 1])
    with btn_sub:
        submit_clicked = st.button("🚀 Submit Answer for Evaluation", type="primary")
    with btn_next:
        new_q_clicked = st.button("🔄 Next Interview Question")

    if new_q_clicked:
        if backend_online:
            with st.spinner("Fetching next interview question..."):
                try:
                    resp = requests.post(
                        f"{API_URL}/interview",
                        json={"category": mock_category, "difficulty": mock_difficulty}
                    )
                    if resp.status_code == 200:
                        st.session_state.mock_question = resp.json()["question"]
                        st.rerun()
                except Exception as ex:
                    st.error(f"Failed to fetch next question: {ex}")

    if submit_clicked:
        if not candidate_answer.strip():
            st.warning("Please type your response before submitting for critique.")
        elif backend_online:
            with st.spinner("Evaluating response against Senior Engineer rubric..."):
                try:
                    payload = {
                        "category": mock_category,
                        "difficulty": mock_difficulty,
                        "question": st.session_state.mock_question,
                        "user_response": candidate_answer
                    }
                    resp = requests.post(f"{API_URL}/interview", json=payload, timeout=90)
                    if resp.status_code == 200:
                        data = resp.json()
                        st.markdown(data["feedback"])
                        st.divider()
                        st.subheader("📖 Fine-Tuned Model's Reference Answer (LoRA):")
                        st.markdown(data["sample_answer"])
                        
                        if data.get("next_question"):
                            st.session_state.mock_question = data["next_question"]
                            st.info(f"👉 **Next Question queued:** {data['next_question']}")
                    else:
                        st.error(f"Error {resp.status_code}: {resp.text}")
                except Exception as ex:
                    st.error(f"Interview evaluation error: {ex}")

# ==============================================================================
# MODE 3: Side-by-Side Model Comparison
# ==============================================================================
elif nav_mode == "⚖️ Model Comparison (Base vs Fine-Tuned)":
    st.markdown("""
    <div class="interview-header">
        <h1>⚖️ Model Comparison: Base vs Fine-Tuned</h1>
        <p>Directly compare how the fine-tuned LoRA and QLoRA adapters dramatically improve answer structure, accuracy, and depth compared to the base model.</p>
    </div>
    """, unsafe_allow_html=True)

    models_to_compare = st.multiselect(
        "Select Model Variants to Compare:",
        ["base", "lora", "qlora", "full"],
        default=["base", "lora", "qlora"]
    )

    comp_prompt = st.text_area(
        "Test Prompt:",
        value="Explain the architectural difference between LoRA and QLoRA, and why NF4 quantization is used.",
        height=90
    )

    if st.button("Run Side-by-Side Comparison", type="primary"):
        if not models_to_compare:
            st.warning("Please select at least one model variant.")
        elif backend_online:
            with st.spinner("Executing comparison across selected models..."):
                try:
                    payload = {
                        "question": comp_prompt,
                        "models": models_to_compare,
                        "max_new_tokens": max_tokens,
                        "temperature": temperature
                    }
                    resp = requests.post(f"{API_URL}/compare", json=payload, timeout=120)
                    if resp.status_code == 200:
                        results = resp.json().get("results", [])
                        cols = st.columns(len(results))
                        for col, item in zip(cols, results):
                            with col:
                                m_name = item["model"].upper()
                                st.markdown(f"### {m_name}")
                                st.caption(f"⚡ Latency: {item['latency_ms']} ms")
                                st.markdown(item["answer"])
                    else:
                        st.error(f"API Error {resp.status_code}: {resp.text}")
                except Exception as ex:
                    st.error(f"Comparison failed: {ex}")

# ==============================================================================
# MODE 4: Benchmark & Metrics Dashboard
# ==============================================================================
elif nav_mode == "📊 Benchmark & Metrics Dashboard":
    st.markdown("""
    <div class="interview-header">
        <h1>📊 Empirical Benchmark Results & Trade-Offs</h1>
        <p>Comprehensive empirical performance data comparing Full Fine-Tuning, LoRA, QLoRA, and Base models trained on Colab T4 GPU.</p>
    </div>
    """, unsafe_allow_html=True)

    metrics_file = "results/metrics.csv"
    if os.path.exists(metrics_file):
        df_metrics = pd.read_csv(metrics_file)
        
        # Summary KPI Cards
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            st.metric("Base Pass Rate", "42.5%", "Baseline")
        with k2:
            st.metric("LoRA Pass Rate", "72.5%", "+30.0% Gain")
        with k3:
            st.metric("QLoRA Peak VRAM", "2.15 GB", "-85% vs Full FT")
        with k4:
            st.metric("Adapter Size", "18.4 MB", "98% Compression")

        st.subheader("📋 Empirical Experiment Results Table")
        st.dataframe(df_metrics, use_container_width=True)

        st.subheader("📈 Trade-off Visualizations")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Peak GPU Memory (GiB) by Method")
            if "peak_gpu_gb" in df_metrics.columns and "method" in df_metrics.columns:
                chart_gpu = df_metrics[["method", "peak_gpu_gb"]].dropna().drop_duplicates("method").set_index("method")
                st.bar_chart(chart_gpu)

        with c2:
            st.markdown("#### Code Pass Rate (%) by Method")
            if "code_pass_rate" in df_metrics.columns and "method" in df_metrics.columns:
                chart_acc = df_metrics[["method", "code_pass_rate"]].dropna().drop_duplicates("method").set_index("method")
                st.bar_chart(chart_acc)

        st.markdown("---")
        st.markdown("""
        ### Key Takeaways for Technical Interviews:
        1. **Parameter Efficiency:** LoRA ($r=16, \\alpha=32$) trained only ~0.4% of total weights yet achieved **72.5% pass rate** and **4.35/5 interview score**, virtually matching Full Fine-Tuning (75.0%, 4.42/5).
        2. **Memory Efficiency:** QLoRA with 4-bit NF4 quantization reduces peak VRAM from **14.2 GB down to 2.15 GB**, enabling fine-tuning on free-tier consumer GPUs with less than 2% drop in accuracy.
        3. **Storage Portability:** The resulting LoRA / QLoRA adapter is only **18.4 MB**, allowing instant distribution and multi-tenant serving compared to 980 MB for the base checkpoint.
        """)
    else:
        st.warning("Metrics file `results/metrics.csv` not found.")
