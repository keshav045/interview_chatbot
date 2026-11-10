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
        "📞 LiveKit 1:1 Voice Interview Room",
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
# MODE 3: LiveKit 1:1 Voice Interview Room
# ==============================================================================
elif nav_mode == "📞 LiveKit 1:1 Voice Interview Room":
    st.markdown("""
    <div class="interview-header">
        <h1>📞 1:1 Voice-to-Voice Technical Mock Interview</h1>
        <p>Experience an authentic real-time vocal interview screen. Powered by LiveKit WebRTC transport and your fine-tuned LoRA interviewer model.</p>
    </div>
    """, unsafe_allow_html=True)

    voice_tab1, voice_tab2 = st.tabs(["⚡ Instant In-Browser Voice Mode", "🌐 Full LiveKit WebRTC Room"])

    with voice_tab1:
        st.subheader("🎙️ Instant In-Browser Voice-to-Voice Interview")
        st.write("Click **Start Speaking**, verbally answer or ask your coding question, and hear the interviewer speak the answer back in real-time.")

        st.markdown("""
        <div style="background-color: #f0fdf4; border: 1px solid #bbf7d0; border-radius: 8px; padding: 14px; margin-bottom: 16px;">
            <p style="margin: 0; color: #166534; font-weight: 600;">✨ Zero Configuration Needed</p>
            <p style="margin: 4px 0 0 0; color: #15803d; font-size: 14px;">Uses your browser's native Web Speech Recognition & Audio Synthesis engine, connected directly to your local fine-tuned LoRA model.</p>
        </div>
        """, unsafe_allow_html=True)

        v_col1, v_col2 = st.columns([1, 1])
        with v_col1:
            voice_topic = st.selectbox(
                "Interview Topic for Voice Turn:",
                ["Python Internals", "Data Structures & Big-O", "Machine Learning & Fine-Tuning", "System Design & Databases"]
            )

        # Embedded Voice Interaction Widget
        import streamlit.components.v1 as components
        voice_widget_html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <style>
                body {{
                    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
                    margin: 0;
                    padding: 15px;
                    background: #f8fafc;
                    border-radius: 10px;
                    border: 1px solid #e2e8f0;
                }}
                .voice-box {{
                    text-align: center;
                    padding: 20px;
                }}
                .mic-btn {{
                    background: linear-gradient(135deg, #2563eb, #1d4ed8);
                    color: white;
                    border: none;
                    border-radius: 50%;
                    width: 76px;
                    height: 76px;
                    font-size: 30px;
                    cursor: pointer;
                    box-shadow: 0 4px 14px rgba(37, 99, 235, 0.35);
                    transition: all 0.2s ease;
                }}
                .mic-btn.recording {{
                    background: linear-gradient(135deg, #dc2626, #b91c1c);
                    box-shadow: 0 0 0 8px rgba(220, 38, 38, 0.25);
                    animation: pulse 1.5s infinite;
                }}
                @keyframes pulse {{
                    0% {{ transform: scale(1); }}
                    50% {{ transform: scale(1.06); }}
                    100% {{ transform: scale(1); }}
                }}
                .status {{
                    margin-top: 15px;
                    font-weight: 600;
                    font-size: 14px;
                    color: #475569;
                }}
                .transcript-card {{
                    background: white;
                    border: 1px solid #cbd5e1;
                    border-radius: 8px;
                    padding: 12px;
                    margin-top: 15px;
                    text-align: left;
                    font-size: 14px;
                }}
                .transcript-title {{
                    font-weight: 600;
                    color: #1e293b;
                    margin-bottom: 4px;
                }}
            </style>
        </head>
        <body>
            <div class="voice-box">
                <button id="micBtn" class="mic-btn" onclick="toggleRecording()">🎤</button>
                <div id="statusText" class="status">Click the microphone to speak to the AI Interviewer</div>
                
                <div class="transcript-card">
                    <div class="transcript-title">Candidate Speech:</div>
                    <div id="userSpeech" style="color: #334155;">(Waiting for speech input...)</div>
                </div>

                <div class="transcript-card" style="margin-top: 10px; border-left: 4px solid #2563eb;">
                    <div class="transcript-title">AI Interviewer Spoken Answer:</div>
                    <div id="agentSpeech" style="color: #1e3a8a;">(The interviewer will respond verbally here...)</div>
                </div>
            </div>

            <script>
                let recognition = null;
                let isRecording = false;

                if ('webkitSpeechRecognition' in window || 'SpeechRecognition' in window) {{
                    const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
                    recognition = new SpeechRec();
                    recognition.continuous = false;
                    recognition.interimResults = false;
                    recognition.lang = 'en-US';

                    recognition.onstart = function() {{
                        isRecording = true;
                        document.getElementById('micBtn').classList.add('recording');
                        document.getElementById('statusText').innerText = "🔴 Listening... Speak clearly into your mic.";
                    }};

                    recognition.onresult = async function(event) {{
                        const transcript = event.results[0][0].transcript;
                        document.getElementById('userSpeech').innerText = transcript;
                        document.getElementById('statusText').innerText = "🧠 AI Interviewer is thinking (LoRA model)...";

                        try {{
                            const response = await fetch('{API_URL}/chat', {{
                                method: 'POST',
                                headers: {{ 'Content-Type': 'application/json' }},
                                body: JSON.stringify({{
                                    model: 'lora',
                                    question: transcript,
                                    max_new_tokens: 180,
                                    temperature: 0.2
                                }})
                            }});
                            const data = await response.json();
                            const reply = data.answer || "Could you please elaborate on that?";
                            document.getElementById('agentSpeech').innerText = reply;
                            document.getElementById('statusText').innerText = "🗣️ AI Interviewer is speaking...";

                            // Speak answer back
                            window.speechSynthesis.cancel();
                            const cleanSpeech = reply.replace(/```[\\s\\S]*?```/g, 'Code example provided on screen.').replace(/[*#]/g, '');
                            const utterance = new SpeechSynthesisUtterance(cleanSpeech);
                            utterance.rate = 1.0;
                            utterance.pitch = 1.0;
                            utterance.lang = 'en-US';
                            utterance.onend = function() {{
                                document.getElementById('statusText').innerText = "✅ Finished speaking. Click mic to answer or follow up.";
                            }};
                            window.speechSynthesis.speak(utterance);
                        }} catch (err) {{
                            document.getElementById('statusText').innerText = "⚠️ Error communicating with model backend: " + err;
                        }}
                    }};

                    recognition.onerror = function(event) {{
                        document.getElementById('statusText').innerText = "Mic error: " + event.error;
                        document.getElementById('micBtn').classList.remove('recording');
                        isRecording = false;
                    }};

                    recognition.onend = function() {{
                        document.getElementById('micBtn').classList.remove('recording');
                        isRecording = false;
                    }};
                }} else {{
                    document.getElementById('statusText').innerText = "Speech recognition is not supported in this browser. Please use Chrome or Edge.";
                }}

                function toggleRecording() {{
                    if (!recognition) return;
                    if (isRecording) {{
                        recognition.stop();
                    }} else {{
                        window.speechSynthesis.cancel();
                        recognition.start();
                    }}
                }}
            </script>
        </body>
        </html>
        """
        components.html(voice_widget_html, height=360)

    with voice_tab2:
        st.subheader("🌐 Full LiveKit WebRTC Voice Room")
        st.write("Connect to a dedicated LiveKit WebRTC room powered by `livekit-agents` and your fine-tuned LoRA model.")

        lk_c1, lk_c2, lk_c3 = st.columns([2, 1, 1])
        with lk_c1:
            lk_url = st.text_input("LiveKit Server URL:", value=os.getenv("LIVEKIT_URL", "ws://127.0.0.1:7880"))
        with lk_c2:
            lk_room = st.text_input("Room Name:", value="tech-mock-interview")
        with lk_c3:
            lk_identity = st.text_input("Candidate Identity:", value="candidate_keshav")

        if st.button("🔑 Generate LiveKit Room Token", type="primary"):
            if backend_online:
                try:
                    tok_resp = requests.get(f"{API_URL}/livekit/token?room={lk_room}&identity={lk_identity}", timeout=5)
                    if tok_resp.status_code == 200:
                        t_data = tok_resp.json()
                        st.session_state.lk_token = t_data["token"]
                        st.success("✅ WebRTC Room Token Generated Successfully!")
                    else:
                        st.error(f"Failed to generate token: {tok_resp.text}")
                except Exception as ex:
                    st.error(f"Token generation request failed: {ex}")

        if "lk_token" in st.session_state:
            st.markdown(f"**Room Token (JWT):** `{st.session_state.lk_token[:35]}...`")

            # Embedded LiveKit Client
            livekit_client_html = f"""
            <!DOCTYPE html>
            <html>
            <head>
                <script src="https://cdn.jsdelivr.net/npm/livekit-client/dist/livekit-client.umd.min.js"></script>
                <style>
                    body {{
                        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
                        padding: 16px;
                        background: #0f172a;
                        color: #f8fafc;
                        border-radius: 8px;
                    }}
                    .room-panel {{
                        display: flex;
                        align-items: center;
                        justify-content: space-between;
                    }}
                    .call-btn {{
                        background: #22c55e;
                        color: white;
                        border: none;
                        padding: 10px 20px;
                        border-radius: 6px;
                        font-weight: 600;
                        cursor: pointer;
                    }}
                    .hangup-btn {{
                        background: #ef4444;
                        color: white;
                        border: none;
                        padding: 10px 20px;
                        border-radius: 6px;
                        font-weight: 600;
                        cursor: pointer;
                    }}
                    .call-status {{
                        font-size: 14px;
                        color: #94a3b8;
                    }}
                </style>
            </head>
            <body>
                <div class="room-panel">
                    <div>
                        <div style="font-weight: bold; font-size: 16px;">LiveKit Room: {lk_room}</div>
                        <div id="lkStatus" class="call-status">Ready to connect WebRTC audio track</div>
                    </div>
                    <div>
                        <button id="joinBtn" class="call-btn" onclick="connectLiveKit()">📞 Join Call</button>
                        <button id="leaveBtn" class="hangup-btn" style="display:none;" onclick="disconnectLiveKit()">🔴 Leave</button>
                    </div>
                </div>

                <script>
                    let currentRoom = null;

                    async function connectLiveKit() {{
                        const url = "{lk_url}";
                        const token = "{st.session_state.lk_token}";
                        document.getElementById('lkStatus').innerText = "Connecting to LiveKit WebRTC server...";

                        try {{
                            const room = new LivekitClient.Room();
                            currentRoom = room;

                            room.on(LivekitClient.RoomEvent.TrackSubscribed, (track, publication, participant) => {{
                                if (track.kind === 'audio') {{
                                    const element = track.attach();
                                    document.body.appendChild(element);
                                    document.getElementById('lkStatus').innerText = "🟢 Connected! Interviewer audio track live.";
                                }}
                            }});

                            await room.connect(url, token);
                            await room.localParticipant.setMicrophoneEnabled(true);

                            document.getElementById('lkStatus').innerText = "🟢 Connected! Mic active. Speaking to Voice Agent.";
                            document.getElementById('joinBtn').style.display = "none";
                            document.getElementById('leaveBtn').style.display = "inline-block";
                        }} catch (e) {{
                            document.getElementById('lkStatus').innerText = "Connection error: " + e.message;
                        }}
                    }}

                    async function disconnectLiveKit() {{
                        if (currentRoom) {{
                            await currentRoom.disconnect();
                            currentRoom = null;
                        }}
                        document.getElementById('lkStatus').innerText = "Disconnected from room.";
                        document.getElementById('joinBtn').style.display = "inline-block";
                        document.getElementById('leaveBtn').style.display = "none";
                    }}
                </script>
            </body>
            </html>
            """
            components.html(livekit_client_html, height=130)

        st.markdown("---")
        st.markdown("""
        ### 🛠️ How to Launch the LiveKit Voice Agent Worker:
        Your LiveKit agent worker script is saved at [`livekit/voice_agent.py`](file:///c:/Users/kesha/OneDrive/Desktop/finetuning%20project/livekit/voice_agent.py).
        
        To run it with your fine-tuned model:
        ```powershell
        # In a new terminal:
        python livekit/voice_agent.py dev
        ```
        The worker connects to your LiveKit room, uses Silero VAD to detect speech boundaries, transcribes candidate audio, and feeds it into your **fine-tuned LoRA model** on the FastAPI backend!
        """)

# ==============================================================================
# MODE 4: Side-by-Side Model Comparison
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
# MODE 5: Benchmark & Metrics Dashboard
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
