"""
LiveKit Real-time Voice Agent for CodeMentor AI.
Provides 1:1 Voice-to-Voice Technical Mock Interview practice powered by
the fine-tuned LoRA / QLoRA model running on the FastAPI backend.
"""

import os
import asyncio
import logging
from livekit.agents import (
    AutoSubscribe,
    JobContext,
    WorkerOptions,
    Agent,
    AgentSession,
    cli,
    llm
)
from livekit.plugins import silero, openai

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("voice_agent")

INTERVIEWER_INSTRUCTIONS = """You are a Senior Staff Software Engineer and Technical Interviewer conducting a live 1:1 voice interview.
Guidelines for spoken mock interviews:
1. Speak concisely, clearly, and naturally, suitable for spoken conversation (avoid long raw code listings over voice).
2. Ask one conceptual or algorithmic question at a time.
3. When the candidate explains an approach, acknowledge their logic, and ask them to specify Big-O time and space complexity.
4. If they overlook edge cases (like empty arrays, null pointers, or high concurrency), guide them with subtle interviewer hints.
5. Always speak strictly in professional English using accurate technical terminology.
"""

async def entrypoint(ctx: JobContext):
    logger.info(f"Connecting to LiveKit room: {ctx.room.name}")
    await ctx.connect(auto_subscribe=AutoSubscribe.AUDIO_ONLY)

    # Configure our Local Fine-Tuned Model as the LLM brain!
    # Connects to our local FastAPI /v1 endpoint
    local_llm_url = os.getenv("LOCAL_LLM_URL", "http://127.0.0.1:8000/v1")
    model_name = os.getenv("FINE_TUNED_MODEL", "lora")
    api_key = os.getenv("OPENAI_API_KEY", "local-key")

    local_llm = openai.LLM(
        base_url=local_llm_url,
        api_key=api_key,
        model=model_name,
        temperature=0.2
    )

    # Voice pipeline components
    vad = silero.VAD.load()
    stt = openai.STT(api_key=api_key) if os.getenv("OPENAI_API_KEY") else None
    tts = openai.TTS(voice="alloy", api_key=api_key) if os.getenv("OPENAI_API_KEY") else None

    agent = Agent(
        instructions=INTERVIEWER_INSTRUCTIONS,
        vad=vad,
        stt=stt,
        llm=local_llm,
        tts=tts
    )

    session = AgentSession(agent=agent)
    await session.start(room=ctx.room)

    # Warm opening greeting to start the interview
    await session.say(
        "Hello! Welcome to your one-to-one technical interview session. "
        "I am CodeMentor AI, your interviewer today. Whenever you are ready, please tell me which topic you would like to begin with, such as Python, Data Structures, or System Design."
    )

if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint))
