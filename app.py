import os
import re
import time
import warnings
import urllib.request
import streamlit as st
from dotenv import load_dotenv

warnings.filterwarnings("ignore")

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory

from youtube_transcript_api import (
    YouTubeTranscriptApi,
    TranscriptsDisabled,
    NoTranscriptFound,
    VideoUnavailable,
    CouldNotRetrieveTranscript,
)

load_dotenv()
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")

st.set_page_config(
    page_title="VidMind — YouTube AI Q&A",
    page_icon="▶️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Roboto:wght@300;400;500;700&family=YouTube+Sans:wght@400;500;700&display=swap');

*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

:root {
    --yt-red:       #ff0000;
    --yt-red-dark:  #cc0000;
    --yt-red-glow:  rgba(255,0,0,0.2);
    --bg:           #0f0f0f;
    --surface:      #1f1f1f;
    --surface-2:    #272727;
    --surface-3:    #3d3d3d;
    --border:       rgba(255,255,255,0.1);
    --border-red:   rgba(255,0,0,0.3);
    --text-1:       #ffffff;
    --text-2:       #aaaaaa;
    --text-3:       #717171;
    --success:      #00c853;
    --font:         'Roboto', sans-serif;
    --radius-sm:    8px;
    --radius-md:    12px;
    --radius-lg:    16px;
    --radius-xl:    24px;
    --shadow:       0 4px 24px rgba(0,0,0,0.5);
}

html, body, [class*="css"] {
    font-family: var(--font) !important;
    background: var(--bg) !important;
    color: var(--text-1) !important;
}

.stApp {
    background: var(--bg) !important;
    min-height: 100vh;
}

#MainMenu, footer, header { visibility: hidden; }

.block-container {
    padding: 0 2.5rem 5rem 2.5rem !important;
    max-width: 1100px !important;
}

::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: var(--surface); }
::-webkit-scrollbar-thumb { background: var(--yt-red); border-radius: 4px; }

/* ── HERO ── */
.hero {
    padding: 3.5rem 0 2.5rem;
    text-align: center;
}

.hero-logo {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 1.5rem;
}

.yt-icon {
    width: 48px; height: 34px;
    background: var(--yt-red);
    border-radius: 10px;
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 4px 20px var(--yt-red-glow);
}

.yt-icon::after {
    content: '';
    width: 0; height: 0;
    border-top: 9px solid transparent;
    border-bottom: 9px solid transparent;
    border-left: 16px solid white;
    margin-left: 3px;
}

.hero-brand {
    font-size: 2.2rem;
    font-weight: 700;
    color: var(--text-1);
    letter-spacing: -0.02em;
}

.hero-brand span { color: var(--yt-red); }

.hero-tag {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 0.72rem;
    font-weight: 500;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: var(--yt-red);
    background: rgba(255,0,0,0.08);
    border: 1px solid rgba(255,0,0,0.2);
    padding: 5px 14px;
    border-radius: 100px;
    margin-bottom: 1.2rem;
}

.hero-title {
    font-size: clamp(2rem, 5vw, 3.5rem);
    font-weight: 700;
    line-height: 1.1;
    letter-spacing: -0.025em;
    color: var(--text-1);
    margin-bottom: 1rem;
}

.hero-sub {
    font-size: 1rem;
    color: var(--text-2);
    font-weight: 400;
    max-width: 500px;
    margin: 0 auto;
    line-height: 1.7;
}

.tech-row {
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 0.5rem;
    margin: 2rem 0 2.5rem;
}

.tech-badge {
    font-size: 0.7rem;
    font-weight: 500;
    padding: 4px 12px;
    border-radius: 100px;
    border: 1px solid var(--border);
    color: var(--text-3);
    background: var(--surface);
    letter-spacing: 0.05em;
}

/* ── CARDS ── */
.yt-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    padding: 1.8rem 2rem;
    box-shadow: var(--shadow);
    margin-bottom: 1.2rem;
    transition: border-color 0.2s;
}

.yt-card:hover { border-color: var(--border-red); }

.field-label {
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: var(--yt-red);
    margin-bottom: 0.7rem;
    display: flex;
    align-items: center;
    gap: 8px;
}

.field-label::before {
    content: '';
    width: 3px; height: 14px;
    background: var(--yt-red);
    border-radius: 2px;
    box-shadow: 0 0 8px var(--yt-red-glow);
}

/* ── INPUTS ── */
.stTextInput > div > div > input {
    background: var(--surface-2) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-md) !important;
    color: var(--text-1) !important;
    font-family: var(--font) !important;
    font-size: 0.95rem !important;
    padding: 0.85rem 1.2rem !important;
    transition: border-color 0.2s, box-shadow 0.2s !important;
    caret-color: var(--yt-red) !important;
}

.stTextInput > div > div > input:focus {
    border-color: var(--yt-red) !important;
    box-shadow: 0 0 0 3px var(--yt-red-glow) !important;
    outline: none !important;
}

.stTextInput > div > div > input::placeholder {
    color: var(--text-3) !important;
}

/* ── BUTTONS ── */
.stButton > button {
    font-family: var(--font) !important;
    font-weight: 700 !important;
    font-size: 0.9rem !important;
    border-radius: var(--radius-md) !important;
    padding: 0.75rem 1.6rem !important;
    background: var(--yt-red) !important;
    color: #fff !important;
    border: none !important;
    box-shadow: 0 4px 20px var(--yt-red-glow) !important;
    transition: all 0.2s ease !important;
}

.stButton > button:hover {
    background: var(--yt-red-dark) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 28px rgba(255,0,0,0.4) !important;
}

/* ── SELECTBOX ── */
div[data-baseweb="select"] > div {
    background: var(--surface-2) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-md) !important;
    color: var(--text-1) !important;
}

/* ── STATS STRIP ── */
.stats-strip {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 0.75rem;
    margin: 1.5rem 0 2rem;
}

.stat-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
    padding: 1rem 1.2rem;
    display: flex;
    align-items: center;
    gap: 0.75rem;
    transition: border-color 0.2s;
}

.stat-card:hover { border-color: var(--border-red); }

.stat-icon {
    width: 38px; height: 38px;
    border-radius: 10px;
    background: rgba(255,0,0,0.1);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.1rem;
    flex-shrink: 0;
}

.stat-value {
    font-size: 1rem;
    font-weight: 700;
    color: var(--text-1);
}

.stat-key {
    font-size: 0.65rem;
    letter-spacing: 0.1em;
    color: var(--text-3);
    text-transform: uppercase;
    margin-top: 2px;
}

/* ── SUMMARY ── */
.summary-block {
    background: var(--surface-2);
    border: 1px solid var(--border-red);
    border-left: 4px solid var(--yt-red);
    border-radius: 0 var(--radius-md) var(--radius-md) 0;
    padding: 1.5rem 1.8rem;
    margin: 1.2rem 0;
}

.summary-label {
    font-size: 0.65rem;
    font-weight: 700;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: var(--yt-red);
    margin-bottom: 0.8rem;
    display: flex;
    align-items: center;
    gap: 6px;
}

.summary-block p {
    color: var(--text-2);
    font-size: 0.97rem;
    line-height: 1.85;
}

/* ── ANSWER ── */
.answer-block {
    background: var(--surface-2);
    border: 1px solid rgba(0,200,83,0.2);
    border-left: 4px solid var(--success);
    border-radius: 0 var(--radius-md) var(--radius-md) 0;
    padding: 1.5rem 1.8rem;
    margin: 1.2rem 0;
}

.answer-meta {
    font-size: 0.65rem;
    font-weight: 700;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: var(--success);
    margin-bottom: 0.8rem;
    display: flex;
    align-items: center;
    gap: 6px;
}

.answer-meta::before {
    content: '';
    width: 6px; height: 6px;
    background: var(--success);
    border-radius: 50%;
    animation: blink 1.5s ease-in-out infinite;
}

@keyframes blink {
    0%,100%{opacity:1;} 50%{opacity:0.3;}
}

.answer-block p {
    color: var(--text-1);
    font-size: 0.97rem;
    line-height: 1.85;
}

/* ── SOURCE CHUNKS ── */
.chunks-label {
    font-size: 0.65rem;
    font-weight: 700;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: var(--text-3);
    margin: 1.5rem 0 0.8rem;
    display: flex;
    align-items: center;
    gap: 8px;
}

.chunks-label::after {
    content: '';
    flex: 1;
    height: 1px;
    background: var(--border);
}

.chunk-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
    gap: 0.8rem;
    margin-bottom: 1.5rem;
}

.chunk-item {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
    padding: 1.1rem 1.2rem;
    position: relative;
    overflow: hidden;
    transition: border-color 0.2s, transform 0.2s;
}

.chunk-item:hover {
    border-color: var(--border-red);
    transform: translateY(-1px);
}

.chunk-item::before {
    content: '';
    position: absolute;
    top: 0; left: 0;
    width: 3px; height: 100%;
    background: var(--yt-red);
}

.chunk-num {
    font-size: 0.62rem;
    font-weight: 700;
    letter-spacing: 0.15em;
    color: var(--yt-red);
    text-transform: uppercase;
    margin-bottom: 0.6rem;
    padding-left: 0.5rem;
}

.chunk-text {
    color: var(--text-2);
    font-size: 0.84rem;
    line-height: 1.7;
    padding-left: 0.5rem;
}

.chunk-link {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 0.7rem;
    font-weight: 600;
    color: var(--yt-red);
    text-decoration: none;
    margin-top: 0.7rem;
    padding-left: 0.5rem;
    transition: opacity 0.2s;
}

.chunk-link:hover { opacity: 0.7; }

/* ── CHAT HISTORY ── */
.chat-header {
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 0.8rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--text-3);
    margin: 2.5rem 0 1.2rem;
}

.chat-header::after {
    content: '';
    flex: 1;
    height: 1px;
    background: var(--border);
}

.msg-user {
    display: flex;
    justify-content: flex-end;
    margin-bottom: 0.6rem;
}

.msg-user .bubble {
    background: var(--yt-red);
    color: #fff;
    border-radius: 18px 18px 4px 18px;
    padding: 0.85rem 1.25rem;
    max-width: 65%;
    font-size: 0.9rem;
    line-height: 1.6;
    font-weight: 500;
    box-shadow: 0 4px 16px var(--yt-red-glow);
}

.msg-ai {
    display: flex;
    align-items: flex-start;
    gap: 10px;
    margin-bottom: 1.4rem;
}

.msg-ai .avatar {
    width: 32px; height: 32px;
    border-radius: 8px;
    background: var(--surface-3);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.9rem;
    flex-shrink: 0;
    border: 1px solid var(--border);
}

.msg-ai .bubble {
    background: var(--surface-2);
    border: 1px solid var(--border);
    color: var(--text-1);
    border-radius: 4px 18px 18px 18px;
    padding: 0.85rem 1.25rem;
    max-width: 72%;
    font-size: 0.9rem;
    line-height: 1.7;
}

.section-divider {
    height: 1px;
    background: var(--border);
    margin: 2rem 0;
}

.lang-row {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 1.2rem;
    margin-top: 1.5rem;
}

.app-footer {
    text-align: center;
    padding: 2rem 0 1rem;
    font-size: 0.65rem;
    letter-spacing: 0.15em;
    color: var(--text-3);
    text-transform: uppercase;
}

.stSpinner > div { border-top-color: var(--yt-red) !important; }

.stSuccess > div {
    background: rgba(0,200,83,0.08) !important;
    border: 1px solid rgba(0,200,83,0.2) !important;
    border-radius: var(--radius-md) !important;
    color: #00c853 !important;
}

.stInfo > div {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-md) !important;
    color: var(--text-2) !important;
}

.stError > div {
    background: rgba(255,0,0,0.08) !important;
    border: 1px solid var(--border-red) !important;
    border-radius: var(--radius-md) !important;
    color: #ff6b6b !important;
}

.stWarning > div {
    background: rgba(255,165,0,0.08) !important;
    border: 1px solid rgba(255,165,0,0.2) !important;
    border-radius: var(--radius-md) !important;
    color: #ffa500 !important;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────
# SAFE LLM LOADER
# ─────────────────────────────────────────
def get_llm():
    models = ["llama-3.1-8b-instant", "llama3-8b-8192", "mixtral-8x7b-32768"]
    for model in models:
        try:
            return ChatGroq(model_name=model)
        except Exception as e:
            print(f"Model {model} failed: {e}")
            continue
    raise Exception("No working Groq model found.")


# ─────────────────────────────────────────
# EXTRACT VIDEO ID
# ─────────────────────────────────────────
def extract_video_id(url):
    patterns = [
        r"v=([a-zA-Z0-9_-]{11})",
        r"youtu\.be/([a-zA-Z0-9_-]{11})",
        r"embed/([a-zA-Z0-9_-]{11})",
        r"shorts/([a-zA-Z0-9_-]{11})",
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return None


# ─────────────────────────────────────────
# GET TRANSCRIPT
# ─────────────────────────────────────────
def get_youtube_transcript(url):
    video_id = extract_video_id(url)
    if not video_id:
        st.error("⚠️ Could not extract video ID. Please check the URL.")
        return None, []

    try:
        time.sleep(1)
        data = YouTubeTranscriptApi.get_transcript(
            video_id, languages=["en", "en-IN", "hi", "ta", "en-GB"]
        )
        return video_id, data
    except Exception:
        pass

    try:
        time.sleep(1)
        transcript_list = YouTubeTranscriptApi.list_transcripts(video_id)
        for transcript in transcript_list:
            try:
                data = transcript.fetch()
                return video_id, data
            except Exception:
                continue
    except Exception:
        pass

    try:
        import yt_dlp
        ydl_opts = {
            "skip_download": True,
            "quiet": True,
            "no_warnings": True,
            "sleep_interval": 3,
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)

        all_captions = {
            **info.get("automatic_captions", {}),
            **info.get("subtitles", {}),
        }

        for lang in ["en", "en-IN", "en-GB", "hi", "ta"]:
            if lang in all_captions:
                formats = all_captions[lang]
                caption_url = next(
                    (f["url"] for f in formats if f.get("ext") in ["vtt", "json3"]),
                    formats[0]["url"],
                )
                req = urllib.request.Request(
                    caption_url, headers={"User-Agent": "Mozilla/5.0"}
                )
                with urllib.request.urlopen(req) as r:
                    raw = r.read().decode("utf-8")

                lines = raw.split("\n")
                cleaned = []
                for l in lines:
                    l = l.strip()
                    if (
                        l
                        and not l.startswith("WEBVTT")
                        and not l.startswith("NOTE")
                        and not l.startswith("Kind:")
                        and not l.startswith("Language:")
                        and "-->" not in l
                        and not re.match(r"^\d+$", l)
                        and not re.match(r"^<\d{2}:", l)
                    ):
                        l = re.sub(r"<[^>]+>", "", l).strip()
                        if l and (not cleaned or cleaned[-1] != l):
                            cleaned.append(l)

                if cleaned:
                    segments = [
                        {"text": t, "start": 0.0, "duration": 0.0}
                        for t in cleaned
                    ]
                    return video_id, segments

    except Exception as e:
        st.error(f"⚠️ Could not retrieve transcript: {e}")
        return None, []

    st.error("🔍 No transcript found for this video.")
    return None, []


# ─────────────────────────────────────────
# TIMESTAMP FINDER
# ─────────────────────────────────────────
def find_most_relevant_timestamp(text_snippet, full_transcript_segments):
    text_lower = text_snippet.lower()
    best_time = None
    max_len = 0
    for seg in full_transcript_segments:
        if text_lower in seg["text"].lower():
            if len(text_lower) > max_len:
                best_time = seg["start"]
                max_len = len(text_lower)
    return best_time


# ═══════════════════════════════════════════════════════════
#  HERO
# ═══════════════════════════════════════════════════════════
st.markdown("""
<div class="hero">
    <div class="hero-logo">
        <div class="yt-icon"></div>
        <div class="hero-brand">Vid<span>Mind</span></div>
    </div>
    <div class="hero-tag">▶ AI-Powered · RAG · Real-time Q&amp;A</div>
    <div class="hero-title">Ask Anything About<br>Any YouTube Video</div>
    <div class="hero-sub">Drop any YouTube URL. Ask questions. Get instant, source-grounded answers powered by RAG + Groq LLaMA.</div>
</div>
<div class="tech-row">
    <span class="tech-badge">FAISS Vector DB</span>
    <span class="tech-badge">Groq LLaMA 3</span>
    <span class="tech-badge">LangChain RAG</span>
    <span class="tech-badge">HuggingFace Embeddings</span>
    <span class="tech-badge">YouTube Transcript API</span>
    <span class="tech-badge">Streamlit</span>
</div>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════
#  INPUT CARD
# ═══════════════════════════════════════════════════════════
st.markdown('<div class="yt-card">', unsafe_allow_html=True)
st.markdown('<div class="field-label">YouTube Video URL</div>', unsafe_allow_html=True)

col_url, col_btn = st.columns([5, 1])
with col_url:
    video_url = st.text_input(
        label="url",
        placeholder="https://www.youtube.com/watch?v=...",
        label_visibility="collapsed",
    )
with col_btn:
    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
    process_btn = st.button("▶ Process", use_container_width=True)

LANGUAGES = [
    "English", "Tamil", "Hindi", "Spanish",
    "French", "German", "Japanese", "Korean", "Chinese",
]

col_in, col_out = st.columns(2)
with col_in:
    st.markdown('<div class="field-label" style="margin-top:1.2rem">Input Language</div>', unsafe_allow_html=True)
    input_language = st.selectbox(
        "Input Language", options=LANGUAGES, index=0,
        label_visibility="collapsed", key="input_language_selector",
    )
with col_out:
    st.markdown('<div class="field-label" style="margin-top:1.2rem">Output Language</div>', unsafe_allow_html=True)
    output_language = st.selectbox(
        "Output Language", options=LANGUAGES, index=0,
        label_visibility="collapsed", key="output_language_selector",
    )

st.markdown("</div>", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════
#  PROCESS VIDEO
# ═══════════════════════════════════════════════════════════
if process_btn:
    if not video_url:
        st.warning("⚠️ Please enter a valid YouTube URL.")
    else:
        with st.spinner("Fetching transcript & building knowledge base…"):
            video_id, transcript_segments = get_youtube_transcript(video_url)

            if not video_id or not transcript_segments:
                st.error("❌ Could not fetch transcript. Please try another video.")
            else:
                vectorstore_dir = f"./faiss_index_{video_id}"
                embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

                docs_for_split = [
                    Document(
                        page_content=s["text"],
                        metadata={
                            "start_time": s.get("start", 0.0),
                            "video_id": video_id,
                        },
                    )
                    for s in transcript_segments
                ]

                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=800,
                    chunk_overlap=100,
                    separators=["\n\n", "\n", ".", " ", ""],
                )
                split_docs = splitter.split_documents(docs_for_split)

                # Delete old index if chunk size changed
                if os.path.exists(vectorstore_dir):
                    st.info(f"💾 Loading cached knowledge base — {video_id}")
                    vectorstore = FAISS.load_local(
                        vectorstore_dir, embeddings,
                        allow_dangerous_deserialization=True,
                    )
                else:
                    st.info(f"🚀 Building new knowledge base — {video_id}")
                    vectorstore = FAISS.from_documents(split_docs, embeddings)
                    vectorstore.save_local(vectorstore_dir)

                retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
                llm = get_llm()

                memory = ConversationBufferMemory(
                    memory_key="chat_history",
                    return_messages=True,
                    output_key="answer",
                )

                qa_chain = ConversationalRetrievalChain.from_llm(
                    llm=llm,
                    retriever=retriever,
                    memory=memory,
                    return_source_documents=True,
                )

                full_text = " ".join([s["text"] for s in transcript_segments])

                st.session_state.qa_chain = qa_chain
                st.session_state.chat_history = []
                st.session_state.docs = split_docs
                st.session_state.raw_transcript_segments = transcript_segments
                st.session_state.chunk_count = len(split_docs)
                st.session_state.word_count = len(full_text.split())
                st.session_state.video_id = video_id
                st.success("✅ Knowledge base ready — start asking questions below!")


# ═══════════════════════════════════════════════════════════
#  STATS + SUMMARY
# ═══════════════════════════════════════════════════════════
if "docs" in st.session_state and st.session_state.docs:
    st.markdown(f"""
    <div class="stats-strip">
        <div class="stat-card">
            <div class="stat-icon">📦</div>
            <div>
                <div class="stat-value">{st.session_state.chunk_count}</div>
                <div class="stat-key">Chunks Indexed</div>
            </div>
        </div>
        <div class="stat-card">
            <div class="stat-icon">📝</div>
            <div>
                <div class="stat-value">~{st.session_state.word_count:,}</div>
                <div class="stat-key">Words Processed</div>
            </div>
        </div>
        <div class="stat-card">
            <div class="stat-icon">🗄️</div>
            <div>
                <div class="stat-value">FAISS</div>
                <div class="stat-key">Vector Store</div>
            </div>
        </div>
        <div class="stat-card">
            <div class="stat-icon">⚡</div>
            <div>
                <div class="stat-value">Groq LLM</div>
                <div class="stat-key">Inference Engine</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if st.button("📄 Generate Summary"):
        with st.spinner("Generating summary…"):
            llm = get_llm()
            words = " ".join([d.page_content for d in st.session_state.docs]).split()
            truncated_text = " ".join(words[:1500])
            summary_obj = llm.invoke(
                f"Summarize this YouTube video transcript in 5 clear sentences:\n{truncated_text}"
            )
            summary_result = summary_obj.content
        st.markdown(f"""
        <div class="summary-block">
            <div class="summary-label">📌 Video Summary</div>
            <p>{summary_result}</p>
        </div>
        """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════
#  CHAT SECTION
# ═══════════════════════════════════════════════════════════
if "qa_chain" in st.session_state and st.session_state.qa_chain:
    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="yt-card">', unsafe_allow_html=True)
    st.markdown('<div class="field-label">Ask a Question</div>', unsafe_allow_html=True)

    user_question = st.text_input(
        label="question",
        placeholder="What is the main idea discussed in this video?",
        label_visibility="collapsed",
        key="user_q",
    )
    ask_btn = st.button("▶ Ask AI")
    st.markdown("</div>", unsafe_allow_html=True)

    if ask_btn and user_question:
        with st.spinner("Thinking…"):
            llm = get_llm()
            processed_question = user_question

            if input_language != "English":
                translated = llm.invoke(
                    f"Translate this {input_language} question to English: {user_question}"
                )
                processed_question = translated.content
                st.info(f"🌐 Translated: {processed_question}")

            full_question = (
                f"You are an expert AI tutor answering questions about a YouTube video.\n"
                f"Use the provided context to answer helpfully and in detail.\n"
                f"Only say you don't know if the context has absolutely no relevant info.\n"
                f"Answer in {output_language}.\n\n"
                f"Question: {processed_question}"
            )

            result = st.session_state.qa_chain.invoke({"question": full_question})
            answer = result["answer"]
            sources = result["source_documents"]

        st.session_state.chat_history.append((user_question, answer))

        st.markdown(f"""
        <div class="answer-block">
            <div class="answer-meta">AI ANSWER</div>
            <p>{answer}</p>
        </div>
        """, unsafe_allow_html=True)

        if sources:
            st.markdown('<div class="chunks-label">📚 Source Chunks</div>', unsafe_allow_html=True)
            st.markdown('<div class="chunk-grid">', unsafe_allow_html=True)

            for i, doc in enumerate(sources[:3]):
                snippet = doc.page_content[:280].replace("<", "&lt;").replace(">", "&gt;")
                vid = doc.metadata.get("video_id", st.session_state.video_id)
                start_time = doc.metadata.get("start_time", 0)
                precise_time = find_most_relevant_timestamp(
                    doc.page_content, st.session_state.raw_transcript_segments
                )
                t = precise_time if precise_time is not None else start_time
                minutes = int(t // 60)
                seconds = int(t % 60)
                yt_link = f"https://www.youtube.com/watch?v={vid}&t={int(t)}s"

                st.markdown(f"""
                <div class="chunk-item">
                    <div class="chunk-num">▶ Chunk {i+1} of {len(sources[:3])}</div>
                    <div class="chunk-text">{snippet}…</div>
                    <a class="chunk-link" href="{yt_link}" target="_blank">▶ Jump to {minutes:02}:{seconds:02}</a>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("</div>", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════
#  CHAT HISTORY
# ═══════════════════════════════════════════════════════════
if "chat_history" in st.session_state and st.session_state.chat_history:
    st.markdown('<div class="chat-header">💬 Conversation History</div>', unsafe_allow_html=True)

    for q, a in st.session_state.chat_history:
        q_e = q.replace("<", "&lt;").replace(">", "&gt;")
        a_e = a.replace("<", "&lt;").replace(">", "&gt;")
        st.markdown(f"""
        <div class="msg-user"><div class="bubble">{q_e}</div></div>
        <div class="msg-ai">
            <div class="avatar">▶</div>
            <div class="bubble">{a_e}</div>
        </div>
        """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════
#  FOOTER
# ═══════════════════════════════════════════════════════════
st.markdown(
    '<div class="app-footer">VidMind · RAG · FAISS · Groq LLaMA · LangChain · Streamlit</div>',
    unsafe_allow_html=True,
)