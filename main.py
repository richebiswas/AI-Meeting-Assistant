"""VideoMind AI — Upgraded Streamlit Dashboard with Diarization, 6-Part Intelligence,
Re-ranked Timestamp-Cited RAG, and Persistent Meeting History.
"""

import os
import tempfile

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from core.database import (
    delete_meeting,
    get_database_backend,
    init_db,
    list_meetings,
    search_meetings,
)
from core.rag_engine import ask_question
from pipeline import rename_speakers, reopen_meeting, run_pipeline

st.set_page_config(page_title="VideoMind AI", page_icon="🎥", layout="wide")

init_db()

# ---------- Session State ----------
if "result" not in st.session_state:
    st.session_state.result = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("## 🎥 VideoMind AI")
    st.caption(f"DB Backend: `{get_database_backend()}`")
    st.divider()

    st.markdown("### New Meeting / Video")
    mode = st.radio("Input Mode", ["URL / Path", "Upload File"], horizontal=True)
    source = ""
    uploaded = None
    if mode == "URL / Path":
        source = st.text_input("YouTube URL or local file path", placeholder="Paste URL or path...")
    else:
        uploaded = st.file_uploader("Upload audio/video", type=["mp3", "mp4", "m4a", "wav", "webm"])

    language = st.selectbox("Transcript Language", ["english", "hinglish"])

    with st.expander("RAG & Diarization Settings"):
        chunk_size = st.slider("RAG Chunk Size (chars)", min_value=250, max_value=1500, value=500, step=50)
        chunk_overlap = st.slider("Chunk Overlap (chars)", min_value=0, max_value=300, value=50, step=25)
        num_speakers = st.number_input("Expected Speakers (0 = auto)", min_value=0, max_value=10, value=0)

    run_clicked = st.button("✨ Process Meeting", type="primary", use_container_width=True)

    if run_clicked:
        if mode == "URL / Path" and not source.strip():
            st.error("Please enter a video URL or file path.")
        elif mode == "Upload File" and uploaded is None:
            st.error("Please upload an audio or video file.")
        else:
            temp_path = None
            try:
                if uploaded is not None:
                    suffix = os.path.splitext(uploaded.name)[1]
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
                        f.write(uploaded.getbuffer())
                        temp_path = f.name
                    src = temp_path
                else:
                    src = source.strip()

                with st.spinner("Processing audio, diarization, intelligence, and RAG index..."):
                    st.session_state.result = run_pipeline(
                        src,
                        language=language,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                        num_speakers=int(num_speakers) if num_speakers > 0 else None,
                    )
                    st.session_state.chat_history = []
                st.success("Meeting processed and saved!")
            except Exception as e:
                st.error(f"Pipeline failed: {e}")
            finally:
                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)

    st.divider()
    st.markdown("### 📚 Saved Meetings")
    saved_meetings = list_meetings(limit=20)
    if not saved_meetings:
        st.caption("No saved meetings yet.")
    else:
        for m in saved_meetings:
            col_open, col_del = st.columns([4, 1])
            label = f"{m['title'][:28]}..." if len(m["title"]) > 28 else m["title"]
            if col_open.button(f"📄 {label}", key=f"open_{m['meeting_id']}", use_container_width=True):
                loaded = reopen_meeting(m["meeting_id"])
                if loaded:
                    st.session_state.result = loaded
                    st.session_state.chat_history = []
                    st.rerun()
            if col_del.button("🗑️", key=f"del_{m['meeting_id']}"):
                delete_meeting(m["meeting_id"])
                if st.session_state.result and st.session_state.result.get("meeting_id") == m["meeting_id"]:
                    st.session_state.result = None
                st.rerun()


# ---------- Main Area ----------
tab_main, tab_search = st.tabs(["📊 Active Meeting", "🔎 Search Across All Meetings"])

with tab_search:
    st.subheader("Search Across All Saved Meetings")
    cross_q = st.text_input("Search keywords or semantic concepts across all meetings")
    cross_spk = st.text_input("Optional speaker filter (e.g., Speaker 2 or Alice)")
    if cross_q.strip():
        hits = search_meetings(cross_q.strip(), speaker=cross_spk.strip() or None)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### 🗂️ Database Keyword Matches")
            if not hits["sql_matches"]:
                st.info("No exact keyword matches in saved meetings.")
            for m in hits["sql_matches"]:
                with st.container(border=True):
                    st.markdown(f"**{m['title']}**")
                    st.caption(f"ID: `{m['meeting_id']}` | Uploaded: {m['upload_date']}")
                    st.write(m["summary_preview"])
        with c2:
            st.markdown("#### 🧠 Semantic Transcript Matches (ChromaDB)")
            if not hits["semantic_matches"]:
                st.info("No semantic vector matches found.")
            for s in hits["semantic_matches"]:
                with st.container(border=True):
                    st.markdown(f"**{s['meeting_title'] or s['meeting_id']}** · `[{s['timestamp']}]` · `{s['speaker']}`")
                    st.caption(f"Relevance score: {s['relevance_score']}")
                    st.write(s["excerpt"])

with tab_main:
    result = st.session_state.result
    if result is None:
        st.title("🎥 VideoMind AI — Meeting Intelligence")
        st.info(
            "Process a new YouTube URL / audio file or reopen a saved meeting from the sidebar.\n\n"
            "Includes: **Speaker Diarization & Renaming**, **Structured Summaries**, "
            "**6-Part Meeting Intelligence**, **Re-ranked Timestamp-Cited RAG**, and **PostgreSQL History**."
        )
    else:
        st.title(result["title"])
        st.caption(
            f"Meeting ID: `{result.get('meeting_id', 'unsaved')}` · "
            f"Engine: `{result.get('engine', 'Whisper')}` · "
            f"Speakers detected: `{len(result.get('speakers', []))}`"
        )

        t_sum, t_intel, t_trans, t_chat = st.tabs(
            ["📋 Summary", "🧠 Meeting Intelligence", "🎙️ Diarized Transcript & Speakers", "💬 Agentic RAG Chat"]
        )

        with t_sum:
            st.markdown(result["summary"])

        with t_intel:
            c1, c2 = st.columns(2)
            with c1:
                with st.container(border=True):
                    st.markdown("#### 📌 Key Points")
                    st.write(result.get("key_points", ""))
                with st.container(border=True):
                    st.markdown("#### ✅ Action Items")
                    st.write(result.get("action_items", ""))
                with st.container(border=True):
                    st.markdown("#### 📅 Deadlines")
                    st.write(result.get("deadlines", ""))
            with c2:
                with st.container(border=True):
                    st.markdown("#### 🔑 Decisions")
                    st.write(result.get("key_decisions", ""))
                with st.container(border=True):
                    st.markdown("#### ❓ Open Questions")
                    st.write(result.get("open_questions", ""))
                with st.container(border=True):
                    st.markdown("#### 🔄 Follow-ups")
                    st.write(result.get("follow_ups", ""))

        with t_trans:
            st.info(
                "Speaker diarization identifies distinct voices automatically (Speaker 1, Speaker 2, ...). "
                "It does not know real identities — rename speakers below."
            )
            speakers = result.get("speakers", [])
            speaker_map = dict(result.get("speaker_map") or {s: s for s in speakers})

            if speakers:
                with st.form("rename_speakers_form"):
                    cols = st.columns(min(4, max(1, len(speakers))))
                    new_map = {}
                    for idx, spk in enumerate(speakers):
                        with cols[idx % len(cols)]:
                            new_map[spk] = st.text_input(
                                f"Rename {spk}",
                                value=speaker_map.get(spk, spk),
                                key=f"spk_{result.get('meeting_id')}_{spk}",
                            )
                    if st.form_submit_button("Save Speaker Names"):
                        updated = rename_speakers(result["meeting_id"], new_map)
                        if updated:
                            st.session_state.result = updated
                            st.success("Speaker names updated in database and vector store!")
                            st.rerun()

            segments = result.get("segments") or []
            if segments:
                df_seg = pd.DataFrame(
                    [
                        {
                            "Timestamp": s.get("timestamp", "00:00"),
                            "Speaker": s.get("speaker", s.get("speaker_id", "Speaker 1")),
                            "Transcript": s.get("text", ""),
                        }
                        for s in segments
                    ]
                )
                st.dataframe(df_seg, use_container_width=True, hide_index=True)

            st.download_button(
                "⬇ Download Diarized Transcript",
                data=result["transcript"],
                file_name=f"{result.get('meeting_id', 'meeting')}_transcript.txt",
                mime="text/plain",
            )

        with t_chat:
            spk_options = ["All Speakers"] + [
                (result.get("speaker_map") or {}).get(s, s) for s in result.get("speakers", [])
            ]
            selected_spk = st.selectbox("Filter retrieval by speaker (metadata filter)", spk_options)
            active_spk = None if selected_spk == "All Speakers" else selected_spk

            for entry in st.session_state.chat_history:
                role, msg = entry[0], entry[1]
                cites = entry[2] if len(entry) > 2 else []
                trace = entry[3] if len(entry) > 3 else []
                with st.chat_message(role):
                    st.write(msg)
                    if trace:
                        with st.expander("🤖 Agent Trace"):
                            steps = " → ".join(s.get("step", "?") for s in trace)
                            st.caption(steps)
                            st.json(trace)
                    if cites:
                        with st.expander("📚 Source Citations"):
                            for c in cites:
                                st.markdown(f"- **[{c['timestamp']}] {c['speaker']}** (score `{c['combined_score']}`): {c['text']}")

            question = st.chat_input("Ask a question (e.g., 'What did Speaker 2 promise to complete?')")
            if question:
                st.session_state.chat_history.append(("user", question, [], []))
                with st.chat_message("user"):
                    st.write(question)

                with st.chat_message("assistant"):
                    with st.spinner("Agent routing, retrieving, grading, and verifying citations..."):
                        try:
                            details = ask_question(
                                result["rag_chain"],
                                question,
                                speaker=active_spk,
                                return_details=True,
                            )
                            answer = details["answer"]
                            cites = details.get("citations", [])
                            trace = details.get("agent_trace", [])
                        except Exception as e:
                            answer = f"Error: {e}"
                            cites = []
                            trace = []
                        st.write(answer)
                        if trace:
                            with st.expander("🤖 Agent Trace"):
                                steps = " → ".join(s.get("step", "?") for s in trace)
                                st.caption(steps)
                                st.json(trace)
                        if cites:
                            with st.expander("📚 Source Citations"):
                                for c in cites:
                                    st.markdown(f"- **[{c['timestamp']}] {c['speaker']}** (score `{c['combined_score']}`): {c['text']}")
                st.session_state.chat_history.append(("assistant", answer, cites, trace))
