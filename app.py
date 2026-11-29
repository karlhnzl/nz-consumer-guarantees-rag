from pathlib import Path
import os
import streamlit as st
from rag import ACT_URL, SOURCE, ask_ollama, build_messages, extract_chunks, format_reply, retrieve

PDF = Path(__file__).parent / "data" / "consumer-guarantees-act-2026-01-24.pdf"
st.set_page_config(page_title="NZ Consumer Guarantees Assistant", page_icon="⚖️")
st.title("NZ Consumer Guarantees Assistant")
st.caption("Ask a question about consumer goods or services in New Zealand.")
st.info("General information only, not legal advice. Based on the supplied Act as at 24 January 2026; check the current law and seek advice for your situation.")

@st.cache_resource
def load_document():
    return extract_chunks(PDF)

with st.sidebar:
    st.header("Local model")
    model = st.text_input("Ollama model", value=os.environ.get("OLLAMA_MODEL", "qwen3.5:4b"))
    base_url = st.text_input("Ollama address", value=os.environ.get("OLLAMA_HOST", "http://localhost:11434"))
    st.caption("Your question and retrieved passages are sent to this Ollama address. Keep the default for local use.")
    st.header("Source")
    st.write(SOURCE)
    st.markdown(f"[Check the current Act]({ACT_URL})")
    st.caption("Page numbers refer to the physical pages of the included PDF. Retrieval is keyword-based and can miss relevant provisions.")
    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(format_reply(message["content"], message.get("show_disclaimer", False)) if message["role"] == "assistant" else message["content"])
        if message.get("sources"):
            with st.expander("Retrieved passages"):
                for source in message["sources"]:
                    st.markdown(f"**PDF page {source.page}**")
                    st.text(source.text)

if question := st.chat_input("For example: What can I do if a product is faulty?"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching the Act and asking your local model..."):
                chunks = load_document()
                previous_questions = [m["content"] for m in st.session_state.messages[:-1] if m["role"] == "user"]
                query = " ".join(previous_questions[-1:] + [question])
                sources = retrieve(query, chunks)
                if not sources:
                    answer = "I couldn't find a relevant passage in the supplied Act. Try rephrasing or check the current Act linked in the sidebar."
                else:
                    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages[:-1]]
                    answer = ask_ollama(base_url, model, build_messages(question, history, sources))
            show_disclaimer = not any(m["role"] == "assistant" for m in st.session_state.messages)
            st.markdown(format_reply(answer, show_disclaimer))
            if sources:
                with st.expander("Retrieved passages"):
                    for source in sources:
                        st.markdown(f"**PDF page {source.page}**")
                        st.text(source.text)
            st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources, "show_disclaimer": show_disclaimer})
        except (RuntimeError, ValueError, OSError) as exc:
            st.error(str(exc))
