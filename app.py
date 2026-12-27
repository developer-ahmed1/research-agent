import streamlit as st

from agent import DEPTHS, research

st.set_page_config(page_title="Research Desk", page_icon="🔎", layout="centered")

st.markdown("""
<style>
.hero {background: linear-gradient(135deg,#1E2257,#3D46A8); color:#fff;
       padding:2.2rem 2rem; border-radius:20px; margin-bottom:1.5rem;}
.hero h1 {color:#fff; margin:0; padding:0; font-size:2.4rem;}
.hero p {margin:.6rem 0 0; color:#DADDFB; font-size:1.05rem;}
</style>
<div class="hero">
  <h1>Research Desk</h1>
  <p>Give me a topic. I'll search the web and write you a report with sources.</p>
</div>
""", unsafe_allow_html=True)


def saved_key() -> str:
    try:
        return st.secrets["GEMINI_API_KEY"]
    except (KeyError, FileNotFoundError):
        return ""


st.session_state.setdefault("history", [])

with st.sidebar:
    st.header("Settings")
    api_key = saved_key() or st.text_input(
        "Gemini API key", type="password", help="Get a free key in Google AI Studio.")
    depth = st.segmented_control("Report depth", list(DEPTHS), default="Standard") or "Standard"
    if st.session_state.history:
        st.header("Past reports")
        for i, item in enumerate(st.session_state.history):
            if st.button(item["topic"][:40], key=f"old{i}", width="stretch"):
                st.session_state.current = item

EXAMPLES = ["AI agents in mobile apps", "Solar energy in Pakistan", "Flutter vs React Native in 2026"]


def use_example():
    if st.session_state.example:
        st.session_state.topic = st.session_state.example


st.pills("Try an example", EXAMPLES, key="example", on_change=use_example)

with st.form("ask"):
    topic = st.text_area("Research topic", key="topic", max_chars=300,
                         placeholder="e.g. How is AI changing education?")
    go = st.form_submit_button("Write report", type="primary", width="stretch")

if go:
    if not api_key:
        st.warning("Add your Gemini API key in the sidebar first.")
    elif not topic.strip():
        st.warning("Type a topic first.")
    else:
        with st.status("Researching. This can take a few minutes...") as status:
            try:
                result = research(topic.strip(), depth, api_key,
                                  on_model=lambda m: st.write(f"Working with {m}"))
                st.session_state.current = result
                st.session_state.history.insert(0, result)
                status.update(label="Report ready", state="complete")
            except Exception as error:
                status.update(label="Could not finish", state="error", expanded=True)
                st.error(str(error))
                result = None
        if result:
            st.rerun()

current = st.session_state.get("current")
if current:
    st.caption(f"Written by {current['model']} from {len(current['sources'])} search results")
    report_tab, sources_tab = st.tabs(["Report", "Sources"])
    with report_tab:
        with st.container(border=True):
            st.markdown(current["report"])
    with sources_tab:
        st.write("Pages the search returned. Check important facts yourself.")
        for url, title in current["sources"].items():
            st.markdown(f"- [{title}]({url})")
    st.download_button("Download report", current["report"], "report.md",
                       "text/markdown", width="stretch")
else:
    st.info("Your report will appear here.")
