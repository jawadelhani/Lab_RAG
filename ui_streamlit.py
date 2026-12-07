"""Streamlit front end. Run: python -m streamlit run ui_streamlit.py --server.address 127.0.0.1"""
import requests
import streamlit as st

API = "http://127.0.0.1:8000"

st.set_page_config(page_title="Local RAG Lab", layout="wide")
st.title("Local RAG with Ollama + LangChain")


def call(method, path, **kw):
    try:
        r = requests.request(method, API + path, timeout=600, **kw)
    except requests.ConnectionError:
        st.error("Cannot reach the backend. Start uvicorn on port 8000.")
        st.stop()
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail", r.text)
        except Exception:
            detail = r.text
        st.error(f"{r.status_code}: {detail}")
        st.stop()
    return r.json()


# ------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("1. Source PDF")
    upload = st.file_uploader("Choose a local PDF", type="pdf")
    if st.button("Index PDF", disabled=upload is None):
        with st.spinner("Extracting, embedding and indexing..."):
            res = call("POST", "/index",
                       files={"file": (upload.name, upload.getvalue(), "application/pdf")})
        st.success(f"Indexed {res['filename']}: {res['passages']} passages")
    s = call("GET", "/status")
    if s["indexed"]:
        st.caption(f"Active: **{s['filename']}** ({s['passages']} passages)")
        st.caption(f"Embeddings: {s['embed_model']} | Chat: {s['chat_model']}")
    else:
        st.caption("No active index yet.")

    st.header("2. Retrieval")
    k = st.slider("Passages", 1, 10, 4)
    bonus = st.checkbox("Bonus: hybrid / MMR")
    mode, mmr, weight = "dense", False, 0.7
    if bonus:
        mode = st.selectbox("Search mode", ["hybrid", "dense"])
        mmr = st.checkbox("Diversify with MMR", value=True, disabled=mode != "hybrid")
        weight = st.slider("MMR weight (1 = hybrid ranking)", 0.0, 1.0, 0.7, 0.05,
                           disabled=not (mmr and mode == "hybrid"))

# ---------------------------------------------------------------------- main
question = st.text_input("Question", placeholder="Why does the Transformer decoder mask future positions?")
output = st.radio("Output", ["Passages only", "Answer with sources"], horizontal=True)

if st.button("Run", type="primary", disabled=not question.strip()):
    body = {"question": question, "mode": mode, "k": k, "mmr": mmr, "weight": weight}
    if output == "Passages only":
        with st.spinner("Retrieving..."):
            res = call("POST", "/retrieve", json=body)
        cited = set()
    else:
        with st.spinner("Retrieving and generating (a small CPU model can be slow)..."):
            res = call("POST", "/ask", json=body)
        cited = set(res.get("citations", []))
        st.subheader("Answer")
        st.write(res["answer"])
        label = {"answered": "Answered with valid citations", "abstained": "Model abstained",
                 "rejected": "Rejected output"}[res["status"]]
        st.caption(f"Status: **{label}**" + (f" - {res['reason']}" if res.get("reason") else ""))

    run = res["run"]
    st.caption(f"Run: mode={run['mode']} mmr={run['mmr']} weight={run['weight']} k={run['k']}")
    st.caption(f"Candidate IDs in hybrid/dense order: {run['candidate_ids']}")
    pages = {(r["filename"], r["page"]) for r in res["results"]}
    st.subheader(f"Evidence ({len(res['results'])} passages, {len(pages)} distinct file/page pairs)")
    for r in res["results"]:
        mark = " - cited" if r["source_id"] in cited else ""
        with st.expander(f"[{r['source_id']}] {r['filename']} p.{r['page']}  "
                         f"(base rank {r['base_rank']}, score {r['score']}){mark}", expanded=True):
            st.write(r["excerpt"])
