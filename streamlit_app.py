"""FinSight Streamlit demo.

  pip install streamlit
  streamlit run streamlit_app.py

Without a trained adapter (FINSIGHT_ADAPTER env var) the demo is honest:
it shows BM25 evidence and lets you execute a program you type / the
bundled example program, clearly labeled. It never fakes a model answer.
"""
import json
from pathlib import Path

import streamlit as st

from app import ask, health

st.set_page_config(page_title="FinSight", page_icon="📈", layout="wide")
st.title("📈 FinSight — Evidence-Grounded Financial Reasoning")
st.caption("Retrieves evidence → generates a reasoning program → "
           "safe executor computes the answer. The model never does "
           "arithmetic in free text.")

h = health()
if h["model_loaded"]:
    st.success(f"Model loaded: {h['adapter_path']}")
else:
    st.warning("No trained model loaded yet (set FINSIGHT_ADAPTER after "
               "Kaggle training). Demo mode: evidence retrieval + "
               "example program execution only, clearly labeled.")

sample = json.loads(Path(__file__).with_name("examples")
                    .joinpath("sample_report.json").read_text())

question = st.text_input("Question", sample["question"])
with st.expander("Report context (editable JSON: pre_text, post_text, table)"):
    context_text = st.text_area("context", json.dumps(
        {k: sample[k] for k in ("pre_text", "post_text", "table")}, indent=2),
        height=260)
program = st.text_input(
    "Program (optional - leave empty to use the model when loaded; "
    "prefilled with the example's gold program for demo execution)",
    sample["example_program"])

if st.button("Analyze", type="primary"):
    try:
        ctx = json.loads(context_text)
    except json.JSONDecodeError as e:
        st.error(f"Invalid context JSON: {e}")
        st.stop()
    result = ask(question, ctx.get("pre_text"), ctx.get("post_text"),
                 ctx.get("table"), program=program or None)
    st.info(f"Status: **{result['status']}** — {result['note']}")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Retrieved evidence")
        for e in result["evidence"]:
            st.markdown(f"**{e['id']}** ({e['kind']}, score {e['score']})  \n{e['text']}")
    with col2:
        st.subheader("Reasoning program & answer")
        st.code(result["program"] or "(none - model not trained)", language="text")
        for line in result["trace"]:
            st.text(line)
        if result["answer"] is not None:
            st.metric("Executed answer", result["answer"])
        if result.get("execution_error"):
            st.error(result["execution_error"])
