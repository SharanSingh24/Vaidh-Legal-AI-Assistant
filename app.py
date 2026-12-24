"""Local app: streamlit run app.py"""
import json
from pathlib import Path

import fitz
import streamlit as st

import matters
import search
import task1

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Lawyer assistant", layout="wide")
st.title("Lawyer assistant (assessment prototype)")

matter = st.sidebar.selectbox("Client folder", ["matter-a", "matter-b"])
if st.session_state.get("matter") != matter:  # drop everything from the previous client
    st.session_state.clear()
    st.session_state["matter"] = matter
tab_docs, tab_search, tab_compare, tab_meet = st.tabs(
    ["Documents", "Legal search", "Compare and claims", "Meeting minutes"])

with tab_docs:
    records = json.loads((ROOT / "artifacts/task1/documents.json").read_text(encoding="utf-8"))
    mine = [r for r in records if r["matter_id"] in (matter, "shared")]
    pick = st.selectbox("File and version", range(len(mine)),
                        format_func=lambda i: f"{mine[i]['document_id']} ({mine[i]['version_id']})")
    r = mine[pick]
    newer = [x for x in mine if x["document_id"] == r["document_id"]
             and x["version_id"] > r["version_id"]]
    if newer:
        st.warning(f"A newer copy exists: {newer[-1]['version_id']}. This is the old original.")
    left, right = st.columns(2)
    with fitz.open(ROOT / r["path"]) as pdf:
        left.image(pdf[r["page"] - 1].get_pixmap(dpi=110).tobytes("png"))
    right.caption(f"method: {r['method']} | page {r['page']} | aliases: {r['aliases']}")
    right.text_area("Extracted text", r["text"], height=350)
    right.dataframe(task1.entities(r["text"]))

with tab_search:
    question = st.text_area("Question", search.petition_question() if matter == "matter-a" else "")
    a, b, c = st.columns(3)
    filters = {"court": a.text_input("Court (exact)") or None,
               "decision_date_to": b.text_input("Decided on or before (YYYY-MM-DD)") or None,
               "document_type": c.selectbox("Type", ["", "judgment", "statute"]) or None}
    fail = st.checkbox("Simulate model failure")
    if st.button("Search") and question.strip():
        out = matters.research(matter, question, filters, fail=fail)
        if out["status"] != "ok":
            st.error(f"Limited result: {out['method']}. {out['error']}")
        st.caption(f"method: {out['method']} | from cache: {out['cached']}")
        if not out["results"]:
            st.info("The supplied sources cannot answer this: nothing passed the filters.")
        else:
            ans = matters.answer(out["results"])
            st.subheader("May help or give context")
            st.write(ans["may_help_or_context"] or "None found.")
            st.subheader("May limit the claim")
            st.write(ans["may_limit"] or "None found in these passages.")
            st.caption(ans["note"])
            for n, x in enumerate(out["results"], 1):
                with st.expander(f"[{n}] {x['title'][:100]}"):
                    st.caption(f"{x['court']} | {x['decision_date']} | {x['document_id']} "
                               f"{x['start']}-{x['end']}")
                    st.write(x["text"])

with tab_compare:
    replies = [d["version_id"] for d in matters.documents(matter)
               if d["document_id"].endswith("response")]
    if matter == "matter-a":
        version = st.selectbox("Reply version", replies, index=len(replies) - 1)
        for row in matters.compare(matter, version):
            st.markdown(f"**{row['topic']}**: {row['status']}")
            x, y = st.columns(2)
            for column, side, name in ((x, "petition_says", "Petition"), (y, "reply_says", "Reply")):
                s = row[side]
                column.write(f"{name}: {s['text']}  \n_{s['source']}_" if s else f"{name}: not stated")
        path = ROOT / "artifacts/task4/claim_checks.json"
        if path.exists():
            st.subheader("Claim checks")
            st.dataframe(json.loads(path.read_text(encoding="utf-8")))
    else:
        st.write("Amounts and dates stated in this client's files:")
        st.dataframe(matters.compare_text(matter))

with tab_meet:
    if matter not in matters.MEETINGS:
        st.info("No meeting belongs to this client folder.")
    elif st.button("Generate minutes with the fine-tuned model"):
        try:
            for role, items in matters.minutes(matter).items():
                st.subheader(role.replace("_", " ").title())
                st.dataframe(items)
        except Exception as error:
            st.error(f"Minutes unavailable: {type(error).__name__}: {error}")
