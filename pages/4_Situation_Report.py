import streamlit as st

from src.agent.llm_provider import provider_name
from src.agent.render import to_markdown
from src.agent.report_agent import generate_report
from src.ui.components import current_bundle, not_fetched_note, sidebar

port = sidebar()
bundle, fetched = current_bundle(port)
not_fetched_note(fetched)
key = f"report_{port}"
label = "Write report" if provider_name() != "none" else "Build report"
if st.button(label, type="primary", icon=":material/edit_document:"):
    with st.spinner("Writing and checking the report"):
        res = generate_report(bundle)
        st.session_state[key] = (to_markdown(res, bundle), res)
if key not in st.session_state:
    st.title(f"{port}: situation report")
    st.write("The report explains the forecast and risk index already calculated, and links every outside fact to its source.")
    if provider_name() == "none":
        st.caption("No language model is set up, so a fixed template is used. See LLM_PROVIDER in .env.example.")
else:
    md, res = st.session_state[key]
    if res.author == "template" and provider_name() != "none":
        st.warning(res.note + " A fixed template was used instead.", icon=":material/rule:")
        if res.rejected_problems:
            with st.expander("What the check found"):
                st.write("\n".join(f"- {p}" for p in res.rejected_problems))
    st.markdown(md)
    st.download_button("Download as Markdown", md, f"{port.lower().replace(' ', '_')}_{bundle['generated_at'][:10]}.md", icon=":material/download:")
