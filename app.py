"""Run with: streamlit run app.py"""
import streamlit as st

st.set_page_config(page_title="Chokepoint early warning", page_icon=":material/sailing:", layout="wide")

st.navigation([
    st.Page("pages/1_Overview.py", title="Overview", icon=":material/public:", default=True),
    st.Page("pages/2_Traffic_Forecast.py", title="Traffic forecast", icon=":material/show_chart:"),
    st.Page("pages/3_Risk_Evidence.py", title="Risk and evidence", icon=":material/fact_check:"),
    st.Page("pages/4_Situation_Report.py", title="Situation report", icon=":material/article:"),
    st.Page("pages/5_Model_and_Data_Health.py", title="Model and data health", icon=":material/monitor_heart:"),
]).run()
