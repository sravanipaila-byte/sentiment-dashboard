import streamlit as st
import pandas as pd
from transformers import pipeline

# Load Hugging Face sentiment model
sentiment_analyzer = pipeline("sentiment-analysis")

st.set_page_config(page_title="Sentiment Analysis Dashboard", layout="wide")

st.title("📊 Real-Time Sentiment Analysis Dashboard")

# Initialize session state for storing chat data
if "chat_data" not in st.session_state:
    st.session_state.chat_data = []

# Input section
st.subheader("💬 Enter a Chat Message")
with st.form("chat_form"):
    student_id = st.text_input("Student/Customer ID")
    message = st.text_area("Chat Message")
    submitted = st.form_submit_button("Analyze Sentiment")

    if submitted and message:
        result = sentiment_analyzer(message)[0]
        sentiment = result['label']
        score = round(result['score'], 2)
        st.session_state.chat_data.append({
            "Student ID": student_id,
            "Message": message,
            "Sentiment": sentiment,
            "Confidence": score
        })
        st.success(f"Sentiment: {sentiment} (Confidence: {score})")

# Convert chat data to DataFrame
if st.session_state.chat_data:
    df = pd.DataFrame(st.session_state.chat_data)

    st.subheader("📋 Analyzed Messages")
    st.dataframe(df, use_container_width=True)

    # Sentiment distribution chart
    st.subheader("📈 Sentiment Distribution")
    sentiment_counts = df["Sentiment"].value_counts()
    st.bar_chart(sentiment_counts)

    # Metrics
    st.subheader("📌 Summary Metrics")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Messages", len(df))
    col2.metric("Positive", (df["Sentiment"] == "POSITIVE").sum())
    col3.metric("Negative", (df["Sentiment"] == "NEGATIVE").sum())

st.caption("Built with ❤️ using Streamlit & Hugging Face Transformers")
