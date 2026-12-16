"""Zero-shot sentiment with an LLM (Gemini), for comparison with the trained model.

Run: GEMINI_API_KEY=... streamlit run app/llm_app.py
"""
import os

import streamlit as st
import google.generativeai as genai

# ----------------------
# GEMINI API CONFIG
# ----------------------
key = os.environ.get("GEMINI_API_KEY")
if not key:
    st.error("Set the GEMINI_API_KEY environment variable to use this app.")
    st.stop()
genai.configure(api_key=key)

def get_completion(prompt, model="gemini-2.0-flash"):
    model = genai.GenerativeModel(
        model,
        generation_config=genai.GenerationConfig(
            temperature=0
        )
    )
    response = model.generate_content(prompt)
    return response.text


# ----------------------
# STREAMLIT UI
# ----------------------
st.title("📝 Product Review Sentiment Analyzer")

st.write("Enter a product review; the app will detect sentiment and explain why.")

review = st.text_area("Enter Review:", height=150)

if st.button("Analyze Sentiment"):
    if review.strip() == "":
        st.warning("Please enter a review.")
    else:
        prompt = f"""
        Act as a product review analyst.
        If the review is not in English, translate it to English first.
        Then ONLY return:

        Review: <translated review>
        why: <reason>

        Make sure Review contains only: Positive, Negative or Neutral.

        Review input:
        '''{review}'''
        """

        response = get_completion(prompt)

        # ----------------------
        # PARSE OUTPUT
        # ----------------------
        sentiment = ""
        reason = ""

        try:
            for line in response.split("\n"):
                if line.lower().startswith("review"):
                    sentiment = line.split(":", 1)[1].strip()
                if line.lower().startswith("why"):
                    reason = line.split(":", 1)[1].strip()
        except Exception:
            sentiment = "Error parsing model output"
            reason = response

        # ----------------------
        # DISPLAY OUTPUT BOXES
        # ----------------------
        st.subheader("📌 Sentiment")
        st.success(sentiment)

        st.subheader("📌 Reason")
        st.info(reason)
