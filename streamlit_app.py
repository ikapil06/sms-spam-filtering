"""Streamlit application for SMS spam classification.

This Streamlit app allows users to enter an SMS message and obtain a
classification result indicating whether the message is likely spam or
ham (legitimate).  It loads a pre‑trained text classification pipeline
saved by the `train_model.py` script and uses it to make predictions.  The
model file (`spam_classifier.joblib`) must be located in the same
directory as this script.

Instructions:
1. Ensure you have installed the dependencies listed in `requirements.txt`.
2. Train the model using `python train_model.py` if you have not already
   done so.  This will produce the `spam_classifier.joblib` file in your
   project directory.
3. Run this script with Streamlit by executing the command:
       streamlit run streamlit_app.py
   Streamlit will start a local web server and open a page in your web
   browser where you can interact with the app.

"""

import joblib
import streamlit as st


@st.cache_resource
def load_model(path: str):
    """Load the trained model from disk.

    Parameters
    ----------
    path : str
        Path to the joblib file containing the trained model.

    Returns
    -------
    sklearn.pipeline.Pipeline
        The loaded text classification pipeline.
    """
    return joblib.load(path)


def main():
    st.set_page_config(page_title="SMS Spam Detector", page_icon="📱")
    st.title("SMS Spam Detection")
    st.markdown(
        "This simple app uses a machine‑learning model trained on the SMS Spam Collection"
        " dataset【550771225180925†L15-L37】 to determine whether a given text message"
        " is spam or legitimate (ham). Enter a message below to classify it."
    )

    # Load the trained model
    model_path = "spam_classifier.joblib"
    try:
        model = load_model(model_path)
    except FileNotFoundError:
        st.error(
            f"Model file '{model_path}' not found. Please run the training script first or place "
            "the model file in this directory."
        )
        return

    # Input text box
    message = st.text_area("SMS message", "", height=150)

    if st.button("Classify"):
        if not message.strip():
            st.warning("Please enter a message to classify.")
        else:
            # Predict
            prediction = model.predict([message])[0]
            # Display result
            if prediction.lower() == "spam":
                st.error("🚫 The model predicts this message is SPAM.")
            else:
                st.success("✅ The model predicts this message is HAM (not spam).")


if __name__ == "__main__":
    main()