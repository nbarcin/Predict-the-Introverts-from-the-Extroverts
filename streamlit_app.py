import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Introvert vs Extrovert Prediction",
    page_icon="🧠",
    layout="centered"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "final_model_gradient.pkl")
FEATURES_PATH = os.path.join(BASE_DIR, "model_features_introextro.pkl")


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    features = joblib.load(FEATURES_PATH)
    return model, features


def build_features(
    time_spent_alone,
    stage_fear,
    social_event_attendance,
    going_outside,
    drained_after_socializing,
    friends_circle_size,
    post_frequency
):
    df = pd.DataFrame([{
        "Time_spent_Alone": time_spent_alone,
        "Stage_fear": stage_fear,
        "Social_event_attendance": social_event_attendance,
        "Going_outside": going_outside,
        "Drained_after_socializing": drained_after_socializing,
        "Friends_circle_size": friends_circle_size,
        "Post_frequency": post_frequency
    }])

    # Feature engineering used in training
    df["Social_score"] = (
        df["Social_event_attendance"] +
        df["Going_outside"] +
        df["Friends_circle_size"]
    )

    df["Isolation_score"] = (
        df["Time_spent_Alone"] +
        df["Drained_after_socializing"]
    )

    # Log transform
    for col in ["Time_spent_Alone", "Post_frequency"]:
        if col in df.columns:
            df[col] = np.log1p(df[col])

    return df


def main():
    st.title("🧠 Introvert vs Extrovert Prediction")
    st.write(
        "This app predicts whether a person is more likely to be an "
        "**Introvert** or an **Extrovert** based on behavioral patterns."
    )

    try:
        model, feature_names = load_artifacts()
    except FileNotFoundError as e:
        st.error(f"Model file not found: {e}")
        st.stop()
    except Exception as e:
        st.error(f"Failed to load model artifacts: {e}")
        st.stop()

    with st.sidebar:
        st.header("Input Features")

        time_spent_alone = st.slider("Time Spent Alone", 0.0, 11.0, 5.0, 0.1)

        stage_fear_label = st.selectbox("Stage Fear", ["No", "Yes"])
        stage_fear = 1 if stage_fear_label == "Yes" else 0

        social_event_attendance = st.slider("Social Event Attendance", 0.0, 10.0, 5.0, 0.1)
        going_outside = st.slider("Going Outside", 0.0, 7.0, 3.0, 0.1)

        drained_label = st.selectbox("Drained After Socializing", ["No", "Yes"])
        drained_after_socializing = 1 if drained_label == "Yes" else 0

        friends_circle_size = st.slider("Friends Circle Size", 0.0, 15.0, 5.0, 0.1)
        post_frequency = st.slider("Post Frequency", 0.0, 10.0, 3.0, 0.1)

    input_df = build_features(
        time_spent_alone,
        stage_fear,
        social_event_attendance,
        going_outside,
        drained_after_socializing,
        friends_circle_size,
        post_frequency
    )

    # Align with saved training features
    input_df = input_df.reindex(columns=feature_names, fill_value=0)

    st.subheader("Prepared Model Input")
    st.dataframe(input_df)

    if st.button("Predict"):
        try:
            if hasattr(model, "predict_proba"):
                probability = float(model.predict_proba(input_df)[0][1])
                prediction = int(probability >= 0.5)
            else:
                prediction = int(model.predict(input_df)[0])
                probability = None
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            st.stop()

        st.subheader("Prediction Result")

        if prediction == 1:
            st.success("Prediction: Extrovert")
        else:
            st.info("Prediction: Introvert")

        if probability is not None:
            st.metric("Extrovert Probability", f"{probability:.2%}")
            st.metric("Introvert Probability", f"{1 - probability:.2%}")


if __name__ == "__main__":
    main()