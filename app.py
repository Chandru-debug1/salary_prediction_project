import streamlit as st
import pandas as pd
import pickle

# -----------------------------
# Load ML Model
# -----------------------------
@st.cache_resource
def load_model():
    with open("salary_prediction_model.pkl", "rb") as f:
        model = pickle.load(f)
    return model

model = load_model()


# -----------------------------
# Load Dataset for Charts
# -----------------------------
@st.cache_data
def load_data():
    return pd.read_csv("Jobs_NYC_Postings.csv")

df = load_data()


# -----------------------------
# App Title
# -----------------------------
st.title("💼 Salary Range Prediction System")

st.write("Predict the **minimum and maximum salary** for a job posting.")


# -----------------------------
# User Inputs
# -----------------------------
st.header("Enter Job Details")

agency = st.text_input("Agency")

business_title = st.text_input("Business Title")

job_category = st.text_input("Job Category")

career_level = st.selectbox(
    "Career Level",
    ["Entry Level", "Experienced", "Manager", "Executive"]
)

employment_type = st.selectbox(
    "Full-Time / Part-Time",
    ["F", "P"]
)

location = st.text_input("Work Location")


# -----------------------------
# Prediction Button
# -----------------------------
if st.button("Predict Salary"):

    if agency == "" or business_title == "" or job_category == "" or location == "":
        st.warning("⚠️ Please fill in all fields before predicting.")
    
    else:

        input_data = pd.DataFrame([{
            "Agency": agency,
            "Business Title": business_title,
            "Job Category": job_category,
            "Career Level": career_level,
            "Full-Time/Part-Time indicator": employment_type,
            "Work Location 1": location
        }])

        try:
            prediction = model.predict(input_data)

            min_salary = min(prediction[0])
            max_salary = max(prediction[0])

            st.success(
                f"💰 Predicted Salary Range: ${int(min_salary):,} - ${int(max_salary):,}"
            )

        except Exception as e:
            st.error("Prediction failed. Please check your inputs.")
            st.write(e)


# -----------------------------
# Salary Distribution Chart
# -----------------------------
st.divider()

st.subheader("📊 Salary Distribution")

st.bar_chart(df["Salary Range From"])


# -----------------------------
# Average Salary by Job Category
# -----------------------------
st.subheader("📊 Average Salary by Job Category")

avg_salary = df.groupby("Job Category")["Salary Range From"].mean()

st.bar_chart(avg_salary)