# app.py

import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import mlflow.sklearn

# -------------------------
# Load Dataset
# -------------------------
df = pd.read_csv("medical_insurance.csv")

# Feature Engineering
def bmi_category(bmi):
    if bmi < 18.5: return "underweight"
    elif bmi < 25: return "normal"
    elif bmi < 30: return "overweight"
    else: return "obese"

df["bmi_category"] = df["bmi"].apply(bmi_category)
df["age_x_smoker"] = df["age"] * df["smoker"].map({"yes": 1, "no": 0})
df["bmi_x_smoker"] = df["bmi"] * df["smoker"].map({"yes": 1, "no": 0})
df["bmi_squared"] = df["bmi"] ** 2
df["age_squared"] = df["age"] ** 2

# -------------------------
# Load Best Model from MLflow
# -------------------------
# Replace <RUN_ID> with actual ID of your XGBoost model
MODEL_URI = "runs:/d8301ff978d54d27a54aa6d4192893d7/XGBoost_insurance_model"
model = mlflow.sklearn.load_model(MODEL_URI)

# -------------------------
# Sidebar Navigation
# -------------------------
st.sidebar.title("Navigation")
menu = st.sidebar.radio("Go to", [
    "Project Introduction", 
    "Insurance Premium Prediction", 
    "Univariate Analysis", 
    "Bivariate Analysis", 
    "Multivariate Analysis"
])

# -------------------------
# Project Introduction
# -------------------------
if menu == "Project Introduction":
    st.title("📘 Medical Insurance Cost Prediction")
    st.markdown("""
    This project predicts **medical insurance costs** based on factors such as:
    - Age
    - Gender
    - BMI
    - Smoking Status
    - Number of Dependents
    - Region  

    The system uses **Machine Learning (XGBoost, RandomForest, etc.)** for predictions,  
    tracks experiments with **MLflow**, and visualizes insights through **Streamlit**.
    """)

# -------------------------
# Insurance Premium Prediction
# -------------------------
elif menu == "Insurance Premium Prediction":
    st.title("💰 Insurance Premium Prediction")

    age = st.number_input("Age", 18, 100, 30)
    sex = st.selectbox("Sex", ["male", "female"])
    bmi = st.number_input("BMI", 10.0, 60.0, 25.0)
    children = st.number_input("Children", 0, 5, 0)
    smoker = st.selectbox("Smoker", ["yes", "no"])
    region = st.selectbox("Region", ["northeast", "northwest", "southeast", "southwest"])

    if st.button("Predict"):
        input_data = pd.DataFrame([{
            "age": age,
            "sex": sex,
            "bmi": bmi,
            "children": children,
            "smoker": smoker,
            "region": region,
            "bmi_category": bmi_category(bmi),
            "age_x_smoker": age if smoker == "yes" else 0,
            "bmi_x_smoker": bmi if smoker == "yes" else 0,
            "bmi_squared": bmi ** 2,
            "age_squared": age ** 2
        }])

        pred = model.predict(input_data)[0]
        st.success(f"Estimated Insurance Cost: ${pred:,.2f}")

# -------------------------
# Univariate Analysis
# -------------------------
elif menu == "Univariate Analysis":
    st.title("📊 Univariate Analysis")

    with st.expander("What is the distribution of medical insurance charges?"):
        fig, ax = plt.subplots()
        sns.histplot(df["charges"], bins=50, kde=True, ax=ax)
        ax.set_title("Distribution of Charges")
        st.pyplot(fig)

    with st.expander("What is the age distribution of the individuals?"):
        fig, ax = plt.subplots()
        sns.histplot(df["age"], bins=20, ax=ax)
        ax.set_title("Age Distribution")
        st.pyplot(fig)

    with st.expander("How many people are smokers vs non-smokers?"):
        fig, ax = plt.subplots()
        sns.countplot(x="smoker", data=df, ax=ax)
        ax.set_title("Smokers vs Non-Smokers")
        st.pyplot(fig)

    with st.expander("What is the average BMI in the dataset?"):
        fig, ax = plt.subplots()
        sns.histplot(df["bmi"], bins=30, kde=True, ax=ax)
        ax.axvline(df["bmi"].mean(), color="red", linestyle="--", label=f"Mean: {df['bmi'].mean():.2f}")
        ax.legend()
        ax.set_title("BMI Distribution with Mean")
        st.pyplot(fig)

    with st.expander("Which regions have the most number of policyholders?"):
        fig, ax = plt.subplots()
        sns.countplot(x="region", data=df, order=df["region"].value_counts().index, ax=ax)
        ax.set_title("Policyholders by Region")
        st.pyplot(fig)


# -------------------------
# Bivariate Analysis
# -------------------------
elif menu == "Bivariate Analysis":
    st.title("📈 Bivariate Analysis")

    with st.expander("How do charges vary with age?"):
        fig, ax = plt.subplots()
        sns.scatterplot(x="age", y="charges", data=df, ax=ax)
        ax.set_title("Charges vs Age")
        st.pyplot(fig)

    with st.expander("Is there a difference in average charges between smokers and non-smokers?"):
        fig, ax = plt.subplots()
        sns.boxplot(x="smoker", y="charges", data=df, ax=ax)
        ax.set_title("Charges by Smoker Status")
        st.pyplot(fig)

    with st.expander("Does BMI impact insurance charges?"):
        fig, ax = plt.subplots()
        sns.scatterplot(x="bmi", y="charges", data=df, ax=ax)
        ax.set_title("Charges vs BMI")
        st.pyplot(fig)

    with st.expander("Do men or women pay more on average?"):
        fig, ax = plt.subplots()
        sns.boxplot(x="sex", y="charges", data=df, ax=ax)
        ax.set_title("Charges by Gender")
        st.pyplot(fig)

    with st.expander("Is there a correlation between the number of children and the insurance charges?"):
        fig, ax = plt.subplots()
        sns.barplot(x="children", y="charges", data=df, estimator=sum, ax=ax)
        ax.set_title("Total Charges by Number of Children")
        st.pyplot(fig)


# -------------------------
# Multivariate Analysis
# -------------------------
elif menu == "Multivariate Analysis":
    st.title("📉 Multivariate Analysis")

    with st.expander("How does smoking status combined with age affect medical charges?"):
        fig, ax = plt.subplots()
        sns.scatterplot(x="age", y="charges", hue="smoker", data=df, ax=ax)
        ax.set_title("Charges by Age and Smoking Status")
        st.pyplot(fig)

    with st.expander("What is the impact of gender and region on charges for smokers?"):
        fig, ax = plt.subplots()
        sns.boxplot(x="region", y="charges", hue="sex", data=df[df["smoker"]=="yes"], ax=ax)
        ax.set_title("Charges for Smokers by Gender and Region")
        st.pyplot(fig)

    with st.expander("How do age, BMI, and smoking status together affect insurance cost?"):
        fig, ax = plt.subplots()
        sns.scatterplot(x="bmi", y="charges", hue="smoker", size="age", data=df, ax=ax)
        ax.set_title("Charges by Age, BMI, and Smoking Status")
        st.pyplot(fig)

    with st.expander("Do obese smokers (BMI > 30) pay significantly higher than non-obese non-smokers?"):
    # Create group
        df["group"] = "Other"
        df.loc[(df["bmi"] > 30) & (df["smoker"] == "yes"), "group"] = "Obese Smokers"
        df.loc[(df["bmi"] <= 30) & (df["smoker"] == "no"), "group"] = "Non-Obese Non-Smokers"

    # Filter only required groups
        filtered_df = df[df["group"].isin(["Obese Smokers", "Non-Obese Non-Smokers"])]

    # Barplot of average charges
        fig, ax = plt.subplots()
        sns.barplot(x="group", y="charges", data=filtered_df, ci=None, ax=ax, palette="Set2")
        ax.set_title("Average Charges: Obese Smokers vs Non-Obese Non-Smokers")
        st.pyplot(fig)

