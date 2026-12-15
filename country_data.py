import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(page_title="Country Development Condition", page_icon="🌍")

with st.sidebar:
    st.image('World-Flag-map-Nell.jpg')
    st.text("Student Name: Chue Myat Noe")
    st.text("Student ID: PIUS20240082")
    st.text("Class of 2028")

# folder where app.py is saved (so the files are found from any working folder)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

df = pd.read_csv(os.path.join(BASE_DIR, "Country_data.csv"))
feature_list = df.drop(columns="country").columns.tolist()

model = joblib.load(os.path.join(BASE_DIR, "kmeans_model.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "scaler.pkl"))

# The cluster with the lowest average gdpp is the poorest group

centers = pd.DataFrame(
    scaler.inverse_transform(model.cluster_centers_),
    columns=feature_list
)

poorest_first = centers["gdpp"].sort_values().index.tolist()

segments = [
    ("Help Needed Countries",
     "Give priority to aid: child health care, nutrition, clean water and education."),
    ("Developing Countries",
     "Support with development programs: infrastructure, jobs and access to health care."),
    ("Developed Countries",
     "No aid needed. These countries can be donors and partners for aid programs."),
]

cluster_info = dict(zip(poorest_first, segments))

st.title("Country Development Condition")

st.caption("Predict country segments using K-Means Clustering.")

st.header("Enter Country Information")

child_mort = st.number_input("Child Mortality (deaths per 1000 births)", min_value=0.0, value=float(df["child_mort"].median()))
exports = st.number_input("Exports (% of GDP)", min_value=0.0, value=float(df["exports"].median()))
health = st.number_input("Health Spending (% of GDP)", min_value=0.0, value=float(df["health"].median()))
imports = st.number_input("Imports (% of GDP)", min_value=0.0, value=float(df["imports"].median()))
income = st.number_input("Income per Person (USD)", min_value=0.0, value=float(df["income"].median()))
inflation = st.number_input("Inflation (%)", value=float(df["inflation"].median()))
life_expec = st.slider("Life Expectancy (years)", 30.0, 90.0, float(df["life_expec"].median()))
total_fer = st.number_input("Children per Woman", min_value=0.0, value=float(df["total_fer"].median()))
gdpp = st.number_input("GDP per Capita (USD)", min_value=0.0, value=float(df["gdpp"].median()))

if st.button("Predict Country Development Condition"):

    new_country = pd.DataFrame(
        [[child_mort, exports, health, imports, income,
          inflation, life_expec, total_fer, gdpp]],
        columns=feature_list
    )

    new_country_scaled = scaler.transform(new_country)

    cluster = model.predict(new_country_scaled)[0]

    st.subheader("Prediction Result")

    st.write("Country Cluster:", cluster)

    st.success(cluster_info[cluster][0])

    st.write("Recommendation:", cluster_info[cluster][1])
