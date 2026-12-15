import streamlit as st
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import joblib
import os


# folder where app.py is saved (so the files are found from any working folder)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

df = pd.read_csv(os.path.join(BASE_DIR, "Country_data.csv"))

feature_list = df.drop(columns="country").columns.tolist()


st.sidebar.title("Parameter Interface")

x_feature = st.sidebar.selectbox(
    "Select X-axis feature", feature_list, index=feature_list.index("income")
)

y_feature = st.sidebar.selectbox(
    "Select Y-axis feature", feature_list, index=feature_list.index("child_mort")
)

k = st.sidebar.slider(
    "Number of clusters (k)", 2, 10, 3
)

cluster_choice = st.sidebar.selectbox(
    "Select cluster to view", list(range(k))
)


scaler = StandardScaler()
scaled_X = scaler.fit_transform(df[feature_list])

kmeans = KMeans(
    n_clusters=k,
    random_state=42,
    n_init=10
)

labels = kmeans.fit_predict(scaled_X)

df["cluster"] = labels


# ADDED: name the clusters by ranking the average gdpp (same idea as the notebook)
def get_cluster_names(model, model_scaler):
    centers = model_scaler.inverse_transform(model.cluster_centers_)
    gdpp_values = centers[:, feature_list.index("gdpp")]
    order = np.argsort(gdpp_values)          # lowest gdpp first
    if len(order) == 3:
        group_names = ["Help Needed", "Developing", "Developed"]
    else:
        group_names = [f"Group {i + 1}" for i in range(len(order))]
    return {int(c): group_names[i] for i, c in enumerate(order)}


cluster_names = get_cluster_names(kmeans, scaler)
df["group"] = df["cluster"].map(cluster_names)


model_file = os.path.join(BASE_DIR, "kmeans_model.pkl")
scaler_file = os.path.join(BASE_DIR, "scaler.pkl")

if st.sidebar.button("Save K-Means Model"):

    joblib.dump(kmeans, model_file)
    joblib.dump(scaler, scaler_file)

    st.sidebar.success(
        f"Model saved with k = {k}"
    )


st.title("Country K-Means Clustering Dashboard")

col_table, col_chart = st.columns(2)

with col_table:

    st.subheader(f"Cluster Data Table: {cluster_names[cluster_choice]}")

    st.write(
        df[df["cluster"] == cluster_choice]
    )

    if st.checkbox("Show full dataset"):
        st.write(df)

with col_chart:

    st.subheader("Cluster Visualization")

    fig, ax = plt.subplots()

    for c in range(k):

        c_data = df[df["cluster"] == c]

        ax.scatter(
            c_data[x_feature],
            c_data[y_feature],
            label=f"{cluster_names[c]} (cluster {c})"
        )

    # centroids are scaled, so convert them back to the original units
    centroids = scaler.inverse_transform(kmeans.cluster_centers_)

    xi = feature_list.index(x_feature)
    yi = feature_list.index(y_feature)

    ax.scatter(
        centroids[:, xi],
        centroids[:, yi],
        marker="X",
        s=200,
        color="black",
        label="Centroids"
    )

    ax.set_xlabel(x_feature)
    ax.set_ylabel(y_feature)
    ax.legend()

    st.pyplot(fig)

# ADDED: average of each feature per cluster
st.subheader("Cluster Profile (average of each feature)")
st.write(df.groupby("group")[feature_list].mean().round(1))

st.markdown("---")


st.header("Predict Cluster for a New Country")

new_values = []

col1, col2, col3 = st.columns(3)
columns = [col1, col2, col3]

for i, feature in enumerate(feature_list):
    with columns[i % 3]:
        value = st.number_input(
            feature,
            value=float(df[feature].median())
        )
        new_values.append(value)


if st.button("Predict Cluster"):

    if os.path.exists(model_file) and os.path.exists(scaler_file):

        # Load saved model and scaler
        loaded_model = joblib.load(model_file)
        loaded_scaler = joblib.load(scaler_file)

        new_point = pd.DataFrame(
            [new_values],
            columns=feature_list
        )

        new_point_scaled = loaded_scaler.transform(new_point)

        pred_cluster = loaded_model.predict(new_point_scaled)[0]

        # ADDED: show the group name and which k the saved model uses
        saved_names = get_cluster_names(loaded_model, loaded_scaler)

        st.success(
            f"This new country belongs to "
            f"**Cluster {pred_cluster} ({saved_names[int(pred_cluster)]})**"
        )

        st.write(f"The saved model uses k = {loaded_model.n_clusters}.")

        if loaded_model.n_clusters != k:
            st.warning(
                f"The slider is set to k = {k}, but the saved model uses "
                f"k = {loaded_model.n_clusters}. Click 'Save K-Means Model' "
                f"to save the current one."
            )

    else:

        st.error(
            "Model file not found. Please save the model first."
        )
