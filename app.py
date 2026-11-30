import io
import json
import os

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Segment Studio", layout="wide")


# ---------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------
def prepare_features(df):
    """Preprocessing: fill missing values, encode categories and scale."""
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    cat_cols = df.select_dtypes(exclude="number").columns.tolist()

    data = df.copy()

    # Fill missing values
    for col in numeric_cols:
        data[col] = data[col].fillna(data[col].median())
    for col in cat_cols:
        data[col] = data[col].fillna("unknown")

    # Categories -> 0/1 columns (only columns with a small number of values)
    small_cat_cols = []
    for col in cat_cols:
        if data[col].nunique() <= 10:
            small_cat_cols.append(col)

    features = pd.get_dummies(data[numeric_cols + small_cat_cols], columns=small_cat_cols)

    # Scaling
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features.astype(float))
    return scaled, scaler, features.columns.tolist()


def run_elbow(scaled, k_min, k_max):
    """Runs K-Means for every K in the range and returns a WCSS and Silhouette table."""
    rows = []
    for k in range(k_min, k_max + 1):
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(scaled)
        wcss = model.inertia_
        sil = silhouette_score(scaled, labels) if k > 1 else 0.0
        rows.append({"K": k, "WCSS": wcss, "Silhouette": sil})
    return pd.DataFrame(rows)


def find_outliers(scaled, labels, centers, std_factor=3.0):
    """Returns a True/False list - is each row an outlier (far from its center)."""
    distances = []
    for i in range(len(scaled)):
        diff = scaled[i] - centers[labels[i]]
        distances.append(float((diff ** 2).sum() ** 0.5))
    dist_series = pd.Series(distances)
    limit = dist_series.mean() + std_factor * dist_series.std()
    return (dist_series > limit).tolist()


def summarize_cluster(df, labels, cluster_id):
    """Summary of one cluster: size, averages and most common categorical values."""
    rows_mask = labels == cluster_id
    sub = df[rows_mask]

    summary = {"cluster_id": int(cluster_id), "count": int(len(sub))}

    numeric_means = {}
    for col in sub.select_dtypes(include="number").columns:
        numeric_means[col] = round(float(sub[col].mean()), 2)
    summary["numeric_means"] = numeric_means

    top_values = {}
    for col in sub.select_dtypes(exclude="number").columns:
        if sub[col].nunique() <= 20 and len(sub[col].dropna()) > 0:
            top_values[col] = str(sub[col].mode().iloc[0])
    summary["top_categorical"] = top_values
    return summary


# Supported LLM providers: default model, environment variable for the key,
# the API address (for providers that use the OpenAI-compatible format)
# and whether an API key is required
PROVIDERS = {
    "OpenAI": {
        "model": "gpt-4o-mini",
        "env_key": "OPENAI_API_KEY",
        "base_url": None,
        "needs_key": True,
    },
    "Anthropic (Claude)": {
        "model": "claude-haiku-5-5",
        "env_key": "ANTHROPIC_API_KEY",
        "base_url": None,
        "needs_key": True,
    },
    "Google Gemini": {
        "model": "gemini-2.5-flash",
        "env_key": "GEMINI_API_KEY",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "needs_key": True,
    },
    "Ollama": {
        "model": "llama3.2",
        "env_key": "OLLAMA_API_KEY",
        "base_url": "http://localhost:11434/v1",
        "needs_key": False,
    },
    "Other (OpenAI-compatible)": {
        "model": "",
        "env_key": "LLM_API_KEY",
        "base_url": "",
        "needs_key": False,
    },
}


def ask_llm(provider, api_key, model_name, base_url, prompt):
    """Sends a prompt to the selected LLM provider and returns the answer text."""
    if provider == "Anthropic (Claude)":
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)
        response = client.messages.create(
            model=model_name,
            max_tokens=16000,
            messages=[{"role": "user", "content": prompt}],
        )
        if response.stop_reason == "refusal":
            raise ValueError("The model declined to answer")
        text = ""
        for i in range(len(response.content)):
            if response.content[i].type == "text":
                text = text + response.content[i].text
        return text

    # OpenAI, Gemini, Ollama and any other OpenAI-compatible provider
    from openai import OpenAI
    if not api_key:
        # Local servers like Ollama ignore the key, but the library needs some text
        api_key = "no-key"
    if base_url:
        client = OpenAI(api_key=api_key, base_url=base_url)
    else:
        client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content


def parse_json(text):
    """Takes the JSON part out of the LLM answer (from the first { to the last })."""
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"The LLM did not return JSON: {text}")
    return json.loads(text[start:end + 1])


def name_cluster_with_llm(llm, summary):
    """Sends a cluster summary to the LLM and gets back a name and a description."""
    prompt = (
        "You are a data analyst. Below is a summary of one customer segment found "
        "by K-Means clustering. Give it a short name (2-4 words) and a one-line "
        "description, both in English. Answer ONLY with JSON in this format: "
        '{"name": "...", "description": "..."}\n\n'
        + json.dumps(summary, ensure_ascii=False)
    )
    result = parse_json(ask_llm(llm["provider"], llm["api_key"], llm["model"], llm["base_url"], prompt))
    return result.get("name", ""), result.get("description", "")


def ask_llm_best_k(llm, wcss_table):
    """Bonus: asks the LLM which K is best according to the WCSS table."""
    prompt = (
        "Below is an elbow table (K and WCSS) from K-Means. Choose the best K "
        "(the elbow point). Answer in English, ONLY with JSON: "
        '{"k": <int>, "reason": "..."}\n\n'
        + wcss_table.to_json(orient="records")
    )
    result = parse_json(ask_llm(llm["provider"], llm["api_key"], llm["model"], llm["base_url"], prompt))
    return int(result["k"]), result.get("reason", "")


def model_to_bytes(model, scaler, feature_columns):
    """Saves the trained model (with the scaler and column names) into a .pkl file in memory."""
    bundle = {
        "model": model,
        "scaler": scaler,
        "feature_columns": feature_columns,
    }
    buffer = io.BytesIO()
    joblib.dump(bundle, buffer)
    return buffer.getvalue()


# ---------------------------------------------------------------
# User interface
# ---------------------------------------------------------------
st.title("Segment Studio - Automatic Segmentation")

with st.sidebar:
    st.header("LLM settings")
    provider = st.selectbox("LLM provider", list(PROVIDERS.keys()))
    settings = PROVIDERS[provider]
    api_key = st.text_input("API key", type="password",
                            value=os.environ.get(settings["env_key"], ""),
                            key=f"api_key_{provider}",
                            help="Paste the API key of the selected provider "
                                 "(not needed for a local Ollama server)")
    model_name = st.text_input("Model", value=settings["model"],
                               key=f"model_{provider}",
                               help="Any model name the selected provider supports")
    base_url = settings["base_url"]
    if provider == "Ollama" or provider == "Other (OpenAI-compatible)":
        base_url = st.text_input("Base URL", value=settings["base_url"],
                                 key=f"base_url_{provider}",
                                 placeholder="https://api.example.com/v1",
                                 help="The OpenAI-compatible address of your provider")

llm = {"provider": provider, "api_key": api_key, "model": model_name, "base_url": base_url}

# ---------------- Step 1 ----------------
st.header("Step 1 - Load a CSV file")
uploaded = st.file_uploader("Upload a CSV file", type=["csv"])

if uploaded is None:
    st.info("Upload a file to get started")
    st.stop()

# Reload only when the file changes
if st.session_state.get("file_name") != uploaded.name:
    st.session_state.clear()
    st.session_state["file_name"] = uploaded.name
    st.session_state["df"] = pd.read_csv(uploaded)

df = st.session_state["df"]
st.write(f"{df.shape[0]} rows, {df.shape[1]} columns")
st.dataframe(df)

scaled, scaler, feature_columns = prepare_features(df)

# ---------------- Step 2 ----------------
st.header("Step 2 - Elbow")
col1, col2 = st.columns(2)
k_min = col1.number_input("Minimum K", min_value=2, max_value=20, value=2)
k_max = col2.number_input("Maximum K", min_value=2, max_value=30, value=10)

if st.button("Calculate Elbow"):
    if k_max < k_min:
        st.error("Maximum K must be greater than minimum K")
    else:
        st.session_state["elbow"] = run_elbow(scaled, int(k_min), int(k_max))

if "elbow" in st.session_state:
    elbow = st.session_state["elbow"]
    metric = st.radio("Metric to display", ["WCSS", "Silhouette"], horizontal=True)

    st.dataframe(elbow)

    fig, ax = plt.subplots()
    ax.plot(elbow["K"], elbow[metric], marker="o")
    ax.set_xlabel("K")
    ax.set_ylabel(metric)
    ax.set_title(f"{metric} by K")
    st.pyplot(fig)

    # Bonus: automatic K selection
    if st.button("Choose K automatically"):
        if metric == "Silhouette":
            best_row = elbow.loc[elbow["Silhouette"].idxmax()]
            st.session_state["chosen_k"] = int(best_row["K"])
            st.success(f"Best K by Silhouette: {int(best_row['K'])}")
        else:
            if settings["needs_key"] and not api_key:
                st.error("An API key is required in the sidebar to ask the LLM")
            else:
                try:
                    best_k, reason = ask_llm_best_k(llm, elbow[["K", "WCSS"]])
                    st.session_state["chosen_k"] = best_k
                    st.success(f"The LLM chose K={best_k}: {reason}")
                except Exception as e:
                    st.error(f"LLM error: {e}")

# ---------------- Step 3 ----------------
st.header("Step 3 - Create clusters")
default_k = st.session_state.get("chosen_k", 3)
k = st.number_input("Choose K", min_value=2, max_value=30, value=int(default_k))
remove_outliers = st.checkbox("Remove outliers (distance from center greater than 3 standard deviations)")

if st.button("Create clusters"):
    model = KMeans(n_clusters=int(k), random_state=42, n_init=10)
    labels = model.fit_predict(scaled)

    is_outlier = [False] * len(df)
    if remove_outliers:
        is_outlier = find_outliers(scaled, labels, model.cluster_centers_)
        keep = []
        for i in range(len(is_outlier)):
            keep.append(not is_outlier[i])
        # Run again on the data without the outliers
        model = KMeans(n_clusters=int(k), random_state=42, n_init=10)
        labels_kept = model.fit_predict(scaled[keep])
        labels = pd.Series([-1] * len(df))
        labels[keep] = labels_kept
        labels = labels.to_numpy()
        st.info(f"Removed {sum(is_outlier)} outliers")

    st.session_state["labels"] = labels
    st.session_state["model_bytes"] = model_to_bytes(model, scaler, feature_columns)
    counts = pd.Series(labels[labels >= 0]).value_counts().sort_index()
    table = pd.DataFrame({
        "cluster_id": counts.index,
        "count": counts.values,
        "name": "",
        "description": "",
    })
    st.session_state["cluster_table"] = table
    st.session_state.pop("named_table", None)

if "cluster_table" in st.session_state:
    st.dataframe(st.session_state["cluster_table"])

    # Download the trained model
    base = os.path.splitext(st.session_state["file_name"])[0]
    st.download_button("Download trained model (.pkl)", st.session_state["model_bytes"],
                       file_name=f"{base}_kmeans_model.pkl",
                       mime="application/octet-stream")

    # ---------------- Step 4 ----------------
    st.header("Step 4 - Names and descriptions with the LLM")
    if st.button("Name the clusters"):
        if settings["needs_key"] and not api_key:
            st.error("An API key is required in the sidebar")
        else:
            labels = st.session_state["labels"]
            table = st.session_state["cluster_table"].copy()
            try:
                for i in range(len(table)):
                    cid = table.loc[i, "cluster_id"]
                    summary = summarize_cluster(df, labels, cid)
                    name, desc = name_cluster_with_llm(llm, summary)
                    table.loc[i, "name"] = name
                    table.loc[i, "description"] = desc
                st.session_state["named_table"] = table
            except Exception as e:
                st.error(f"LLM error: {e}")

if "named_table" in st.session_state:
    named = st.session_state["named_table"]
    st.dataframe(named)

    # ---------------- Export ----------------
    st.header("Export to CSV")
    labels = st.session_state["labels"]
    names_by_id = {}
    for i in range(len(named)):
        names_by_id[int(named.loc[i, "cluster_id"])] = named.loc[i, "name"]

    out = df.copy()
    cluster_names = []
    for i in range(len(out)):
        if labels[i] == -1:
            cluster_names.append("Outlier")
        else:
            cluster_names.append(names_by_id[int(labels[i])])
    out["cluster_name"] = cluster_names

    base = os.path.splitext(st.session_state["file_name"])[0]
    out_name = f"{base}_clustered.csv"
    st.download_button("Download CSV", out.to_csv(index=False).encode("utf-8-sig"),
                       file_name=out_name, mime="text/csv")
    st.dataframe(out.head())
