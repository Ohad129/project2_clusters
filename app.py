import json
import os

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Segment Studio", layout="wide")


# ---------------------------------------------------------------
# פונקציות עזר
# ---------------------------------------------------------------
def prepare_features(df):
    """עיבוד מקדים: מילוי חסרים, קידוד קטגוריות ונירמול."""
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    cat_cols = df.select_dtypes(exclude="number").columns.tolist()

    data = df.copy()

    # מילוי ערכים חסרים
    for col in numeric_cols:
        data[col] = data[col].fillna(data[col].median())
    for col in cat_cols:
        data[col] = data[col].fillna("unknown")

    # קטגוריות -> עמודות 0/1 (רק עמודות עם מספר קטן של ערכים)
    small_cat_cols = []
    for col in cat_cols:
        if data[col].nunique() <= 10:
            small_cat_cols.append(col)

    features = pd.get_dummies(data[numeric_cols + small_cat_cols], columns=small_cat_cols)

    # נירמול
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features.astype(float))
    return scaled


def run_elbow(scaled, k_min, k_max):
    """מריץ K-Means לכל K בטווח ומחזיר טבלת WCSS ו-Silhouette."""
    rows = []
    for k in range(k_min, k_max + 1):
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(scaled)
        wcss = model.inertia_
        sil = silhouette_score(scaled, labels) if k > 1 else 0.0
        rows.append({"K": k, "WCSS": wcss, "Silhouette": sil})
    return pd.DataFrame(rows)


def find_outliers(scaled, labels, centers, std_factor=3.0):
    """מחזיר רשימת True/False - האם כל שורה חריגה (מרחק גדול מהמרכז שלה)."""
    distances = []
    for i in range(len(scaled)):
        diff = scaled[i] - centers[labels[i]]
        distances.append(float((diff ** 2).sum() ** 0.5))
    dist_series = pd.Series(distances)
    limit = dist_series.mean() + std_factor * dist_series.std()
    return (dist_series > limit).tolist()


def summarize_cluster(df, labels, cluster_id):
    """סיכום קלאסטר אחד: גודל, ממוצעים, וערכים קטגוריאליים שכיחים."""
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


def name_cluster_with_llm(client, model_name, summary):
    """שולח סיכום של קלאסטר ל-LLM ומקבל שם ותיאור."""
    prompt = (
        "You are a data analyst. Below is a summary of one customer segment found "
        "by K-Means clustering. Give it a short name (2-4 words) and a one-line "
        "description. Answer ONLY with JSON in this format: "
        '{"name": "...", "description": "..."}\n\n'
        + json.dumps(summary, ensure_ascii=False)
    )
    response = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
    )
    result = json.loads(response.choices[0].message.content)
    return result.get("name", ""), result.get("description", "")


def ask_llm_best_k(client, model_name, wcss_table):
    """בונוס: שואל את ה-LLM איזה K הכי טוב לפי טבלת WCSS."""
    prompt = (
        "Below is an elbow table (K and WCSS) from K-Means. Choose the best K "
        "(the elbow point). Answer ONLY with JSON: "
        '{"k": <int>, "reason": "..."}\n\n'
        + wcss_table.to_json(orient="records")
    )
    response = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
    )
    result = json.loads(response.choices[0].message.content)
    return int(result["k"]), result.get("reason", "")


def get_client(api_key):
    from openai import OpenAI
    return OpenAI(api_key=api_key)


# ---------------------------------------------------------------
# ממשק
# ---------------------------------------------------------------
st.title("Segment Studio - פילוח אוטומטי")

with st.sidebar:
    st.header("הגדרות LLM")
    api_key = st.text_input("OpenAI API Key", type="password",
                            value=os.environ.get("OPENAI_API_KEY", ""))
    model_name = st.text_input("Model", value="gpt-4o-mini")

# ---------------- שלב 1 ----------------
st.header("שלב 1 - טעינת קובץ CSV")
uploaded = st.file_uploader("העלה קובץ CSV", type=["csv"])

if uploaded is None:
    st.info("העלה קובץ כדי להתחיל")
    st.stop()

# טעינה מחדש רק כשהקובץ משתנה
if st.session_state.get("file_name") != uploaded.name:
    st.session_state.clear()
    st.session_state["file_name"] = uploaded.name
    st.session_state["df"] = pd.read_csv(uploaded)

df = st.session_state["df"]
st.write(f"{df.shape[0]} שורות, {df.shape[1]} עמודות")
st.dataframe(df)

scaled = prepare_features(df)

# ---------------- שלב 2 ----------------
st.header("שלב 2 - Elbow")
col1, col2 = st.columns(2)
k_min = col1.number_input("K מינימלי", min_value=2, max_value=20, value=2)
k_max = col2.number_input("K מקסימלי", min_value=2, max_value=30, value=10)

if st.button("חשב Elbow"):
    if k_max < k_min:
        st.error("K מקסימלי חייב להיות גדול מ-K מינימלי")
    else:
        st.session_state["elbow"] = run_elbow(scaled, int(k_min), int(k_max))

if "elbow" in st.session_state:
    elbow = st.session_state["elbow"]
    metric = st.radio("מדד להצגה", ["WCSS", "Silhouette"], horizontal=True)

    st.dataframe(elbow)

    fig, ax = plt.subplots()
    ax.plot(elbow["K"], elbow[metric], marker="o")
    ax.set_xlabel("K")
    ax.set_ylabel(metric)
    ax.set_title(f"{metric} לפי K")
    st.pyplot(fig)

    # בונוס: בחירת K אוטומטית
    if st.button("בחירת K אוטומטית"):
        if metric == "Silhouette":
            best_row = elbow.loc[elbow["Silhouette"].idxmax()]
            st.session_state["chosen_k"] = int(best_row["K"])
            st.success(f"K הטוב ביותר לפי Silhouette: {int(best_row['K'])}")
        else:
            if not api_key:
                st.error("צריך API Key בסרגל הצד כדי לשאול את ה-LLM")
            else:
                try:
                    client = get_client(api_key)
                    best_k, reason = ask_llm_best_k(client, model_name, elbow[["K", "WCSS"]])
                    st.session_state["chosen_k"] = best_k
                    st.success(f"ה-LLM בחר K={best_k}: {reason}")
                except Exception as e:
                    st.error(f"שגיאה מה-LLM: {e}")

# ---------------- שלב 3 ----------------
st.header("שלב 3 - יצירת קלאסטרים")
default_k = st.session_state.get("chosen_k", 3)
k = st.number_input("בחר K", min_value=2, max_value=30, value=int(default_k))
remove_outliers = st.checkbox("הסר חריגים (מרחק גדול מ-3 סטיות תקן מהמרכז)")

if st.button("צור קלאסטרים"):
    model = KMeans(n_clusters=int(k), random_state=42, n_init=10)
    labels = model.fit_predict(scaled)

    is_outlier = [False] * len(df)
    if remove_outliers:
        is_outlier = find_outliers(scaled, labels, model.cluster_centers_)
        keep = []
        for i in range(len(is_outlier)):
            keep.append(not is_outlier[i])
        # מריצים שוב על הנתונים בלי החריגים
        model = KMeans(n_clusters=int(k), random_state=42, n_init=10)
        labels_kept = model.fit_predict(scaled[keep])
        labels = pd.Series([-1] * len(df))
        labels[keep] = labels_kept
        labels = labels.to_numpy()
        st.info(f"הוסרו {sum(is_outlier)} חריגים")

    st.session_state["labels"] = labels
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

    # ---------------- שלב 4 ----------------
    st.header("שלב 4 - שמות ותיאורים עם LLM")
    if st.button("תן שמות לקלאסטרים"):
        if not api_key:
            st.error("צריך API Key בסרגל הצד")
        else:
            client = get_client(api_key)
            labels = st.session_state["labels"]
            table = st.session_state["cluster_table"].copy()
            try:
                for i in range(len(table)):
                    cid = table.loc[i, "cluster_id"]
                    summary = summarize_cluster(df, labels, cid)
                    name, desc = name_cluster_with_llm(client, model_name, summary)
                    table.loc[i, "name"] = name
                    table.loc[i, "description"] = desc
                st.session_state["named_table"] = table
            except Exception as e:
                st.error(f"שגיאה מה-LLM: {e}")

if "named_table" in st.session_state:
    named = st.session_state["named_table"]
    st.dataframe(named)

    # ---------------- ייצוא ----------------
    st.header("ייצוא ל-CSV")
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
    st.download_button("הורד CSV", out.to_csv(index=False).encode("utf-8-sig"),
                       file_name=out_name, mime="text/csv")
    st.dataframe(out.head())
