# Segment Studio - Automatic Segmentation

Project 2 of the AI Developer program: a Streamlit app that segments customers automatically with K-Means and uses an LLM to name the clusters.

## What the app does

1. **Load a CSV**: upload a file and view it as a table.
2. **Elbow**: choose a range of K values. The app runs K-Means for each K, calculates WCSS and Silhouette, and plots them.
3. **Create clusters**: choose K and get a table of `cluster_id` and `count`. The trained model can be downloaded as a `.pkl` file.
4. **Name clusters with an LLM**: the app builds a summary of each cluster (averages and most common values), and the LLM returns a short name and a one-line description.
5. **Export**: download the original file with a new `cluster_name` column, saved as `<original_name>_clustered.csv`.

### Bonuses
- Silhouette Score can be shown instead of WCSS.
- "Choose K automatically" button: with Silhouette, the app picks the highest score. With WCSS, it asks the LLM.
- Outlier removal: rows whose distance from their cluster center is greater than the mean plus 3 standard deviations are removed. In the exported file they are marked `Outlier`.

## Installation and running

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`.

## LLM providers

In the sidebar, choose your LLM provider, paste the API key of that provider, and optionally change the model name.

| Provider | Default model | Optional environment variable |
|---|---|---|
| OpenAI | `gpt-4o-mini` | `OPENAI_API_KEY` |
| Anthropic (Claude) | `claude-haiku-5-5` | `ANTHROPIC_API_KEY` |
| Google Gemini | `gemini-2.5-flash` | `GEMINI_API_KEY` |
| Ollama | `llama3.2` | none needed for a local server |
| Other (OpenAI-compatible) | enter your own | `LLM_API_KEY` |

**Ollama:** install [Ollama](https://ollama.com), download a model (for example `ollama pull llama3.2`) and keep Ollama running. The base URL is filled in as `http://localhost:11434/v1` and no API key is needed. For Ollama Cloud, change the base URL to `https://ollama.com/v1` and paste your Ollama API key.

"Other" works with any provider that offers an OpenAI-compatible API, such as Groq, Mistral, DeepSeek or OpenRouter. Enter the provider's base URL and model name.

## Model file

`sample_customers_kmeans_model.pkl` is a K-Means model (K=3) trained on `sample_customers.csv`. It is a dictionary saved with `joblib` that contains:

- `model`: the trained `KMeans` model
- `scaler`: the `StandardScaler` fitted on the data
- `feature_columns`: the feature column names after encoding

Loading the model:

```python
import joblib
bundle = joblib.load("sample_customers_kmeans_model.pkl")
model = bundle["model"]
```

## Files

| File | Description |
|---|---|
| `app.py` | The app code |
| `requirements.txt` | Required libraries |
| `sample_customers.csv` | 300 sample rows (`age`, `spend`, `city`, `plan`) |
| `sample_customers_kmeans_model.pkl` | Trained model file |
