# Amazon Egypt Sentiment Analysis & AI Marketing Poster

A Streamlit application that searches for products on **Amazon.eg**, collects
their reviews, classifies Arabic and English sentiment, compares products, and
exports the results.

**Live app:** [Open Raay on Streamlit](https://raaygit-bcjjkpixmgvmm7p8kescqw.streamlit.app/)

For architecture, configuration, module APIs, data contracts, and
troubleshooting, see [DOCUMENTATION.md](DOCUMENTATION.md).

## Features

- Search Amazon Egypt for matching products.
- Scrape product details, images, ratings, prices, and reviews.
- Classify reviews as positive or negative with confidence scores.
- Compare and rank products using aggregated sentiment.
- Visualize results with interactive charts.
- Export analyzed reviews as CSV.
- Generate a 1080×1350 marketing poster from the best product.
- Optionally enhance product images locally using Stable Diffusion.

---

## Prerequisites

- Python 3.10 or newer
- Windows, macOS, or Linux
- Internet access for Amazon scraping and optional model downloads
- Optional: NVIDIA GPU with approximately 6 GB VRAM for Stable Diffusion

## Installation

```bash
# Create a virtual environment
python -m venv .venv
```

Activate the environment on Windows CMD:

```cmd
.venv\Scripts\activate
```

Or activate it on macOS/Linux:

```bash
source .venv/bin/activate
```

Install the application dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Running the application

```bash
streamlit run streamlit_app.py
```

Open [http://localhost:8501](http://localhost:8501), enter a product such as
`iphone 16` in the sidebar, configure the limits, and select **Start Analysis**.

### Windows CMD quick start

```cmd
cd /d path\to\amazon-sentiment-poster
.venv\Scripts\activate
streamlit run streamlit_app.py
```

---

## Optional features

### Transformer sentiment model

The application uses a fast built-in heuristic by default. Enable the
pretrained Arabic transformer after installing the optional AI dependencies:

```bash
pip install -r requirements-ai.txt
```

Then enable it in Windows CMD with:

```cmd
set USE_HF_MODEL=1
streamlit run streamlit_app.py
```

Use a different Hugging Face model:

```cmd
set USE_HF_MODEL=1
set HF_MODEL=CAMeL-Lab/bert-base-arabic-camelbert-da-sentiment
streamlit run streamlit_app.py
```

The app also detects a locally trained model stored in `best_transformer_model/`.

### Stable Diffusion image enhancement

This feature is disabled by default and requires the optional Stable Diffusion
dependencies, a compatible NVIDIA GPU, and a Hugging Face account.

```cmd
pip install -r requirements-ai.txt
hf auth login
set ENABLE_SD_IMAGE=1
set HF_HUB_DISABLE_XET=1
streamlit run streamlit_app.py
```

The first run downloads the model weights and caches them locally.

### Amazon cookie

Amazon may occasionally throttle automated requests. If scraping returns no
results, provide your own Amazon Egypt browser cookie:

```cmd
set AMAZON_COOKIE=paste-your-amazon.eg-cookie-here
streamlit run streamlit_app.py
```

---

## Model training

The Arabic training workflow is in `arab-training.ipynb` and uses the
`330k-arabic-sentiment-reviews` dataset from Kaggle.

Install the training dependencies:

```bash
pip install -r requirements-training.txt
```

The notebook is designed primarily for Kaggle or Google Colab GPU runtimes.

## Project structure

| File | Purpose |
|------|---------|
| `streamlit_app.py` | Streamlit interface and complete analysis workflow |
| `scraper.py` | Amazon.eg product and review scraper |
| `sentiment_analyzer.py` | Language detection, classification, and aggregation |
| `poster_generator.py` | Marketing poster generation with Pillow |
| `image_generator.py` | Product image scoring and optional AI enhancement |
| `arab-training.ipynb` | Arabic sentiment model training notebook |
| `tests/` | Unit tests |
| `requirements.txt` | Runtime dependencies |
| `requirements-training.txt` | Training dependencies |

## Testing

```bash
pip install pytest
python -m pytest
```

## Deploying on Streamlit Community Cloud

Create the app from this repository and use `streamlit_app.py` as the entrypoint.
Choose Python 3.11 in Advanced settings. The default `requirements.txt` keeps
the deployment lightweight by using the built-in heuristic sentiment backend.
Do not set `USE_HF_MODEL` or `ENABLE_SD_IMAGE` on a small CPU deployment; those
features require `requirements-ai.txt` and substantially more memory.

Vercel is not a compatible host for this application because Streamlit requires
a persistent Python process and WebSocket connections. Use Streamlit Community
Cloud or another container/Python service instead of importing this repository
as a Vercel project.

## Limitations

- The scraper currently targets **Amazon Egypt**.
- Amazon page changes, bot protection, or rate limits may affect scraping.
- Results depend on the number and quality of reviews available.
- Stable Diffusion enhancement runs locally and can require significant GPU
  memory and an initial model download.

## Responsible use

Use the scraper responsibly, keep request volumes modest, and follow Amazon's
terms and applicable laws. Never commit personal cookies, credentials, or
tokens to source control.
