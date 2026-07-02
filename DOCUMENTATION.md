# Amazon Egypt Sentiment Analysis — Technical Documentation

## 1. Overview

This project is a Streamlit application for collecting Amazon Egypt product
reviews, classifying their sentiment, comparing products, and generating
downloadable reports and marketing visuals.

The application supports Arabic and English reviews. It can run with a fast
built-in heuristic, a local fine-tuned transformer, or an optional model from
Hugging Face.

## 2. System architecture

```mermaid
flowchart LR
    U["User"] --> UI["Streamlit UI"]
    UI --> S["Amazon Scraper"]
    S --> A["Amazon.eg"]
    A --> S
    S --> R["Review records"]
    R --> M["Sentiment Analyzer"]
    M --> G["Product aggregation and ranking"]
    G --> UI
    G --> P["Marketing Poster Generator"]
    G --> E["Optional Image Enhancer"]
    UI --> C["CSV exports"]
    P --> UI
    E --> UI
```

### Main processing flow

1. The user enters a product query and selects the maximum product count.
2. `scraper.py` searches Amazon.eg and filters products for query relevance.
3. Product pages are fetched and parsed for metadata and reviews.
4. Raw reviews are deduplicated and saved to a CSV file.
5. `sentiment_analyzer.py` classifies each review.
6. Analyzed reviews are saved to a second CSV file.
7. Reviews are grouped by product and ranked by positive-review share.
8. Streamlit renders metrics, charts, review details, and download controls.
9. The top product can be turned into a marketing poster.
10. Stable Diffusion enhancement can optionally create a studio-style image.

## 3. Project layout

| Path | Responsibility |
|------|----------------|
| `streamlit_app.py` | Web interface and end-to-end orchestration |
| `scraper.py` | Amazon search, product parsing, and review extraction |
| `sentiment_analyzer.py` | Language detection, sentiment prediction, and aggregation |
| `poster_generator.py` | 1080×1350 marketing poster composition |
| `image_generator.py` | Product image scoring and optional Stable Diffusion enhancement |
| `arab-training.ipynb` | Arabic transformer training workflow |
| `requirements.txt` | Application runtime dependencies |
| `requirements-training.txt` | Notebook and training dependencies |
| `tests/` | Unit tests for scraping, aggregation, posters, and image selection |
| `README.md` | Quick-start and project overview |

## 4. Installation

### Windows CMD

From the project directory:

```cmd
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### macOS or Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 5. Running the application

```bash
streamlit run streamlit_app.py
```

The default address is:

```text
http://localhost:8501
```

In the sidebar:

1. Enter a product query, such as `iPhone 15`.
2. Select between 1 and 20 products.
3. Select **Start Analysis**.
4. Wait for scraping and classification to finish.
5. Review the comparison, charts, individual reviews, and generated poster.

## 6. Configuration

Configuration is supplied through environment variables before Streamlit is
started.

| Variable | Default | Description |
|----------|---------|-------------|
| `AMAZON_COOKIE` | Empty | Amazon.eg browser cookie used when normal scraping is throttled |
| `USE_HF_MODEL` | Disabled | Enables downloading a Hugging Face sentiment model |
| `HF_MODEL` | `CAMeL-Lab/bert-base-arabic-camelbert-da-sentiment` | Hugging Face sentiment model ID |
| `ENABLE_SD_IMAGE` | Disabled | Enables Stable Diffusion image enhancement |
| `SD_MODEL` | `stable-diffusion-v1-5/stable-diffusion-v1-5` | Stable Diffusion model ID |
| `CLIP_MODEL` | `openai/clip-vit-base-patch32` | Model used to score image relevance |
| `HF_HUB_DISABLE_XET` | Not set | Can be set to `1` if the Xet download backend causes problems |

Boolean flags accept values such as `1`, `true`, `yes`, and `on`.

### Enable a Hugging Face sentiment model

Windows CMD:

```cmd
set USE_HF_MODEL=1
set HF_MODEL=CAMeL-Lab/bert-base-arabic-camelbert-da-sentiment
streamlit run streamlit_app.py
```

PowerShell:

```powershell
$env:USE_HF_MODEL = "1"
$env:HF_MODEL = "CAMeL-Lab/bert-base-arabic-camelbert-da-sentiment"
streamlit run streamlit_app.py
```

### Enable Stable Diffusion enhancement

Install the optional dependencies:

```bash
pip install diffusers accelerate
```

Then enable the feature in Windows CMD:

```cmd
huggingface-cli login
set ENABLE_SD_IMAGE=1
set HF_HUB_DISABLE_XET=1
streamlit run streamlit_app.py
```

The first run downloads model weights. A CUDA-capable GPU is strongly
recommended. The standard marketing poster does not require Stable Diffusion
or a GPU.

### Configure an Amazon cookie

Use this only when Amazon returns no usable results:

```cmd
set AMAZON_COOKIE=paste-your-amazon.eg-cookie-here
streamlit run streamlit_app.py
```

Treat cookies as secrets. Do not save them in source files or commit them to a
repository.

## 7. Module reference

### `streamlit_app.py`

This is the application entry point.

Important responsibilities:

- Caches the sentiment analyzer with `st.cache_resource`.
- Accepts the query and product-count settings.
- Calls `scrape_product_reviews()`.
- Filters results for title relevance.
- Writes raw and analyzed CSV files.
- Classifies reviews and shows progress.
- Calls `analyze_product_sentiment()` for each product.
- Sorts products by `overall_score`.
- Renders Plotly charts, review cards, and exports.
- Calls the poster and optional image generation modules.

Important helpers:

| Function | Purpose |
|----------|---------|
| `load_sentiment_model()` | Loads and caches one analyzer instance |
| `save_reviews_to_csv(reviews, filename)` | Writes UTF-8 review data |
| `filter_reviews_by_search_query(reviews, query)` | Keeps products relevant to the query |
| `analyze_products_comparison(reviews)` | Groups, aggregates, and ranks products |
| `display_analysis_results(products, reviews)` | Renders the result dashboard |
| `render_marketing_poster(products, query)` | Creates the standard poster |
| `render_ai_enhanced_image(products, query)` | Creates the optional AI-enhanced image |

### `scraper.py`

The scraper uses `tls_client` for requests and Beautiful Soup for HTML parsing.

Public functions:

| Function | Return value |
|----------|--------------|
| `search_amazon(product_name, max_products=15)` | List of canonical Amazon product URLs |
| `get_product_details_from_page(html)` | Product title, price, seller, reviews link, and image |
| `get_product_image_url(html)` | Main product image URL or `None` |
| `parse_reviews_from_product_page(html, limit=None)` | Parsed review dictionaries |
| `scrape_product_reviews(name, max_products=15, max_reviews_per_product=50)` | Deduplicated review list enriched with product metadata |

Product relevance requires at least half of the meaningful query words to
appear in the product title. Duplicate reviews are removed by signature and
review text.

### `sentiment_analyzer.py`

The analyzer resolves its backend in this order:

1. Local model in `./best_transformer_model`.
2. Hugging Face model when `USE_HF_MODEL` is enabled.
3. Built-in heuristic fallback.

The heuristic combines the review star rating with Arabic and English
sentiment lexicons. Transformer failures fall back gracefully to the heuristic.

Public API:

```python
from sentiment_analyzer import SentimentAnalyzer

analyzer = SentimentAnalyzer().load_model()
label, confidence = analyzer.predict_sentiment(
    "هذا المنتج رائع جداً",
    rating="5",
)
```

`label` is `Positive` or `Negative`; `confidence` is between `0` and `1`.

### `poster_generator.py`

`generate_marketing_poster()` creates an RGB Pillow image. The default output
size is 1080×1350 pixels.

```python
from poster_generator import generate_marketing_poster, poster_to_png_bytes

poster = generate_marketing_poster(product)
png_bytes = poster_to_png_bytes(poster)
```

The generator tolerates missing fields and can use a supplied Pillow image or
download the product image URL. Install `arabic-reshaper` and `python-bidi` for
improved Arabic text shaping:

```bash
pip install arabic-reshaper python-bidi
```

### `image_generator.py`

Images are ranked using:

- Resolution
- Sharpness
- Optional CLIP similarity to the search query

`ProductImageEnhancer` uses Stable Diffusion img2img to create a clean
studio-style product photograph. Heavy model libraries are imported lazily, so
the normal application can run without Stable Diffusion.

## 8. Data contracts

### Review record

The application exports these review fields:

| Field | Meaning |
|-------|---------|
| `text` | Review body |
| `title` | Review title |
| `rating` | Parsed star rating |
| `language` | Detected language, such as `ar` or `en` |
| `review_id` | Product-scoped review identifier |
| `product_title` | Amazon product title |
| `product_link` | Canonical product URL |
| `product_price` | Scraped price or `N/A` |
| `product_id` | Amazon ASIN or generated fallback ID |
| `search_query` | Original user query |
| `sentiment` | `Positive`, `Negative`, or `N/A` before analysis |
| `confidence` | Prediction confidence or `N/A` before analysis |
| `date` | Review date |
| `country` | Review country |
| `reviewer_name` | Display name of the reviewer |
| `seller_name` | Product seller |
| `product_image` | Product image URL |

### Aggregated product record

| Field | Meaning |
|-------|---------|
| `product_id` | Product identifier |
| `product_title` | Product title |
| `product_link` | Product URL |
| `seller_name` | Seller |
| `product_price` | Price |
| `product_image` | Image URL |
| `total_reviews` | Number of analyzed reviews |
| `positive_count` | Positive review count |
| `negative_count` | Negative review count |
| `avg_confidence` | Mean prediction confidence |
| `overall_score` | Positive-review share from `0` to `1` |
| `rating` | Mean parsed star rating |

Products are ranked by `overall_score` in descending order.

## 9. Generated files

Each analysis may create:

```text
<query>_reviews_raw.csv
<query>_reviews_analyzed.csv
```

The CSV files are encoded as UTF-8. Generated CSV and PNG files are ignored by
the supplied `.gitignore`.

## 10. Model training

The training notebook is `arab-training.ipynb`. It downloads the Kaggle dataset:

```text
abdallaellaithy/330k-arabic-sentiment-reviews
```

Install the training environment:

```bash
pip install -r requirements-training.txt
```

The notebook is intended for a Kaggle or Google Colab GPU runtime. To use a
trained model automatically in the application, export the model and tokenizer
to:

```text
best_transformer_model/
```

The application checks this local directory before considering a remote model.

## 11. Testing

Install pytest and run the suite from the project directory:

```bash
pip install pytest
python -m pytest
```

Current tests cover:

- Product image extraction
- Sentiment aggregation
- Poster generation and PNG conversion
- Image scoring and selection
- Lightweight module imports

## 12. Troubleshooting

### No reviews found

- Try a shorter or more specific product query.
- Reduce the number of products.
- Wait before retrying if Amazon is rate-limiting requests.
- Supply `AMAZON_COOKIE` only when necessary.
- Amazon markup changes may require scraper selector updates.

### `ModuleNotFoundError`

Confirm that the virtual environment is active and reinstall dependencies:

```bash
pip install -r requirements.txt
```

### PowerShell blocks environment activation

For the current PowerShell process:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Alternatively, activate the environment from Windows CMD.

### Transformer does not load

- Check the terminal output for the model-loading error.
- Verify internet access and available disk space.
- Confirm that the model ID is valid.
- The application will continue with the heuristic backend.

### Stable Diffusion is slow or runs out of memory

- Disable `ENABLE_SD_IMAGE` and use the standard poster.
- Close other GPU-heavy programs.
- Confirm that PyTorch can access CUDA.
- CPU generation is supported by the code but is usually impractically slow.

### Scraping stops working after an Amazon update

Amazon can change its HTML structure without notice. Inspect the latest page
markup and update the selectors in `scraper.py`, especially those used for
product links, review containers, titles, ratings, and dates.

## 13. Security and responsible use

- Never commit cookies, Hugging Face tokens, or other credentials.
- Keep scraping volume modest and avoid aggressive repeated requests.
- Follow Amazon's terms and all applicable laws.
- Treat reviewer names and review content as user-generated data.
- Verify AI-generated marketing content before publishing it.
