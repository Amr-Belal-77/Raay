# -*- coding: utf-8 -*-
"""
sentiment_analyzer.py
=====================
Language detection + sentiment analysis for the Amazon review pipeline.

Public API (imported by scraper.py and streamlit_app.py):
    detect_language(text)                            -> 'ar' | 'en' | 'unknown'
    SentimentAnalyzer().load_model()                 -> loads a backend
    SentimentAnalyzer().predict_sentiment(text, rating)
                                                     -> ('Positive'|'Negative', confidence_float)
    analyze_product_sentiment(reviews, product_id)   -> aggregated product dict

Backends
--------
By default this module uses a fast, dependency-light HEURISTIC classifier
(Arabic + English lexicons combined with the star rating) so the app runs
instantly and fully offline.

To use a real transformer ("AI") model instead, either:
  * place a fine-tuned model in ./best_transformer_model
    (this is what arab-training.ipynb produces), or
  * set the env var  USE_HF_MODEL=1  to auto-download a pretrained Arabic
    sentiment model (override the id with HF_MODEL=<repo>).

Top-level imports are kept light on purpose: scraper.py only needs
detect_language(), so transformers/torch are imported lazily inside
load_model() and never required just to scrape.
"""

import os
import re

# --------------------------------------------------------------------------- #
# Small sentiment lexicons for the heuristic fallback
# --------------------------------------------------------------------------- #
POSITIVE_WORDS_AR = {
    "ممتاز", "رائع", "جميل", "جيد", "حلو", "احسن", "أحسن", "افضل", "أفضل",
    "انصح", "أنصح", "ينصح", "مناسب", "سريع", "عالي", "عالية", "ممتازه",
    "ممتازة", "روعة", "روعه", "تحفة", "تحفه", "شكرا", "شكرًا", "مبسوط",
    "راضي", "راضى", "نظيف", "قوي", "قويه", "قوية", "اصلي", "أصلي", "مضمون",
    "يستحق", "استحق", "حبيته", "احببته", "أحببته", "زي الفل", "ممتازين",
}
NEGATIVE_WORDS_AR = {
    "سيء", "سيئ", "سيئة", "سيئه", "وحش", "وحشة", "رديء", "ردئ", "رديئة",
    "مقرف", "زفت", "غالي", "مغشوش", "تقليد", "مكسور", "متأخر", "متاخر",
    "بطيء", "بطيئة", "ماينفع", "لايصلح", "لا انصح", "لا أنصح", "مخيب",
    "خايب", "خربان", "تعبان", "ضعيف", "ضعيفة", "مشكلة", "مشكله", "عيب",
    "ندمت", "زعلان", "مش كويس", "مش حلو", "مو حلو", "مو زين", "خسارة",
    "خساره", "فاشل", "تالف", "معطوب",
}
POSITIVE_WORDS_EN = {
    "great", "excellent", "amazing", "awesome", "good", "perfect", "love",
    "loved", "nice", "best", "wonderful", "fantastic", "recommend", "fast",
    "quality", "worth", "happy", "satisfied", "beautiful", "durable", "solid",
    "reliable", "value", "genuine", "original", "comfortable",
}
NEGATIVE_WORDS_EN = {
    "bad", "terrible", "awful", "worst", "poor", "horrible", "hate", "broken",
    "cheap", "fake", "defective", "disappointed", "disappointing", "slow",
    "waste", "useless", "refund", "return", "damaged", "faulty", "expensive",
    "problem", "issue", "regret", "scam", "wrong", "late",
}

_ARABIC_RE = re.compile(r"[؀-ۿݐ-ݿࢠ-ࣿ]")
_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


# --------------------------------------------------------------------------- #
# Language detection
# --------------------------------------------------------------------------- #
def detect_language(text):
    """Return 'ar', 'en', or 'unknown' based on the share of Arabic letters."""
    if not text or not isinstance(text, str):
        return "unknown"
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return "unknown"
    arabic = sum(1 for c in letters if _ARABIC_RE.match(c))
    return "ar" if (arabic / len(letters)) >= 0.3 else "en"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _rating_to_float(rating):
    """Parse a rating like '4.0' -> 4.0; return None if not parseable."""
    if rating is None:
        return None
    try:
        return float(str(rating).strip())
    except (ValueError, TypeError):
        return None


def _lexicon_counts(text):
    """Count positive / negative lexicon hits (Arabic + English)."""
    lower = text.lower()
    tokens = set(_WORD_RE.findall(lower))
    pos = len(tokens & POSITIVE_WORDS_EN) + len(tokens & POSITIVE_WORDS_AR)
    neg = len(tokens & NEGATIVE_WORDS_EN) + len(tokens & NEGATIVE_WORDS_AR)
    # multi-word Arabic phrases (e.g. "لا انصح")
    for phrase in ("لا انصح", "لا أنصح", "مش كويس", "مش حلو", "زي الفل"):
        if phrase in lower:
            if phrase in ("مش كويس", "مش حلو"):
                neg += 1
            elif phrase.startswith("لا"):
                neg += 1
            else:
                pos += 1
    return pos, neg


# --------------------------------------------------------------------------- #
# Sentiment analyzer
# --------------------------------------------------------------------------- #
class SentimentAnalyzer:
    """Predicts Positive/Negative sentiment for a review.

    Tries, in order: a local fine-tuned model -> an optional HF download ->
    a fast heuristic. Whatever loads, predict_sentiment() has the same shape.
    """

    def __init__(self, model_dir="./best_transformer_model"):
        self.model_dir = model_dir
        self.pipeline = None
        self.backend = "heuristic"

    # -- loading ---------------------------------------------------------- #
    def load_model(self):
        use_hf = os.environ.get("USE_HF_MODEL", "").strip().lower() not in (
            "", "0", "false", "no",
        )
        try:
            if os.path.isdir(self.model_dir):
                self._load_transformer(self.model_dir)
            elif use_hf:
                model_id = os.environ.get(
                    "HF_MODEL", "CAMeL-Lab/bert-base-arabic-camelbert-da-sentiment"
                )
                self._load_transformer(model_id)
            else:
                print("[sentiment_analyzer] using built-in heuristic backend "
                      "(set USE_HF_MODEL=1 or add ./best_transformer_model for the AI model)")
        except Exception as e:  # noqa: BLE001 - degrade gracefully
            print(f"[sentiment_analyzer] transformer load failed ({e}); "
                  f"falling back to heuristic backend")
            self.pipeline = None
            self.backend = "heuristic"
        return self

    def _load_transformer(self, model_ref):
        from transformers import pipeline as hf_pipeline  # lazy import

        self.pipeline = hf_pipeline(
            "sentiment-analysis",
            model=model_ref,
            tokenizer=model_ref,
            truncation=True,
            max_length=512,
        )
        self.backend = "transformer"
        print(f"[sentiment_analyzer] loaded transformer model: {model_ref}")

    # -- prediction ------------------------------------------------------- #
    def predict_sentiment(self, text, rating=None):
        """Return (label, confidence) where label is 'Positive'/'Negative'
        and confidence is a float in [0, 1]."""
        text = (text or "").strip()

        if self.backend == "transformer" and self.pipeline is not None and text:
            try:
                out = self.pipeline(text[:2000])[0]
                label = str(out.get("label", "")).lower()
                score = float(out.get("score", 0.5))
                if any(k in label for k in ("pos", "positive", "label_1", "1")):
                    return "Positive", round(score, 4)
                if any(k in label for k in ("neg", "negative", "label_0", "0")):
                    return "Negative", round(score, 4)
                # neutral / unknown label -> fall through to heuristic + rating
            except Exception as e:  # noqa: BLE001
                print(f"[sentiment_analyzer] inference error: {e}; using heuristic")

        return self._heuristic_predict(text, rating)

    def _heuristic_predict(self, text, rating):
        signals = []

        r = _rating_to_float(rating)
        if r is not None:
            # map a 1..5 star rating onto [-1, 1] centred at 3
            signals.append(max(-1.0, min(1.0, (r - 3.0) / 2.0)))

        pos, neg = _lexicon_counts(text)
        if pos or neg:
            signals.append((pos - neg) / (pos + neg))

        score = sum(signals) / len(signals) if signals else 0.0
        label = "Positive" if score >= 0 else "Negative"
        confidence = round(min(0.99, 0.55 + abs(score) * 0.44), 4)
        return label, confidence


# --------------------------------------------------------------------------- #
# Product-level aggregation
# --------------------------------------------------------------------------- #
def analyze_product_sentiment(reviews, product_id="unknown"):
    """Aggregate already-analyzed reviews for a single product into the dict
    shape that streamlit_app.py expects."""
    if not reviews:
        return None

    total = len(reviews)
    positive = sum(1 for r in reviews if r.get("sentiment") == "Positive")
    negative = sum(1 for r in reviews if r.get("sentiment") == "Negative")

    conf_vals = []
    for r in reviews:
        c = _rating_to_float(r.get("confidence"))
        if c is not None:
            conf_vals.append(c)
    avg_conf = round(sum(conf_vals) / len(conf_vals), 4) if conf_vals else 0.0

    ratings = [v for v in (_rating_to_float(r.get("rating")) for r in reviews)
               if v is not None]
    avg_rating = round(sum(ratings) / len(ratings), 2) if ratings else "N/A"

    first = reviews[0]
    return {
        "product_id": first.get("product_id", product_id),
        "product_title": first.get("product_title", "Unknown Product"),
        "product_link": first.get("product_link", "#"),
        "seller_name": first.get("seller_name", "N/A"),
        "product_price": first.get("product_price", "N/A"),
        "product_image": first.get("product_image"),
        "total_reviews": total,
        "positive_count": positive,
        "negative_count": negative,
        "avg_confidence": avg_conf,
        # overall_score = share of positive reviews (0..1); drives ranking + color
        "overall_score": round(positive / total, 4) if total else 0.0,
        "rating": avg_rating,
    }


if __name__ == "__main__":
    # quick smoke test
    a = SentimentAnalyzer().load_model()
    samples = [
        ("هذا المنتج رائع جداً وأنصح بشرائه، جودة ممتازة", "5"),
        ("المنتج سيء جداً ولا أنصح به، جودة رديئة ووصل متأخر", "1"),
        ("Great quality and fast shipping, highly recommend", "5"),
        ("Terrible product, broke after one day, waste of money", "1"),
    ]
    for text, rating in samples:
        print(a.predict_sentiment(text, rating), "|", detect_language(text), "|", text[:40])
