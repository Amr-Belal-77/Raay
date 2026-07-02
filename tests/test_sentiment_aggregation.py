from sentiment_analyzer import analyze_product_sentiment


def test_analyze_product_sentiment_includes_image_and_price():
    reviews = [
        {"sentiment": "Positive", "confidence": 0.9, "rating": "5",
         "product_id": "A1", "product_title": "Test Phone",
         "product_link": "https://x/dp/A1", "seller_name": "S",
         "product_price": "1000.00",
         "product_image": "https://m.media-amazon.com/large.jpg"},
    ]
    out = analyze_product_sentiment(reviews, "A1")
    assert out["product_image"] == "https://m.media-amazon.com/large.jpg"
    assert out["product_price"] == "1000.00"
    assert out["positive_count"] == 1
    assert out["total_reviews"] == 1
