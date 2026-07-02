from scraper import get_product_image_url


def test_extracts_largest_dynamic_image():
    html = """
    <html><body>
      <div id="imgTagWrapperId">
        <img id="landingImage" src="https://m.media-amazon.com/small.jpg"
             data-a-dynamic-image='{"https://m.media-amazon.com/small.jpg":[100,100],"https://m.media-amazon.com/large.jpg":[1500,1500]}'/>
      </div>
    </body></html>
    """
    assert get_product_image_url(html) == "https://m.media-amazon.com/large.jpg"


def test_prefers_data_old_hires():
    html = """
    <html><body>
      <img id="landingImage" src="https://m.media-amazon.com/small.jpg"
           data-old-hires="https://m.media-amazon.com/hires.jpg"/>
    </body></html>
    """
    assert get_product_image_url(html) == "https://m.media-amazon.com/hires.jpg"


def test_returns_none_when_no_image():
    assert get_product_image_url("<html><body>no image here</body></html>") is None
