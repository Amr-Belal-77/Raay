import re
import json
import os
from bs4 import BeautifulSoup
import tls_client
import time
import random
from urllib.parse import quote_plus
from sentiment_analyzer import detect_language

session = tls_client.Session(client_identifier="chrome_120")
headers = {
    'accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8,application/signed-exchange;v=b3;q=0.7',
    'accept-language': 'en-US,en;q=0.9,ar;q=0.8',
    'accept-encoding': 'gzip, deflate, br',
    'upgrade-insecure-requests': '1',
    'sec-ch-ua': '"Not_A Brand";v="8", "Chromium";v="120", "Google Chrome";v="120"',
    'sec-ch-ua-mobile': '?0',
    'sec-ch-ua-platform': '"Windows"',
    'sec-fetch-dest': 'document',
    'sec-fetch-mode': 'navigate',
    'sec-fetch-site': 'none',
    'sec-fetch-user': '?1',
    'cache-control': 'max-age=0',
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    # Optional: set your own Amazon cookie via the AMAZON_COOKIE env var
    # if scraping returns no results. Left empty by default (no personal data).
    'cookie': os.environ.get('AMAZON_COOKIE', ''),
}

def fetch_html(url, delay=True, save_to_file=False, filename=None):
    if delay:
        time.sleep(random.uniform(2, 5))
    
    try:
        response = session.get(url, headers=headers, timeout_seconds=60, allow_redirects=True)
        if response.status_code == 200 and response.text:
            return response.text
        else:
            print(f"Error fetching {url}: Status Code {response.status_code}")
            return None
    except Exception as e:
        print(f"Error fetching {url}: {e}")
        return None

def is_product_relevant(product_title, search_query):
    if not product_title or not search_query:
        return False
    
    title_lower = product_title.lower()
    query_lower = search_query.lower()
    
    query_words = query_lower.split()
    
    matching_words = 0
    for word in query_words:
        if len(word) > 2 and word in title_lower: 
            matching_words += 1
    
    relevance_ratio = matching_words / len(query_words) if query_words else 0
    return relevance_ratio >= 0.5 

def title_contains_all_query_words(product_title, search_query):
    if not product_title or not search_query:
        return False
    title_lower = product_title.lower()
    words = [w for w in search_query.lower().split() if w]
    return all(w in title_lower for w in words)
def search_amazon(product_name, max_products=15):
    encoded_product_name = quote_plus(product_name)
    search_url = f"https://www.amazon.eg/s?k={encoded_product_name}"
    print(f"Searching for: {product_name} at {search_url}")
    
    search_filename = f"search_results_{product_name.replace(' ', '_')}.html"
    html_content = fetch_html(search_url, save_to_file=False, filename=search_filename)
    
    if html_content:
        soup = BeautifulSoup(html_content, 'html.parser')
        product_links = []
        
        product_containers = soup.find_all('div', {'data-component-type': 's-search-result'})
        
        for container in product_containers:
            title_element = container.find('h2', class_='a-size-mini')
            if not title_element:
                title_element = container.find('span', class_='a-size-medium')
            if not title_element:
                title_element = container.find('span', class_='a-size-base-plus')
            
            product_title = ''
            if title_element:
                product_title = title_element.get_text(strip=True)
            
            link_element = container.find('a', href=True)
            if link_element:
                href = link_element.get('href')
                if href and '/dp/' in href:
                    if any(skip in href for skip in ['aax-eu.amazon', '/gp/slredirect', '/x/c/', 'adnxs.com']):
                        continue
                    
                    if href.startswith('/'):
                        full_link = 'https://www.amazon.eg' + href.split('/ref=')[0]
                    else:
                        full_link = href.split('/ref=')[0]
                    
                    if 'amazon.eg' in full_link and '/dp/' in full_link:
                        dp_match = re.search(r'/dp/([A-Z0-9]{10})', full_link)
                        if dp_match:
                            product_id = dp_match.group(1)
                            clean_link = f"https://www.amazon.eg/dp/{product_id}"
                            
                            if is_product_relevant(product_title, product_name):
                                if clean_link not in product_links and len(product_links) < max_products:
                                    product_links.append(clean_link)
                                    print(f"Added relevant product {len(product_links)}/{max_products}: {product_title[:60]}...")
                                elif len(product_links) >= max_products:
                                    print(f"Reached maximum products limit ({max_products})")
                                    break
                            else:
                                print(f"Skipped irrelevant product: {product_title[:60]}...")
        
        if not product_links:
            print("No relevant products found with container method, trying fallback...")
            for link in soup.find_all('a', href=True):
                href = link.get('href')
                if href and '/dp/' in href:
                    if any(skip in href for skip in ['aax-eu.amazon', '/gp/slredirect', '/x/c/', 'adnxs.com']):
                        continue
                    
                    if href.startswith('/'):
                        full_link = 'https://www.amazon.eg' + href.split('/ref=')[0]
                    else:
                        full_link = href.split('/ref=')[0]
                    
                    if 'amazon.eg' in full_link and '/dp/' in full_link and len(product_links) < max_products:
                        dp_match = re.search(r'/dp/([A-Z0-9]{10})', full_link)
                        if dp_match:
                            product_id = dp_match.group(1)
                            clean_link = f"https://www.amazon.eg/dp/{product_id}"
                            if clean_link not in product_links:
                                product_links.append(clean_link)
                    elif len(product_links) >= max_products:
                        break
        
        print(f"Found {len(product_links)} relevant product links")
        return product_links  
    return []

def get_product_details_from_page(html_content):
    soup = BeautifulSoup(html_content, 'html.parser')
    details = {}

    title_tag = soup.find('span', id='productTitle')
    if title_tag:
        details['title'] = title_tag.get_text(strip=True)

    price_whole = soup.find('span', class_='a-price-whole')
    price_fraction = soup.find('span', class_='a-price-fraction')
    if price_whole and price_fraction:
        details['price'] = f"{price_whole.get_text(strip=True)}{price_fraction.get_text(strip=True)}"
    elif price_whole:
        details['price'] = price_whole.get_text(strip=True)
    else:
        details['price'] = 'N/A'

    reviews_link_tag = None
    selectors = [
        {'data-hook': 'see-all-reviews-link-foot'},
        {'data-hook': 'see-all-reviews'},
        {'class': 'a-link-emphasis a-text-bold'},
        {'href': re.compile(r'/product-reviews/')},
    ]
    
    for selector in selectors:
        reviews_link_tag = soup.find('a', selector)
        if reviews_link_tag:
            break
    
    if reviews_link_tag:
        href = reviews_link_tag.get('href')
        if href:
            if href.startswith('/'):
                details['reviews_link'] = 'https://www.amazon.eg' + href
            else:
                details['reviews_link'] = href
    
    details['num_sellers'] = 'N/A'
    
    # Extract seller name
    seller_name = 'N/A'
    # Try multiple selectors for seller information
    seller_selectors = [
        'a.offer-display-feature-text-message',  # Primary selector
        'span.offer-display-feature-text-message',  # Alternative selector
        'a#sellerProfileTriggerId' 
    ]
    
    for selector in seller_selectors:
        seller_element = soup.select_one(selector)
        if seller_element:
            seller_text = seller_element.get_text(strip=True)
            if seller_text and seller_text != 'N/A':
                seller_name = seller_text
                break
    
    details['seller_name'] = seller_name
    details['product_image'] = _extract_product_image(soup)

    return details


def _extract_product_image(soup):
    """Return the best product image URL from an already-parsed product page, or None."""
    candidates = []
    landing = soup.find('img', id='landingImage')
    if landing:
        candidates.append(landing)
    wrapper = soup.find(id='imgTagWrapperId')
    if wrapper:
        wimg = wrapper.find('img')
        if wimg and wimg is not landing:
            candidates.append(wimg)

    for img in candidates:
        hires = img.get('data-old-hires')
        if hires and hires.startswith('http'):
            return hires
        dyn = img.get('data-a-dynamic-image')
        if dyn:
            try:
                data = json.loads(dyn)
                if data:
                    # value is [width, height]; pick the largest-area URL
                    best = max(data.items(), key=lambda kv: kv[1][0] * kv[1][1])
                    return best[0]
            except (ValueError, TypeError, KeyError, IndexError):
                pass
        src = img.get('src')
        if src and src.startswith('http'):
            return src
    return None


def get_product_image_url(html_content):
    """Parse product-page HTML and return the main product image URL, or None."""
    soup = BeautifulSoup(html_content, 'html.parser')
    return _extract_product_image(soup)


def parse_reviews_from_product_page(html_content, limit=None):
    soup = BeautifulSoup(html_content, 'html.parser')
    reviews = []
    processed_review_ids = set() 

    # amazon.eg now uses <div data-hook="review">; older pages used <li>
    review_containers = soup.find_all(['li', 'div'], attrs={'data-hook': 'review'})

    for idx, container in enumerate(review_containers):
        if limit is not None and len(reviews) >= limit:
            break
        review_id = container.get('id') or f"_pos_{idx}"
        if review_id in processed_review_ids:
            continue
        processed_review_ids.add(review_id)

        review = {}

        review_text = 'N/A'
        # newer markup: data-hook="reviewText"
        body = container.find(attrs={'data-hook': 'reviewText'})
        if not body:
            # older markup: span[data-hook="review-body"] (> review-collapsed)
            review_body = container.find('span', {'data-hook': 'review-body'})
            if review_body:
                body = review_body.find('div', {'data-hook': 'review-collapsed'}) or review_body
        if body:
            raw = re.sub(r'\s+', ' ', body.get_text(' ', strip=True)).strip()
            for junk in ('Read more', 'Read less',
                         'Brief content visible, double tap to read full content.',
                         'Full content visible, double tap to read brief content.'):
                raw = raw.replace(junk, ' ')
            review_text = re.sub(r'\s+', ' ', raw).strip() or 'N/A'

        review['text'] = review_text
        
        rating = 'N/A'
        rating_element = (container.find(attrs={'data-hook': 'review-star-rating'})
                          or container.find(attrs={'data-hook': 'cmps-review-star-rating'}))
        if rating_element:
            rating_span = rating_element.find('span', class_='a-icon-alt')
            if rating_span:
                # accept both "4.0 out of 5" and "3 out of 5"
                rating_match = re.search(r'(\d+(?:\.\d+)?)\s+out of', rating_span.get_text(strip=True))
                if rating_match:
                    rating = rating_match.group(1)

        review['rating'] = rating
        
        title = 'N/A'
        # newer markup: data-hook="reviewTitle"; older: a/span data-hook="review-title"
        title_element = (container.find(attrs={'data-hook': 'reviewTitle'})
                         or container.find('a', {'data-hook': 'review-title'})
                         or container.find('span', {'data-hook': 'review-title'}))
        if title_element:
            for span in title_element.find_all('span'):
                span_text = span.get_text(strip=True)
                span_classes = span.get('class', [])
                if (span_text and
                    'out of' not in span_text and
                    'stars' not in span_text and
                    'a-icon-alt' not in span_classes and
                    'a-letter-space' not in span_classes):
                    title = span_text
                    break
            if title == 'N/A':
                t = re.sub(r'^\d+(?:\.\d+)?\s+out of\s+\d+\s+stars?', '',
                           title_element.get_text(' ', strip=True)).strip()
                if t:
                    title = t

        review['title'] = title
        
        date = 'N/A'
        date_element = container.find('span', {'data-hook': 'review-date'})
        if date_element:
            date_text = date_element.get_text(strip=True)
            date_match = re.search(r'on\s+(.+)$', date_text)
            if date_match:
                date = date_match.group(1)
            else:
                date = date_text
        
        review['date'] = date
        
        country = 'N/A'
        date_element = container.find('span', {'data-hook': 'review-date'})
        if date_element:
            date_full_text = date_element.get_text(strip=True)
            country_match = re.search(r'Reviewed in (.+?) on', date_full_text)
            if country_match:
                country = country_match.group(1)
        
        review['country'] = country
        
        reviewer_name = 'N/A'
        reviewer_element = container.find('span', class_='a-profile-name')
        if reviewer_element:
            reviewer_name = reviewer_element.get_text(strip=True)
        else:
            reviewer_link = container.find('a', class_='a-profile')
            if reviewer_link:
                reviewer_span = reviewer_link.find('span', class_='a-profile-name')
                if reviewer_span:
                    reviewer_name = reviewer_span.get_text(strip=True)
        
        review['reviewer_name'] = reviewer_name
        
        language = detect_language(review['text'])
        review['language'] = language
        
        
        if review['text'] != 'N/A' and len(review['text']) > 5:
            reviews.append(review)
    
    return reviews

def parse_reviews_from_html(html_content, limit=5):
    soup = BeautifulSoup(html_content, 'html.parser')
    reviews = []

    review_containers = soup.find_all("li", {"data-hook": "review"})
    if not review_containers:
        review_containers = soup.find_all("div", class_=re.compile(r"a-section review aok-relative"))
    if not review_containers:
        review_containers = soup.find_all("div", class_=re.compile(r"review-body"))

    for container in review_containers:
        if len(reviews) >= limit: 
            break
        review = {}

        text_tag = container.find("span", class_="review-text-content")
        if text_tag:
            review["text"] = " ".join(text_tag.get_text(strip=True).split())

        rating_tag = container.find('i', {'data-hook': 'review-star-rating'}) or container.find('span', class_='a-icon-alt')
        if rating_tag:
            rating_text = rating_tag.get_text(strip=True)
            rating_match = re.search(r'(\d+\.?\d*)', rating_text)
            review['rating'] = rating_match.group(1) if rating_match else 'N/A'

        date_tag = container.find('span', {'data-hook': 'review-date'}) or container.find('span', class_='review-date')
        if date_tag:
            review['date'] = date_tag.get_text(strip=True)
        if review.get('text') or review.get('rating') != 'N/A':
            reviews.append(review)
    
    return reviews

def scrape_product_reviews(product_name, max_products=15, max_reviews_per_product=50):
    print(f"Starting full automation scraper for: {product_name}")
    product_links = search_amazon(product_name, max_products=max_products)
    all_reviews = []
    seen_reviews = set() 

    if not product_links:
        print(f"No product links found for {product_name}.")
        return []
    
    print(f"Found {len(product_links)} products to process.")
    
    for i, link in enumerate(product_links):
        product_id = re.search(r'/dp/([A-Z0-9]{10})', link).group(1) if re.search(r'/dp/([A-Z0-9]{10})', link) else f"product_{i+1}"
        print(f"\nProcessing product {i+1}/{len(product_links)}: {link}")
        
        product_html = fetch_html(link, save_to_file=False, filename=None)
        
        if product_html:
            product_details = get_product_details_from_page(product_html)
            print(f"Product: {product_details.get('title', 'N/A')[:50]}...")
            print(f"Seller: {product_details.get('seller_name', 'N/A')}")
            
            title_value = product_details.get('title', '')
            # relevance = at least half the query words appear in the title
            # (requiring ALL words stranded many valid searches -> "No reviews found")
            if not title_value or not is_product_relevant(title_value, product_name):
                print("Skipping product: title not relevant to search query")
                continue
            
            print(f"Extracting reviews from product page (max: {max_reviews_per_product})...")
            reviews = parse_reviews_from_product_page(product_html, limit=max_reviews_per_product)
            print(f"Found {len(reviews)} reviews on product page.")
            
            for j, review in enumerate(reviews):
                review_signature = f"{review['text'][:50]}_{review['date']}_{review['rating']}"
                
                if review_signature not in seen_reviews:
                    seen_reviews.add(review_signature)
                    review['product_title'] = product_details.get('title', 'N/A')
                    review['product_price'] = product_details.get('price', 'N/A')
                    review['product_link'] = link
                    review['seller_name'] = product_details.get('seller_name', 'N/A')
                    review['product_id'] = product_id
                    review['search_query'] = product_name
                    review['review_id'] = f"{product_id}_{j+1}"
                    review['sentiment'] = 'N/A'
                    review['confidence'] = 'N/A'
                    review['product_image'] = product_details.get('product_image', 'N/A')
                    all_reviews.append(review)
        else:
            print(f"Could not fetch product page: {link}")
    
    unique_reviews = []
    seen_texts = set()
    
    for review in all_reviews:
        if review['text'] not in seen_texts:
            unique_reviews.append(review)
            seen_texts.add(review['text'])
    
    print(f"\nTotal unique reviews collected: {len(unique_reviews)}")
    return unique_reviews
