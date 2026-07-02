# -*- coding: utf-8 -*-
"""
Professional Amazon Sentiment Analysis Streamlit Application
Optimized version without library conflicts
"""

import os
import sys
import pandas as pd
import csv
from collections import defaultdict
from datetime import datetime
import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import Streamlit and visualization libraries only when needed
def import_streamlit_modules():
    """Import Streamlit modules when needed"""
    global st, px, go
    import streamlit as st
    import plotly.express as px
    import plotly.graph_objects as go
    return st, px, go

# Import our custom modules
try:
    from scraper import scrape_product_reviews
    from sentiment_analyzer import SentimentAnalyzer, analyze_product_sentiment
except ImportError as e:
    print(f"Could not import required modules: {e}")
    sys.exit(1)

# Initialize Streamlit modules
st, px, go = import_streamlit_modules()

# ===== Global Model Loading (Load Once) =====
@st.cache_resource
def load_sentiment_model():
    """Load sentiment analysis model once and cache it"""
    try:
        analyzer = SentimentAnalyzer()
        analyzer.load_model()
        return analyzer
    except Exception as e:
        st.error(f"Failed to load sentiment analysis model: {e}")
        return None

# ===== Helper Functions =====
def save_reviews_to_csv(reviews, filename):
    """Save reviews to CSV file"""
    if not reviews:
        return False
    
    try:
        fieldnames = ['text', 'title', 'rating', 'language', 'review_id',
                     'product_title', 'product_link', 'product_price',
                     'product_id', 'search_query', 'sentiment', 'confidence',
                     'date', 'country', 'reviewer_name', 'seller_name', 'product_image']

        with open(filename, 'w', newline='', encoding='utf-8') as csvfile:
            # extrasaction='ignore' guards against any future extra keys on a review dict
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(reviews)
        
        return True
    except Exception as e:
        st.error(f"Error saving reviews: {e}")
        return False

def filter_reviews_by_search_query(reviews, search_query):
    if not reviews or not search_query:
        return reviews
    # keep reviews whose product title matches at least half the query words
    # (short words like "16" are ignored); fall back to all reviews if this
    # would strand the user with nothing.
    words = [w for w in search_query.lower().split() if len(w) > 2]
    if not words:
        return reviews
    filtered = []
    for r in reviews:
        title = str(r.get('product_title', '')).lower()
        matches = sum(1 for w in words if w in title)
        if matches / len(words) >= 0.5:
            filtered.append(r)
    return filtered if filtered else reviews

def analyze_products_comparison(analyzed_reviews):
    """Compare and rank products"""
    if not analyzed_reviews:
        return []
    
    # Group reviews by product ID
    products = defaultdict(list)
    for review in analyzed_reviews:
        product_id = review.get('product_id', 'unknown')
        if product_id and product_id != 'unknown':
            products[product_id].append(review)
    
    # If no separate products found, analyze all Arabic reviews as one product
    if not products:
        arabic_reviews = [r for r in analyzed_reviews if r.get('language') == 'ar']
        if arabic_reviews:
            analysis = analyze_product_sentiment(arabic_reviews, 'all_products')
            return [analysis] if analysis else []
    
    # Analyze each product
    products_analysis = []
    for product_id, reviews in products.items():
        analysis = analyze_product_sentiment(reviews, product_id)
        if analysis:
            products_analysis.append(analysis)
    
    # Sort products by overall_score (descending)
    products_analysis.sort(key=lambda x: x.get('overall_score', 0), reverse=True)
    
    return products_analysis

# ===== Page Configuration =====
st.set_page_config(
    page_title="Amazon Sentiment Analysis",
    page_icon="A",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ===== Enterprise-Level CSS Styling =====
st.markdown("""
<style>
    /* Import Premium Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700;800&family=Inter:wght@300;400;500;600;700&display=swap');
    
    /* Global Reset & Base Styles */
    .main {
        padding: 0;
        font-family: 'Poppins', sans-serif;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        min-height: 100vh;
    }
    
    .block-container {
        padding: 2rem;
        max-width: 1400px;
    }
    
    /* Hero Section - Premium Header */
    .hero-section {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 4rem 3rem;
        border-radius: 25px;
        margin-bottom: 3rem;
        position: relative;
        overflow: hidden;
        box-shadow: 0 30px 80px rgba(0, 0, 0, 0.3);
    }
    
    .hero-section::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        bottom: 0;
        background: url("data:image/svg+xml,%3Csvg width='60' height='60' viewBox='0 0 60 60' xmlns='http://www.w3.org/2000/svg'%3E%3Cg fill='none' fill-rule='evenodd'%3E%3Cg fill='%23ffffff' fill-opacity='0.05'%3E%3Ccircle cx='30' cy='30' r='2'/%3E%3C/g%3E%3C/g%3E%3C/svg%3E") repeat;
        animation: backgroundMove 20s linear infinite;
    }
    
    @keyframes backgroundMove {
        0% { transform: translateX(0) translateY(0); }
        100% { transform: translateX(60px) translateY(60px); }
    }
    
    .hero-content {
        position: relative;
        z-index: 2;
        text-align: center;
    }
    
    .hero-title {
        font-family: 'Poppins', sans-serif;
        font-size: 4rem;
        font-weight: 800;
        background: linear-gradient(135deg, #ffffff 0%, #e8f4fd 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 1rem;
        text-shadow: 0 4px 20px rgba(255, 255, 255, 0.3);
        letter-spacing: -1px;
    }
    
    .hero-subtitle {
        font-size: 1.5rem;
        color: #b8d4f0;
        font-weight: 400;
        margin-bottom: 2rem;
        letter-spacing: 0.5px;
    }
    
    .hero-features {
        display: flex;
        justify-content: center;
        gap: 3rem;
        margin-top: 2rem;
        flex-wrap: wrap;
    }
    
    .hero-feature {
        background: rgba(255, 255, 255, 0.1);
        padding: 1rem 2rem;
        border-radius: 50px;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.2);
        color: white;
        font-weight: 500;
        transition: all 0.4s ease;
    }
    
    .hero-feature:hover {
        background: rgba(255, 255, 255, 0.2);
        transform: translateY(-3px);
        box-shadow: 0 10px 30px rgba(255, 255, 255, 0.1);
    }
    
    /* Enhanced Metrics Cards */
    .metrics-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
        gap: 2rem;
        margin: 3rem 0;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #ffffff 0%, #f8faff 100%);
        padding: 2.5rem;
        border-radius: 20px;
        box-shadow: 0 20px 50px rgba(0, 0, 0, 0.1);
        border: 1px solid rgba(255, 255, 255, 0.5);
        position: relative;
        overflow: hidden;
        transition: all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275);
    }
    
    .metric-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 4px;
        background: linear-gradient(90deg, #667eea, #764ba2);
    }
    
    .metric-card:hover {
        transform: translateY(-10px) scale(1.02);
        box-shadow: 0 30px 70px rgba(0, 0, 0, 0.15);
    }
    
    .metric-icon {
        width: 60px;
        height: 60px;
        background: linear-gradient(135deg, #667eea, #764ba2);
        border-radius: 15px;
        display: flex;
        align-items: center;
        justify-content: center;
        margin-bottom: 1.5rem;
        font-size: 1.5rem;
        color: white;
        box-shadow: 0 10px 30px rgba(102, 126, 234, 0.3);
    }
    
    .metric-value {
        font-size: 3rem;
        font-weight: 700;
        color: #1e293b;
        margin-bottom: 0.5rem;
        background: linear-gradient(135deg, #1e293b 0%, #475569 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    
    .metric-label {
        font-size: 1.1rem;
        color: #64748b;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    /* Section Headers Premium */
    .section-header {
        font-family: 'Poppins', sans-serif;
        font-size: 2.5rem;
        font-weight: 700;
        color: #1e293b;
        margin: 4rem 0 2rem 0;
        position: relative;
        text-align: center;
    }
    
    .section-header::after {
        content: '';
        position: absolute;
        bottom: -10px;
        left: 50%;
        transform: translateX(-50%);
        width: 100px;
        height: 4px;
        background: linear-gradient(90deg, #667eea, #764ba2);
        border-radius: 2px;
    }
    
    /* Premium Chart Containers */
    .chart-container {
        background: linear-gradient(135deg, #ffffff 0%, #f8faff 100%);
        padding: 2.5rem;
        border-radius: 25px;
        box-shadow: 0 25px 60px rgba(0, 0, 0, 0.1);
        margin: 2rem 0;
        border: 1px solid rgba(255, 255, 255, 0.5);
        transition: all 0.4s ease;
    }
    
    .chart-container:hover {
        transform: translateY(-5px);
        box-shadow: 0 35px 80px rgba(0, 0, 0, 0.15);
    }
    
    .chart-title {
        font-size: 1.5rem;
        font-weight: 600;
        color: #1e293b;
        margin-bottom: 1.5rem;
        text-align: center;
    }
    
    /* Product Cards Premium */
    .product-card {
        background: linear-gradient(135deg, #ffffff 0%, #f8faff 100%);
        padding: 2rem;
        border-radius: 15px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.08);
        border: 1px solid rgba(102, 126, 234, 0.15);
        transition: all 0.3s ease;
        position: relative;
        overflow: hidden;
        margin: 0.3rem 0;
        width: 100%;
        min-height: 200px;
    }
    
    .product-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 4px;
        background: linear-gradient(90deg, #667eea, #764ba2);
    }
    
    .product-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 15px 35px rgba(102, 126, 234, 0.15);
        border-color: rgba(102, 126, 234, 0.2);
    }
    
    /* Sentiment Labels */
    .positive {
        background: linear-gradient(135deg, #10b981, #059669);
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        font-weight: 500;
        font-size: 0.9rem;
        display: inline-block;
        box-shadow: 0 4px 15px rgba(16, 185, 129, 0.3);
    }
    
    .negative {
        background: linear-gradient(135deg, #ef4444, #dc2626);
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        font-weight: 500;
        font-size: 0.9rem;
        display: inline-block;
        box-shadow: 0 4px 15px rgba(239, 68, 68, 0.3);
    }
    
    .neutral {
        background: linear-gradient(135deg, #6b7280, #4b5563);
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        font-weight: 500;
        font-size: 0.9rem;
        display: inline-block;
        box-shadow: 0 4px 15px rgba(107, 114, 128, 0.3);
    }
    
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 15px;
        padding: 1rem 2.5rem;
        font-weight: 600;
        font-size: 1.1rem;
        transition: all 0.4s ease;
        box-shadow: 0 8px 25px rgba(102, 126, 234, 0.3);
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    .stButton > button:hover {
        transform: translateY(-3px);
        box-shadow: 0 12px 35px rgba(102, 126, 234, 0.4);
    }
    
    .stTextInput > div > div > input {
        border-radius: 15px;
        border: 2px solid #e2e8f0;
        padding: 1rem;
        font-size: 1rem;
        transition: all 0.3s ease;
    }
    
    .stTextInput > div > div > input:focus {
        border-color: #667eea;
        box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
    }
    
    /* Responsive Design */
    @media (max-width: 768px) {
        .hero-title {
            font-size: 2.5rem;
        }
        
        .hero-features {
            flex-direction: column;
            align-items: center;
            gap: 1rem;
        }
        
        .metrics-grid {
            grid-template-columns: 1fr;
        }
    }
</style>
""", unsafe_allow_html=True)

# ===== Main Application =====
def main():
    # Hero Section
    st.markdown("""
    <div class="hero-section">
        <div class="hero-content">
            <h1 class="hero-title">Amazon Sentiment Analysis</h1>
            <p class="hero-subtitle">AI-Powered Product Review Analysis Platform</p>
            <div class="hero-features">
                <div class="hero-feature">Advanced AI Analysis</div>
                <div class="hero-feature">Real-time Insights</div>
                <div class="hero-feature">Product Comparison</div>
                <div class="hero-feature">Professional Reports</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.markdown("""
        <div style="text-align: center; padding: 2rem 0;">
            <h2 style="color: #1e293b; font-weight: 700; margin-bottom: 0.5rem;">Analysis Control</h2>
            <p style="color: #64748b; font-size: 0.9rem;">Configure your sentiment analysis</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Search query input
        search_query = st.text_input(
            "Product Search Query",
            placeholder="e.g., iPhone 15, Samsung Galaxy, MacBook Pro",
            help="Enter the product name or category you want to analyze"
        )
        
        # Product count selection
        max_products = st.slider(
            "Number of Products to Analyze",
            min_value=1,
            max_value=20,
            value=5,
            step=1,
            help="Select how many products to search and analyze"
        )
        
        st.markdown("""
        <div style="margin: 2rem 0; padding: 1.5rem; background: linear-gradient(135deg, #f8faff 0%, #e8f4fd 100%); border-radius: 15px; border: 1px solid #e2e8f0;">
            <h4 style="color: #1e293b; margin-bottom: 1rem; font-size: 1.1rem;">Analysis Features</h4>
            <ul style="color: #64748b; font-size: 0.9rem; margin: 0; padding-left: 1.2rem;">
                <li>Automatic review scraping</li>
                <li>AI sentiment classification</li>
                <li>Product comparison ranking</li>
                <li>Professional visualizations</li>
                <li>Exportable CSV reports</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
        # Analysis button
        analyze_button = st.button(
            "Start Analysis",
            type="primary",
            use_container_width=True
        )
        
        # Analysis configuration
        st.markdown(f"""
        <div style="margin: 1rem 0; padding: 1rem; background: linear-gradient(135deg, #e8f4fd 0%, #f0f9ff 100%); border-radius: 10px; border-left: 4px solid #667eea;">
            <p style="color: #1e293b; margin: 0; font-size: 0.9rem;"><strong>Analysis Settings:</strong> Will analyze {max_products} products with optimized performance</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Main content area
    if analyze_button and search_query:
        # Enhanced loading interface
        st.markdown("""<div style="text-align: center; padding: 2rem; background: linear-gradient(135deg, #f8faff 0%, #e8f4fd 100%); border-radius: 15px; margin: 2rem 0;">
            <div style="color: #1e293b; font-weight: 600; font-size: 1.2rem;">Initializing AI Analysis...</div>
        </div>""", unsafe_allow_html=True)
        
        # Load sentiment model
        with st.spinner("Loading sentiment analysis model..."):
            analyzer = load_sentiment_model()
            if not analyzer:
                st.error("Failed to load sentiment analysis model")
                return
        
        # Create progress bar with enhanced styling
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # Scraping phase
        with st.spinner(f"Scraping reviews for '{search_query}' ({max_products} products)..."):
            try:
                reviews = scrape_product_reviews(search_query, max_products=max_products)
                reviews = filter_reviews_by_search_query(reviews, search_query)
                if not reviews:
                    st.error("No reviews found. Please try a different search query.")
                    return
                
                # Save raw reviews
                raw_filename = f"{search_query.replace(' ', '_')}_reviews_raw.csv"
                save_reviews_to_csv(reviews, raw_filename)
                
            except Exception as e:
                st.error(f"Error during scraping: {e}")
                return
        
        analyzed_reviews = []
        for i, review in enumerate(reviews):
            # Update progress
            progress = (i + 1) / len(reviews)
            progress_bar.progress(progress)
            status_text.markdown(f"<div style='text-align: center; color: #1e293b; font-weight: 600; font-size: 1.1rem; margin: 1rem 0;'>Analyzing review {i+1}/{len(reviews)}</div>", unsafe_allow_html=True)
            
            # Analyze sentiment
            try:
                sentiment, confidence = analyzer.predict_sentiment(
                    review.get('text', ''), 
                    review.get('rating')
                )
                
                review['sentiment'] = sentiment
                review['confidence'] = confidence
                analyzed_reviews.append(review)
                
            except Exception as e:
                st.warning(f"Error analyzing review {i+1}: {e}")
                continue
        
        # Clear progress indicators
        progress_bar.empty()
        status_text.empty()
        
        if not analyzed_reviews:
            st.error("No reviews could be analyzed")
            return
        
        # Save analyzed reviews
        analyzed_filename = f"{search_query.replace(' ', '_')}_reviews_analyzed.csv"
        save_reviews_to_csv(analyzed_reviews, analyzed_filename)
        
        # Product comparison analysis
        products_analysis = analyze_products_comparison(analyzed_reviews)
        
        if not products_analysis:
            st.warning("No products could be analyzed")
            return
        
        # Simple divider line
        st.markdown('<div style="height: 2px; background: linear-gradient(90deg, #667eea, #764ba2); margin: 3rem 0; border-radius: 1px;"></div>', unsafe_allow_html=True)
        
        # Main header for results
        st.markdown('<h2 class="section-header">Product & Sentiment Analysis</h2>', unsafe_allow_html=True)
        
        # Success message with enhanced styling
        st.markdown(f"""<div style="background: linear-gradient(135deg, #10b981 0%, #059669 100%); color: white; padding: 1.5rem; border-radius: 15px; text-align: center; margin: 2rem 0; box-shadow: 0 10px 30px rgba(16, 185, 129, 0.3);">
            <div style="font-size: 1.5rem; font-weight: 600;">Analysis Completed Successfully!</div>
            <div style="margin-top: 0.5rem; opacity: 0.9;">Found {len(products_analysis)} products with {len(analyzed_reviews)} reviews analyzed</div>
        </div>""", unsafe_allow_html=True)
        
        # Display results
        display_analysis_results(products_analysis, analyzed_reviews)
        
    elif not search_query and analyze_button:
        st.warning("Please enter a search query")
    
    else:
        # Welcome message using Streamlit components
        st.markdown("<h2 style='text-align: center; color: #1e293b; margin-bottom: 2rem;'>Ready to Analyze?</h2>", unsafe_allow_html=True)
        st.markdown("<p style='text-align: center; color: #64748b; font-size: 1.2rem; margin-bottom: 3rem;'>Enter a product search query in the sidebar and click <strong>'Start Analysis'</strong> to begin your comprehensive sentiment analysis journey.</p>", unsafe_allow_html=True)
        
        # Feature cards using columns
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            <div style="background: white; padding: 2rem; border-radius: 15px; box-shadow: 0 10px 30px rgba(0, 0, 0, 0.05); margin-bottom: 1rem;">
                <h4 style="color: #1e293b; margin-bottom: 0.5rem;">Smart Scraping</h4>
                <p style="color: #64748b; font-size: 0.9rem; margin: 0;">Automatically extract Amazon product reviews with advanced filtering</p>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("""
            <div style="background: white; padding: 2rem; border-radius: 15px; box-shadow: 0 10px 30px rgba(0, 0, 0, 0.05); margin-bottom: 1rem;">
                <h4 style="color: #1e293b; margin-bottom: 0.5rem;">Product Ranking</h4>
                <p style="color: #64748b; font-size: 0.9rem; margin: 0;">Compare and rank products based on sentiment scores</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div style="background: white; padding: 2rem; border-radius: 15px; box-shadow: 0 10px 30px rgba(0, 0, 0, 0.05); margin-bottom: 1rem;">
                <h4 style="color: #1e293b; margin-bottom: 0.5rem;">AI Analysis</h4>
                <p style="color: #64748b; font-size: 0.9rem; margin: 0;">State-of-the-art sentiment classification with confidence scoring</p>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("""
            <div style="background: white; padding: 2rem; border-radius: 15px; box-shadow: 0 10px 30px rgba(0, 0, 0, 0.05); margin-bottom: 1rem;">
                <h4 style="color: #1e293b; margin-bottom: 0.5rem;">Export Reports</h4>
                <p style="color: #64748b; font-size: 0.9rem; margin: 0;">Download comprehensive CSV reports for further analysis</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown("""
            <div style="background: white; padding: 2rem; border-radius: 15px; box-shadow: 0 10px 30px rgba(0, 0, 0, 0.05); margin-bottom: 1rem;">
                <h4 style="color: #1e293b; margin-bottom: 0.5rem;">Visual Insights</h4>
                <p style="color: #64748b; font-size: 0.9rem; margin: 0;">Interactive charts and professional data visualizations</p>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("""
            <div style="background: white; padding: 2rem; border-radius: 15px; box-shadow: 0 10px 30px rgba(0, 0, 0, 0.05); margin-bottom: 1rem;">
                <h4 style="color: #1e293b; margin-bottom: 0.5rem;">Real-time Processing</h4>
                <p style="color: #64748b; font-size: 0.9rem; margin: 0;">Fast and efficient analysis with live progress tracking</p>
            </div>
            """, unsafe_allow_html=True)
            
def render_marketing_poster(products_analysis, query):
    """Render a marketing poster for the top-ranked product."""
    if not products_analysis:
        return
    try:
        from poster_generator import generate_marketing_poster, poster_to_png_bytes
        product = products_analysis[0]
        poster = generate_marketing_poster(product)
        st.markdown('<h2 class="section-header">AI-Assisted Marketing Poster</h2>', unsafe_allow_html=True)
        col_left, col_mid, col_right = st.columns([1, 2, 1])
        with col_mid:
            st.image(poster, use_container_width=True)
            st.download_button(
                "Download Poster (PNG)",
                data=poster_to_png_bytes(poster),
                file_name="marketing_poster.png",
                mime="image/png",
            )
    except Exception as e:
        st.warning(f"Poster step skipped: {e}")
        return


@st.cache_resource
def load_image_enhancer():
    """Load the Stable Diffusion img2img enhancer once per session; None if unavailable."""
    try:
        from image_generator import ProductImageEnhancer
        return ProductImageEnhancer().load()
    except Exception as e:
        st.warning(f"AI image enhancer unavailable ({e}). Skipping AI enhancement.")
        return None


def render_ai_enhanced_image(products_analysis, query):
    """From the top-3 products pick the best real photo and show an AI studio shot.

    Disabled by default: Stable Diffusion needs the ~2 GB model weights, and
    HuggingFace throttles anonymous downloads. Enable once the weights are
    available (e.g. after `huggingface-cli login`) by setting env
    ENABLE_SD_IMAGE=1. Left off, the app is unaffected and uses the poster.
    """
    if os.environ.get("ENABLE_SD_IMAGE", "").strip().lower() not in ("1", "true", "yes", "on"):
        return
    try:
        from image_generator import download_image, choose_best_image
        images, titles = [], []
        for p in products_analysis[:3]:
            url = p.get('product_image')
            if url and url != 'N/A':
                img = download_image(url)
                if img is not None:
                    images.append(img)
                    titles.append(p.get('product_title', query or 'product'))
        if not images:
            return

        st.markdown('<h2 class="section-header">AI-Enhanced Product Image</h2>', unsafe_allow_html=True)
        idx, best = choose_best_image(images, query)
        best_title = titles[idx] if 0 <= idx < len(titles) else (query or 'product')

        enhancer = load_image_enhancer()
        if enhancer is None:
            st.image(best, caption=f"Best photo of top 3: {best_title[:80]}", use_container_width=True)
            return

        with st.spinner("Generating AI-enhanced studio image (Stable Diffusion)..."):
            enhanced = enhancer.enhance(best, best_title)
        col_a, col_b = st.columns(2)
        with col_a:
            st.image(best, caption="Original (best of top 3)", use_container_width=True)
        with col_b:
            st.image(enhanced, caption=f"AI-Enhanced studio shot: {best_title[:50]}", use_container_width=True)
    except Exception as e:
        st.warning(f"AI image step skipped: {e}")


def display_analysis_results(products_analysis, analyzed_reviews):
    """Display analysis results with visualizations"""
    
    # Overall metrics with enhanced design
    total_reviews = len(analyzed_reviews)
    positive_reviews = len([r for r in analyzed_reviews if r.get('sentiment') == 'Positive'])
    negative_reviews = len([r for r in analyzed_reviews if r.get('sentiment') == 'Negative'])
    avg_confidence = sum([r.get('confidence', 0) for r in analyzed_reviews]) / total_reviews if total_reviews > 0 else 0
    
    st.markdown("""
    <div class="metrics-grid">
    """, unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-icon">T</div>
            <div class="metric-value">{total_reviews}</div>
            <div class="metric-label">Total Reviews</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-icon">+</div>
            <div class="metric-value">{positive_reviews}</div>
            <div class="metric-label">Positive ({positive_reviews/total_reviews*100:.1f}%)</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-icon">-</div>
            <div class="metric-value">{negative_reviews}</div>
            <div class="metric-label">Negative ({negative_reviews/total_reviews*100:.1f}%)</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-icon">C</div>
            <div class="metric-value">{avg_confidence:.2f}</div>
            <div class="metric-label">Avg Confidence</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("""
    </div>
    """, unsafe_allow_html=True)

    query = analyzed_reviews[0].get('search_query', '') if analyzed_reviews else ''
    render_marketing_poster(products_analysis, query)
    render_ai_enhanced_image(products_analysis, query)

    # Sentiment distribution chart with enhanced container
    st.markdown('<h2 class="section-header">Sentiment Distribution</h2>', unsafe_allow_html=True)
    
    st.markdown('<div class="chart-container">', unsafe_allow_html=True)
    st.markdown('<h3 class="chart-title">Review Sentiment Breakdown</h3>', unsafe_allow_html=True)
    
    sentiment_counts = {'Positive': positive_reviews, 'Negative': negative_reviews}
    
    fig_pie = px.pie(
        values=list(sentiment_counts.values()),
        names=list(sentiment_counts.keys()),
        color_discrete_map={'Positive': '#10b981', 'Negative': '#ef4444'},
        hole=0.4
    )
    fig_pie.update_layout(
        height=500,
        font=dict(size=14, family="Poppins"),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5)
    )
    fig_pie.update_traces(
        textposition='inside',
        textinfo='percent+label',
        textfont_size=16,
        marker=dict(line=dict(color='#FFFFFF', width=3))
    )
    
    st.plotly_chart(fig_pie, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Products ranking
    st.markdown('<h2 class="section-header">Product Rankings</h2>', unsafe_allow_html=True)
    
    for i, product in enumerate(products_analysis, 1):
        # Create a beautiful product card
        product_title = product.get('product_title', 'Unknown Product')
        score = product.get('overall_score', 0)
        
        # Determine score color
        if score >= 0.7:
            score_color = "#28a745"
        elif score >= 0.4:
            score_color = "#ffc107"
        else:
            score_color = "#dc3545"
            
        # Product card using Streamlit components
        # st.markdown(f"<div class='product-card'>", unsafe_allow_html=True)
        
        # Header with title and score
        col_title, col_score = st.columns([4, 1])
        with col_title:
            st.markdown(f"<h3 style='color: #2c3e50; margin: 0; font-size: 1.6rem; font-weight: 700; line-height: 1.4;'>#{i} {product_title[:80]}{'...' if len(product_title) > 80 else ''}</h3>", unsafe_allow_html=True)
        with col_score:
            st.markdown(f"<div style='background: {score_color}; color: white; padding: 0.8rem 1.5rem; border-radius: 25px; font-weight: 700; text-align: center; font-size: 1.1rem;'>{score:.3f}</div>", unsafe_allow_html=True)
        
        # Product details in columns
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"<strong style='color: #667eea; font-size: 1.1rem; font-weight: 600;'>Product ID:</strong><br><span style='color: #6c757d; font-size: 1rem; font-weight: 500;'>{product.get('product_id', 'N/A')}</span>", unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"<strong style='color: #667eea; font-size: 1.1rem; font-weight: 600;'>Seller:</strong><br><span style='color: #6c757d; font-size: 1rem; font-weight: 500;'>{product.get('seller_name', 'N/A')}</span>", unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"<strong style='color: #667eea; font-size: 1.1rem; font-weight: 600;'>Total Reviews:</strong><br><span style='color: #6c757d; font-size: 1rem; font-weight: 500;'>{product.get('total_reviews', 0)}</span>", unsafe_allow_html=True)
        
        with col4:
            st.markdown(f"<strong style='color: #667eea; font-size: 1.1rem; font-weight: 600;'>Confidence:</strong><br><span style='color: #6c757d; font-size: 1rem; font-weight: 500;'>{product.get('avg_confidence', 0):.3f}</span>", unsafe_allow_html=True)
        
        # Sentiment counts and link
        col_sentiment, col_link = st.columns([3, 1])
        
        with col_sentiment:
            st.markdown(f"<span class='positive' style='font-size: 1rem; padding: 0.7rem 1.2rem; margin-right: 0.5rem;'>Positive: {product.get('positive_count', 0)}</span> <span class='negative' style='font-size: 1rem; padding: 0.7rem 1.2rem;'>Negative: {product.get('negative_count', 0)}</span>", unsafe_allow_html=True)
        
        with col_link:
            st.markdown(f"<a href='{product.get('product_link', '#')}' target='_blank' style='background: #667eea; color: white; padding: 0.8rem 1.5rem; border-radius: 12px; text-decoration: none; font-weight: 600; font-size: 1rem; display: inline-block;'>View Product</a>", unsafe_allow_html=True)
        
        st.markdown("</div>", unsafe_allow_html=True)
        
        # Add colored divider line instead of white space
        st.markdown("""
        <div style="
            height: 2px;
            background: linear-gradient(90deg, #667eea, #764ba2);
            margin: 1rem 0;
            border-radius: 1px;
        "></div>
        """, unsafe_allow_html=True)

    
    # Download section with premium design
    st.markdown('<h2 class="section-header">Export Results</h2>', unsafe_allow_html=True)
    
    # Create summary DataFrame
    summary_data = []
    for product in products_analysis:
        summary_data.append({
            'Rank': products_analysis.index(product) + 1,
            'Product_Title': product.get('product_title', 'Unknown'),
            'Product_ID': product.get('product_id', 'N/A'),
            'Product_Link': product.get('product_link', 'N/A'),
            'Seller_Name': product.get('seller_name', 'N/A'),
            'Total_Reviews': product.get('total_reviews', 0),
            'Positive_Count': product.get('positive_count', 0),
            'Negative_Count': product.get('negative_count', 0),
            'Score': product.get('overall_score', 0),
            'Confidence': product.get('avg_confidence', 0),
            'Rating': product.get('rating', 'N/A')
        })
    
    summary_df = pd.DataFrame(summary_data)
    
    # Convert to CSV for download
    csv_buffer = summary_df.to_csv(index=False)
    
    # Premium download section
    st.markdown("""
    <div class="download-section">
        <h3 class="download-title">Professional Analysis Report</h3>
        <p class="download-subtitle">Export your comprehensive sentiment analysis results in CSV format for further processing, reporting, or integration with other tools.</p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.download_button(
            label="Download Complete Analysis Report",
            data=csv_buffer,
            file_name=f"amazon_sentiment_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            use_container_width=True
        )

if __name__ == "__main__":
    main()
