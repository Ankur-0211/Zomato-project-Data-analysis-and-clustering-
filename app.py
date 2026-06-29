# ============================================================
# ZOMATO RESTAURANT CLUSTERING DASHBOARD
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import re
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import nltk
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Download NLTK assets silently
nltk.download('punkt', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('punkt_tab', quiet=True)

# ============================================================
# PAGE CONFIG — must be first Streamlit command
# ============================================================
st.set_page_config(
    page_title     = "Zomato Restaurant Clustering",
    page_icon      = "🍽️",
    layout         = "wide",
    initial_sidebar_state = "expanded"
)

# ============================================================
# CUSTOM CSS
# ============================================================
st.markdown("""
<style>
    /* Main background */
    .stApp { background-color: #0f1117; }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #1a1c24;
        border-right: 1px solid #2d2f3e;
    }

    /* Metric cards */
    [data-testid="metric-container"] {
        background-color: #1e2030;
        border: 1px solid #2d2f3e;
        border-radius: 10px;
        padding: 15px;
    }

    /* Cluster cards */
    .cluster-card {
        background-color: #1e2030;
        border-radius: 12px;
        padding: 20px;
        margin: 10px 0;
        border-left: 4px solid;
    }

    /* Section headers */
    .section-header {
        font-size: 1.6rem;
        font-weight: 700;
        color: #e2e8f0;
        margin-bottom: 8px;
        padding-bottom: 8px;
        border-bottom: 2px solid #e23744;
    }

    /* Info box */
    .info-box {
        background-color: #1e2030;
        border: 1px solid #2d2f3e;
        border-radius: 10px;
        padding: 16px 20px;
        margin: 10px 0;
        color: #a0aec0;
        font-size: 0.95rem;
    }

    /* Hide default streamlit elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ============================================================
# LOAD DATA AND MODEL (cached so it only loads once)
# ============================================================

@st.cache_resource
def load_pipeline():
    with open('zomato_clustering_pipeline.pkl', 'rb') as f:
        return pickle.load(f)

@st.cache_data
def load_data():
    df = pd.read_csv('df_with_clusters.csv')
    return df

pipeline = load_pipeline()
df       = load_data()

# Cluster labels and colours
CLUSTER_LABELS = {
    0: 'Niche Premium',
    1: 'Budget Mainstream',
    2: 'Mid-Premium Quality',
    3: 'Poorly Rated Budget'
}

CLUSTER_COLORS = {
    0: '#f39c12',   # amber
    1: '#3498db',   # blue
    2: '#2ecc71',   # green
    3: '#e74c3c'    # red
}

CLUSTER_ICONS = {
    0: '⭐',
    1: '🍽️',
    2: '🏆',
    3: '⚠️'
}

sia = SentimentIntensityAnalyzer()

# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:
    st.markdown("""
        <div style='text-align:center; padding: 10px 0 20px 0;'>
            <span style='font-size:2.5rem'>🍽️</span>
            <h2 style='color:#e23744; margin:8px 0 4px 0; font-size:1.3rem;'>
                Zomato Clustering
            </h2>
            <p style='color:#718096; font-size:0.85rem; margin:0;'>
                Hyderabad Restaurant Segments
            </p>
        </div>
    """, unsafe_allow_html=True)

    st.divider()

    page = st.radio(
        "Navigate",
        options=["🏠  Overview", "📊  EDA Explorer", "🔮  Predict Cluster"],
        label_visibility="collapsed"
    )

    st.divider()

    # Quick stats in sidebar
    st.markdown("<p style='color:#718096; font-size:0.8rem; text-align:center;'>DATASET QUICK STATS</p>",
                unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    col1.metric("Restaurants", "105")
    col2.metric("Reviews", "10K")
    col1.metric("Clusters", "4")
    col2.metric("Features", "~100")

    st.divider()
    st.markdown("""
        <p style='color:#4a5568; font-size:0.75rem; text-align:center;'>
        Built with K-Means + TF-IDF + VADER<br>
        Unsupervised ML Project
        </p>
    """, unsafe_allow_html=True)


# ============================================================
# PAGE 1 — OVERVIEW / HOME
# ============================================================

if page == "🏠  Overview":

    # Hero header
    st.markdown("""
        <div style='padding: 30px 0 10px 0;'>
            <h1 style='color:#e23744; font-size:2.4rem; margin:0;'>
                🍽️ Zomato Restaurant Clustering
            </h1>
            <p style='color:#a0aec0; font-size:1.1rem; margin: 8px 0 0 0;'>
                Segmenting 105 Hyderabad restaurants into business groups
                using NLP + Machine Learning
            </p>
        </div>
    """, unsafe_allow_html=True)

    st.divider()

    # What this project does
    st.markdown("<p class='section-header'>What This Project Does</p>", unsafe_allow_html=True)
    st.markdown("""
        <div class='info-box'>
        This project uses <b>Unsupervised Machine Learning</b> to automatically group
        105 Zomato restaurants into 4 meaningful business segments — without any
        pre-defined labels. The model learns patterns from:
        <ul>
            <li>📝 <b>Customer review text</b> — processed using NLP (TF-IDF + VADER Sentiment)</li>
            <li>📊 <b>Structured data</b> — cost, rating, cuisine type, Zomato collection tags</li>
        </ul>
        The result: 4 clearly defined restaurant types that Zomato can act on.
        </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Dataset overview
    st.markdown("<p class='section-header'>Dataset Overview</p>", unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("🏪 Restaurants", "105", "Hyderabad listings")
    col2.metric("💬 Reviews", "10,000", "Scraped from Zomato")
    col3.metric("⭐ Avg Rating", f"{df['Avg_Rating'].mean():.2f}", "Out of 5.0")
    col4.metric("💰 Avg Cost", f"₹{df['Cost'].mean():.0f}", "Per person")

    st.markdown("<br>", unsafe_allow_html=True)

    # Pipeline explanation
    st.markdown("<p class='section-header'>How the Model Was Built</p>", unsafe_allow_html=True)

    steps = [
        ("1️⃣", "Data Cleaning", "Cleaned cost, ratings, handled missing values, merged both datasets into one 105-row table"),
        ("2️⃣", "NLP Pipeline", "Review text cleaned → stopwords removed → lemmatised → TF-IDF vectorised → PCA compressed → Sentiment scored"),
        ("3️⃣", "Feature Engineering", "Cuisines and collection tags encoded as binary columns. Cost Winsorized. All features scaled with StandardScaler."),
        ("4️⃣", "K-Means Clustering", "Optimal K=4 found using Elbow + Silhouette methods. K-Means assigned each restaurant to one of 4 clusters."),
        ("5️⃣", "Validation", "DBSCAN and Agglomerative clustering confirmed K=4. Both independently found the same 8 poorly-rated restaurants."),
    ]

    for icon, title, desc in steps:
        st.markdown(f"""
            <div class='info-box' style='border-left: 3px solid #e23744; margin-bottom:8px;'>
                <b style='color:#e2e8f0;'>{icon} {title}</b><br>
                <span style='color:#a0aec0;'>{desc}</span>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # 4 Cluster cards
    st.markdown("<p class='section-header'>The 4 Restaurant Segments Found</p>", unsafe_allow_html=True)

    cluster_info = {
        0: {
            "label"  : "Niche Premium",
            "icon"   : "⭐",
            "color"  : "#f39c12",
            "count"  : 2,
            "cost"   : "₹1,100",
            "rating" : "4.05",
            "sentiment": "Positive",
            "desc"   : "Very unique restaurants with high engagement. Customers post many photos. American/sports dining niche.",
            "action" : "Target niche audience — sports and American dining enthusiasts"
        },
        1: {
            "label"  : "Budget Mainstream",
            "icon"   : "🍽️",
            "color"  : "#3498db",
            "count"  : 70,
            "cost"   : "₹656",
            "rating" : "3.46",
            "sentiment": "Positive",
            "desc"   : "The typical Hyderabad restaurant. Biryani, burger, everyday comfort food. Largest segment by far.",
            "action" : "Run Zomato Gold deals and value promotions — biggest revenue opportunity"
        },
        2: {
            "label"  : "Mid-Premium Quality",
            "icon"   : "🏆",
            "color"  : "#2ecc71",
            "count"  : 25,
            "cost"   : "₹1,490",
            "rating" : "4.07",
            "sentiment": "Positive",
            "desc"   : "Higher cost but excellent service, staff, and ambience. Customers talk about quality experience.",
            "action" : "Promote as Best Experience picks — highest rating + sentiment combo"
        },
        3: {
            "label"  : "Poorly Rated Budget",
            "icon"   : "⚠️",
            "color"  : "#e74c3c",
            "count"  : 8,
            "cost"   : "₹538",
            "rating" : "3.31",
            "sentiment": "⚠️ NEGATIVE",
            "desc"   : "Only cluster with negative sentiment. Customers use words like worst, bad, waste, money.",
            "action" : "Flag for quality review — risk of customer churn and platform reputation damage"
        }
    }

    col1, col2 = st.columns(2)
    for i, (cluster_id, info) in enumerate(cluster_info.items()):
        col = col1 if i % 2 == 0 else col2
        with col:
            st.markdown(f"""
                <div class='cluster-card' style='border-left-color: {info["color"]};'>
                    <div style='display:flex; align-items:center; gap:10px; margin-bottom:10px;'>
                        <span style='font-size:1.5rem;'>{info["icon"]}</span>
                        <div>
                            <b style='color:{info["color"]}; font-size:1.1rem;'>{info["label"]}</b><br>
                            <span style='color:#718096; font-size:0.85rem;'>Cluster {cluster_id} — {info["count"]} restaurants</span>
                        </div>
                    </div>
                    <div style='display:grid; grid-template-columns:1fr 1fr 1fr; gap:8px; margin-bottom:12px;'>
                        <div style='background:#252838; border-radius:8px; padding:8px; text-align:center;'>
                            <div style='color:#718096; font-size:0.72rem;'>AVG COST</div>
                            <div style='color:#e2e8f0; font-weight:700;'>{info["cost"]}</div>
                        </div>
                        <div style='background:#252838; border-radius:8px; padding:8px; text-align:center;'>
                            <div style='color:#718096; font-size:0.72rem;'>AVG RATING</div>
                            <div style='color:#e2e8f0; font-weight:700;'>{info["rating"]}</div>
                        </div>
                        <div style='background:#252838; border-radius:8px; padding:8px; text-align:center;'>
                            <div style='color:#718096; font-size:0.72rem;'>SENTIMENT</div>
                            <div style='color:#e2e8f0; font-weight:700;'>{info["sentiment"]}</div>
                        </div>
                    </div>
                    <p style='color:#a0aec0; font-size:0.88rem; margin:0 0 8px 0;'>{info["desc"]}</p>
                    <div style='background:#252838; border-radius:6px; padding:8px 12px;'>
                        <span style='color:{info["color"]}; font-size:0.82rem;'>💡 {info["action"]}</span>
                    </div>
                </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Model comparison summary
    st.markdown("<p class='section-header'>Model Comparison</p>", unsafe_allow_html=True)

    model_df = pd.DataFrame({
        'Model'               : ['K-Means ✅ Selected', 'DBSCAN', 'Agglomerative'],
        'Silhouette Score'    : [0.2515, 0.2752, 0.1929],
        'Davies-Bouldin Index': [1.3295, 'N/A', 1.4353],
        'Calinski-Harabasz'   : [22.6374, 'N/A', 21.6505],
        'Clusters Found'      : [4, '4 + 5 noise', 4],
        'Outlier Detection'   : ['No', 'Yes ✅', 'No'],
    })
    model_df = model_df.astype(str)
    st.dataframe(model_df, width="stretch", hide_index=True)

    


# ============================================================
# PAGE 2 — EDA EXPLORER
# ============================================================

elif page == "📊  EDA Explorer":

    st.markdown("""
        <div style='padding: 30px 0 10px 0;'>
            <h1 style='color:#e23744; font-size:2.2rem; margin:0;'>📊 EDA Explorer</h1>
            <p style='color:#a0aec0; font-size:1rem; margin: 8px 0 0 0;'>
                Explore the patterns and insights discovered in the dataset
            </p>
        </div>
    """, unsafe_allow_html=True)

    st.divider()

    # Chart selector
    chart_option = st.selectbox(
        "Choose a chart to explore:",
        [
            "⭐ Rating Distribution",
            "💰 Cost Distribution",
            "🍛 Top 15 Cuisines",
            "😊 Sentiment per Cluster",
            "💰 vs ⭐ Cost vs Rating",
            "📊 Cluster Size Comparison",
            "🗺️ Cluster Feature Heatmap",
        ]
    )

    st.markdown("<br>", unsafe_allow_html=True)

    # ----------------------------------------------------------
    # CHART 1 — Rating Distribution
    # ----------------------------------------------------------
    if chart_option == "⭐ Rating Distribution":
        st.markdown("<p class='section-header'>Rating Distribution</p>", unsafe_allow_html=True)
        st.markdown("""
            <div class='info-box'>
            <b>Why this chart?</b> Shows how ratings are spread across all restaurants.<br>
            <b>Insight:</b> Most restaurants cluster between 3.5–4.5 — ratings are inflated.
            A truly "good" restaurant needs 4.0+ to stand out.<br>
            <b>Business impact:</b> Zomato can set a meaningful quality filter at 4.0+.
            </div>
        """, unsafe_allow_html=True)

        fig = px.histogram(
            df, x='Avg_Rating', nbins=20,
            color_discrete_sequence=['#e23744'],
            labels={'Avg_Rating': 'Average Rating', 'count': 'Number of Restaurants'},
            title='Distribution of Average Restaurant Ratings'
        )
        fig.add_vline(x=df['Avg_Rating'].mean(), line_dash='dash',
                      line_color='#f39c12',
                      annotation_text=f"Mean: {df['Avg_Rating'].mean():.2f}",
                      annotation_position="top right")
        fig.update_layout(
            plot_bgcolor='#1e2030', paper_bgcolor='#1e2030',
            font_color='#a0aec0', title_font_color='#e2e8f0',
            bargap=0.05
        )
        st.plotly_chart(fig, use_container_width=True)

    # ----------------------------------------------------------
    # CHART 2 — Cost Distribution
    # ----------------------------------------------------------
    elif chart_option == "💰 Cost Distribution":
        st.markdown("<p class='section-header'>Cost Distribution</p>", unsafe_allow_html=True)
        st.markdown("""
            <div class='info-box'>
            <b>Why this chart?</b> Shows the price spread — budget vs premium restaurants.<br>
            <b>Insight:</b> Most restaurants are priced ₹500–₹1,000. Very few cross ₹2,000.
            The distribution is right-skewed — a few very expensive restaurants pull the average up.<br>
            <b>Business impact:</b> Zomato should focus deals in the ₹500–₹1,000 range where most customers are.
            </div>
        """, unsafe_allow_html=True)

        fig = px.histogram(
            df, x='Cost', nbins=25,
            color_discrete_sequence=['#3498db'],
            labels={'Cost': 'Cost per Person (₹)', 'count': 'Number of Restaurants'},
            title='Distribution of Per-Person Dining Cost'
        )
        fig.add_vline(x=df['Cost'].mean(), line_dash='dash',
                      line_color='#f39c12',
                      annotation_text=f"Mean: ₹{df['Cost'].mean():.0f}",
                      annotation_position="top right")
        fig.update_layout(
            plot_bgcolor='#1e2030', paper_bgcolor='#1e2030',
            font_color='#a0aec0', title_font_color='#e2e8f0'
        )
        st.plotly_chart(fig, use_container_width=True)

    # ----------------------------------------------------------
    # CHART 3 — Top 15 Cuisines
    # ----------------------------------------------------------
    elif chart_option == "🍛 Top 15 Cuisines":
        st.markdown("<p class='section-header'>Top 15 Cuisines</p>", unsafe_allow_html=True)
        st.markdown("""
            <div class='info-box'>
            <b>Why this chart?</b> Shows which cuisines are most common on the platform.<br>
            <b>Insight:</b> North Indian and Chinese dominate. Niche cuisines are underrepresented.<br>
            <b>Business impact:</b> Zomato can attract new customers by promoting rare cuisines
            — less competition, fills a gap.
            </div>
        """, unsafe_allow_html=True)

        all_cuisines = df['Cuisines'].str.split(', ').explode()
        top15 = all_cuisines.value_counts().head(15).reset_index()
        top15.columns = ['Cuisine', 'Count']

        fig = px.bar(
            top15.sort_values('Count'),
            x='Count', y='Cuisine',
            orientation='h',
            color='Count',
            color_continuous_scale='Reds',
            title='Top 15 Cuisines by Number of Restaurants'
        )
        fig.update_layout(
            plot_bgcolor='#1e2030', paper_bgcolor='#1e2030',
            font_color='#a0aec0', title_font_color='#e2e8f0',
            coloraxis_showscale=False
        )
        st.plotly_chart(fig, use_container_width=True)

    # ----------------------------------------------------------
    # CHART 4 — Sentiment per Cluster
    # ----------------------------------------------------------
    elif chart_option == "😊 Sentiment per Cluster":
        st.markdown("<p class='section-header'>Sentiment Score per Cluster</p>", unsafe_allow_html=True)
        st.markdown("""
            <div class='info-box'>
            <b>Why this chart?</b> Shows how happy or unhappy customers are per cluster.<br>
            <b>Insight:</b> Clusters 0, 1, 2 are all positive. Cluster 3 is the ONLY negative one.<br>
            <b>Business impact:</b> Cluster 3 restaurants need urgent quality intervention —
            customers are genuinely unhappy.
            </div>
        """, unsafe_allow_html=True)

        sentiment_data = df.groupby('KMeans_Cluster')['Sentiment_Score'].mean().reset_index()
        sentiment_data['Label'] = sentiment_data['KMeans_Cluster'].map(CLUSTER_LABELS)
        sentiment_data['Color'] = sentiment_data['Sentiment_Score'].apply(
            lambda x: '#e74c3c' if x < 0 else '#2ecc71'
        )

        fig = px.bar(
            sentiment_data,
            x='Label', y='Sentiment_Score',
            color='Color',
            color_discrete_map='identity',
            title='Average Sentiment Score per Cluster',
            labels={'Label': 'Cluster', 'Sentiment_Score': 'Avg Sentiment (-1 to +1)'},
            text='Sentiment_Score'
        )
        fig.update_traces(texttemplate='%{text:.3f}', textposition='outside')
        fig.add_hline(y=0, line_dash='dash', line_color='white', opacity=0.3)
        fig.update_layout(
            plot_bgcolor='#1e2030', paper_bgcolor='#1e2030',
            font_color='#a0aec0', title_font_color='#e2e8f0',
            showlegend=False
        )
        st.plotly_chart(fig, use_container_width=True)

    # ----------------------------------------------------------
    # CHART 5 — Cost vs Rating Scatter
    # ----------------------------------------------------------
    elif chart_option == "💰 vs ⭐ Cost vs Rating":
        st.markdown("<p class='section-header'>Cost vs Average Rating</p>", unsafe_allow_html=True)
        st.markdown("""
            <div class='info-box'>
            <b>Why this chart?</b> Tests whether expensive restaurants are actually rated higher.<br>
            <b>Insight:</b> No clear pattern — dots are scattered all over.
            Expensive does NOT mean better rated.<br>
            <b>Business impact:</b> Zomato should not rank restaurants by price.
            Value-for-money is a stronger angle.
            </div>
        """, unsafe_allow_html=True)

        df['Cluster_Label'] = df['KMeans_Cluster'].map(CLUSTER_LABELS)

        fig = px.scatter(
            df,
            x='Cost', y='Avg_Rating',
            color='Cluster_Label',
            color_discrete_map={v: CLUSTER_COLORS[k] for k, v in CLUSTER_LABELS.items()},
            hover_name='Name',
            hover_data={'Cost': True, 'Avg_Rating': True, 'Cluster_Label': True},
            title='Cost vs Average Rating (coloured by cluster)',
            labels={'Cost': 'Cost per Person (₹)', 'Avg_Rating': 'Average Rating',
                    'Cluster_Label': 'Cluster'}
        )
        fig.update_traces(marker=dict(size=10, opacity=0.8))
        fig.update_layout(
            plot_bgcolor='#1e2030', paper_bgcolor='#1e2030',
            font_color='#a0aec0', title_font_color='#e2e8f0'
        )
        st.plotly_chart(fig, use_container_width=True)

    # ----------------------------------------------------------
    # CHART 6 — Cluster Size Comparison
    # ----------------------------------------------------------
    elif chart_option == "📊 Cluster Size Comparison":
        st.markdown("<p class='section-header'>Cluster Size Comparison</p>", unsafe_allow_html=True)
        st.markdown("""
            <div class='info-box'>
            <b>Why this chart?</b> Shows how many restaurants fall into each segment.<br>
            <b>Insight:</b> Budget Mainstream dominates with 70 restaurants (67% of all).
            Niche Premium is tiny — just 2 restaurants.<br>
            <b>Business impact:</b> Most resources and promotions should target Cluster 1
            — it's where the majority of the market is.
            </div>
        """, unsafe_allow_html=True)

        size_data = df.groupby('KMeans_Cluster').size().reset_index(name='Count')
        size_data['Label'] = size_data['KMeans_Cluster'].map(CLUSTER_LABELS)
        size_data['Color'] = size_data['KMeans_Cluster'].map(CLUSTER_COLORS)

        col1, col2 = st.columns(2)

        with col1:
            fig_pie = px.pie(
                size_data, values='Count', names='Label',
                color='Label',
                color_discrete_map={v: CLUSTER_COLORS[k] for k, v in CLUSTER_LABELS.items()},
                title='Restaurant Distribution by Cluster'
            )
            fig_pie.update_layout(
                plot_bgcolor='#1e2030', paper_bgcolor='#1e2030',
                font_color='#a0aec0', title_font_color='#e2e8f0'
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        with col2:
            fig_bar = px.bar(
                size_data, x='Label', y='Count',
                color='Color',
                color_discrete_map='identity',
                text='Count',
                title='Number of Restaurants per Cluster'
            )
            fig_bar.update_traces(textposition='outside')
            fig_bar.update_layout(
                plot_bgcolor='#1e2030', paper_bgcolor='#1e2030',
                font_color='#a0aec0', title_font_color='#e2e8f0',
                showlegend=False,
                xaxis_tickangle=-20
            )
            st.plotly_chart(fig_bar, use_container_width=True)

    # ----------------------------------------------------------
    # CHART 7 — Cluster Feature Heatmap
    # ----------------------------------------------------------
    elif chart_option == "🗺️ Cluster Feature Heatmap":
        st.markdown("<p class='section-header'>Cluster Feature Heatmap</p>", unsafe_allow_html=True)
        st.markdown("""
            <div class='info-box'>
            <b>Why this chart?</b> Shows which features drive each cluster apart.<br>
            <b>Insight:</b> Cluster 2 has highest cost + longest hours. Cluster 3 is the only
            one with negative sentiment. Cluster 0 has most engaged reviewers (most photos).<br>
            <b>Business impact:</b> Each cluster has a distinct personality —
            confirming the business labels are meaningful.
            </div>
        """, unsafe_allow_html=True)

        features = ['Cost', 'Avg_Rating', 'Avg_Pictures', 'Sentiment_Score', 'Operating_Hours']
        heatmap_data = df.groupby('KMeans_Cluster')[features].mean()
        heatmap_data.index = [f"C{i}: {CLUSTER_LABELS[i]}" for i in heatmap_data.index]

        # Normalise for colour scale
        heatmap_norm = (heatmap_data - heatmap_data.mean()) / heatmap_data.std()

        fig = go.Figure(data=go.Heatmap(
            z=heatmap_norm.values,
            x=features,
            y=heatmap_norm.index.tolist(),
            colorscale='RdYlGn',
            text=heatmap_data.round(2).values,
            texttemplate='%{text}',
            textfont={"size": 12},
            zmid=0
        ))
        fig.update_layout(
            title='Cluster Centroids — Feature Heatmap (green=above avg, red=below avg)',
            plot_bgcolor='#1e2030', paper_bgcolor='#1e2030',
            font_color='#a0aec0', title_font_color='#e2e8f0',
            height=350
        )
        st.plotly_chart(fig, use_container_width=True)

    # Bottom — restaurant table by cluster
    st.divider()
    st.markdown("<p class='section-header'>Browse Restaurants by Cluster</p>",
                unsafe_allow_html=True)

    selected_cluster = st.selectbox(
        "Select a cluster to view its restaurants:",
        options=list(CLUSTER_LABELS.keys()),
        format_func=lambda x: f"Cluster {x} — {CLUSTER_LABELS[x]}"
    )

    cluster_restaurants = df[df['KMeans_Cluster'] == selected_cluster][
        ['Name', 'Cost', 'Avg_Rating', 'Sentiment_Score', 'Cuisines']
    ].copy().reset_index(drop=True)

    # Round and rename
    cluster_restaurants['Cost']            = cluster_restaurants['Cost'].astype(int)
    cluster_restaurants['Avg_Rating']      = cluster_restaurants['Avg_Rating'].round(2)
    cluster_restaurants['Sentiment_Score'] = cluster_restaurants['Sentiment_Score'].round(3)

    # Add sentiment label column
    cluster_restaurants['Mood'] = cluster_restaurants['Sentiment_Score'].apply(
        lambda x: '😊 Positive' if x > 0.05 else ('😐 Neutral' if x > -0.05 else '😞 Negative')
    )

    cluster_restaurants.columns = ['Restaurant', 'Cost (₹)', 'Avg Rating',
                                   'Sentiment Score', 'Cuisines', 'Mood']

    st.dataframe(cluster_restaurants, width='stretch', hide_index=True)



# ============================================================
# PAGE 3 — PREDICT CLUSTER
# ============================================================

elif page == "🔮  Predict Cluster":

    st.markdown("""
        <div style='padding: 30px 0 10px 0;'>
            <h1 style='color:#e23744; font-size:2.2rem; margin:0;'>🔮 Predict Cluster</h1>
            <p style='color:#a0aec0; font-size:1rem; margin: 8px 0 0 0;'>
                Enter a restaurant's details and the model will predict which segment it belongs to
            </p>
        </div>
    """, unsafe_allow_html=True)

    st.divider()

    # -------------------------------------------------------
    # INPUT FORM
    # -------------------------------------------------------
    st.markdown("<p class='section-header'>Restaurant Details</p>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        rest_name    = st.text_input("🏪 Restaurant Name", placeholder="e.g. Spice Garden")
        cost         = st.slider("💰 Cost per Person (₹)", 100, 3000, 600, step=50)
        avg_rating   = st.slider("⭐ Average Rating", 1.0, 5.0, 3.5, step=0.1)
        avg_pictures = st.slider("📸 Avg Pictures per Review", 0.0, 5.0, 0.5, step=0.1)

    with col2:
        cuisine_options = [
            'North Indian', 'Chinese', 'Fast Food', 'Continental',
            'South Indian', 'Biryani', 'Desserts', 'Beverages',
            'Italian', 'American', 'Mexican', 'Bakery',
            'Street Food', 'Mughlai', 'Hyderabadi'
        ]
        selected_cuisines = st.multiselect(
            "🍛 Cuisines Served",
            options=cuisine_options,
            default=['North Indian']
        )
        operating_hours = st.slider("🕐 Operating Hours per Day", 1.0, 24.0, 8.0, step=0.5)
        review_text     = st.text_area(
            "💬 Sample Customer Review",
            placeholder="e.g. Amazing food and great service. Loved the ambience!",
            height=120
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # -------------------------------------------------------
    # PREDICT BUTTON
    # -------------------------------------------------------
    predict_btn = st.button("🔮 Predict Cluster", type="primary", use_container_width=True)

    if predict_btn:
        if not review_text.strip():
            st.warning("⚠️ Please enter a sample customer review to get a prediction.")
        else:
            with st.spinner("Running the model..."):

                try:
                    # --- NLP on review text ---
                    text       = str(review_text).lower()
                    text       = re.sub(r'[^a-z\s]', '', text)
                    lemmatizer = WordNetLemmatizer()
                    tokens     = word_tokenize(text)
                    lemmatized = ' '.join([lemmatizer.lemmatize(t) for t in tokens])

                    tfidf_vec = pipeline['tfidf_vectorizer'].transform([lemmatized])
                    tfidf_pca = pipeline['pca'].transform(tfidf_vec.toarray())

                    sentiment = sia.polarity_scores(review_text)['compound']

                    # --- Structured features ---
                    cost_clipped = np.clip(cost, 150, 2250)
                    structured   = pd.DataFrame([{
                        'Cost'            : cost_clipped,
                        'Avg_Rating'      : avg_rating,
                        'Review_Count'    : 100,
                        'Avg_Pictures'    : avg_pictures,
                        'Sentiment_Score' : sentiment,
                        'Operating_Hours' : operating_hours
                    }])
                    structured_scaled = pipeline['scaler'].transform(structured)

                    # --- Cuisine encoding ---
                    try:
                        cuisine_enc = pipeline['cuisine_encoder'].transform([selected_cuisines])
                    except Exception:
                        cuisine_enc = np.zeros((1, len(pipeline['cuisine_encoder'].classes_)))

                    # --- Combine and predict ---
                    X_new          = np.hstack([tfidf_pca, structured_scaled, cuisine_enc])
                    X_new_filtered = pipeline['variance_selector'].transform(X_new)
                    cluster_id     = pipeline['kmeans_model'].predict(X_new_filtered)[0]
                    cluster_label  = CLUSTER_LABELS[cluster_id]
                    cluster_color  = CLUSTER_COLORS[cluster_id]
                    cluster_icon   = CLUSTER_ICONS[cluster_id]

                    # -----------------------------------------------
                    # RESULT DISPLAY
                    # -----------------------------------------------
                    st.divider()
                    st.markdown("<p class='section-header'>Prediction Result</p>",
                                unsafe_allow_html=True)

                    # Big result card
                    st.markdown(f"""
                        <div style='
                            background: linear-gradient(135deg, #1e2030, #252838);
                            border: 2px solid {cluster_color};
                            border-radius: 16px;
                            padding: 30px;
                            text-align: center;
                            margin-bottom: 24px;
                        '>
                            <div style='font-size:3rem; margin-bottom:8px;'>{cluster_icon}</div>
                            <div style='color:#718096; font-size:0.9rem; 
                                        letter-spacing:2px; margin-bottom:8px;'>
                                PREDICTED SEGMENT
                            </div>
                            <div style='color:{cluster_color}; font-size:2rem; 
                                        font-weight:800; margin-bottom:4px;'>
                                {cluster_label}
                            </div>
                            <div style='color:#718096; font-size:0.9rem;'>
                                Cluster {cluster_id}
                            </div>
                        </div>
                    """, unsafe_allow_html=True)

                    # Input summary + sentiment side by side
                    col1, col2, col3, col4 = st.columns(4)
                    col1.metric("💰 Cost", f"₹{cost}")
                    col2.metric("⭐ Rating", f"{avg_rating}")
                    col3.metric("😊 Sentiment",
                                f"{sentiment:.3f}",
                                "Positive" if sentiment > 0 else "Negative")
                    col4.metric("🕐 Hours Open", f"{operating_hours}h")

                    st.markdown("<br>", unsafe_allow_html=True)

                    # What this cluster means
                    cluster_descriptions = {
                        0: {
                            "what"  : "This restaurant has a very unique profile — high engagement, distinctive cuisine, and customers who are very involved (post many photos).",
                            "action": "Target a niche audience. Market as a specialty experience for American/sports dining fans.",
                            "similar": "Arena Eleven, American Wild Wings"
                        },
                        1: {
                            "what"  : "This is a typical Hyderabad restaurant — budget-friendly, serving popular everyday cuisines like North Indian and Chinese with decent ratings.",
                            "action": "Run Zomato Gold deals and value promotions. This is the largest and most competitive segment.",
                            "similar": "Paradise, Shah Ghouse, Beyond Flavours"
                        },
                        2: {
                            "what"  : "This restaurant offers a premium experience — higher cost but customers genuinely appreciate the service, staff, and ambience.",
                            "action": "Promote as a 'Best Experience' pick. Highlight quality of service over price.",
                            "similar": "The Fisherman's Wharf, Feast - Sheraton"
                        },
                        3: {
                            "what"  : "This restaurant is in the problematic segment — cheap but customers are unhappy. Reviews mention words like worst, bad, waste of money.",
                            "action": "Flag for quality review. Zomato should reach out to the restaurant for improvement.",
                            "similar": "Hotel Zara Hi-Fi, Asian Meal Box, Pakwaan Grand"
                        }
                    }

                    info = cluster_descriptions[cluster_id]

                    st.markdown(f"""
                        <div style='display:grid; grid-template-columns:1fr 1fr 1fr; gap:16px;'>
                            <div class='info-box' style='border-left:3px solid {cluster_color};'>
                                <b style='color:#e2e8f0;'>📌 What This Means</b><br><br>
                                <span style='color:#a0aec0;'>{info["what"]}</span>
                            </div>
                            <div class='info-box' style='border-left:3px solid {cluster_color};'>
                                <b style='color:#e2e8f0;'>💡 Recommended Action</b><br><br>
                                <span style='color:#a0aec0;'>{info["action"]}</span>
                            </div>
                            <div class='info-box' style='border-left:3px solid {cluster_color};'>
                                <b style='color:#e2e8f0;'>🏪 Similar Restaurants</b><br><br>
                                <span style='color:#a0aec0;'>{info["similar"]}</span>
                            </div>
                        </div>
                    """, unsafe_allow_html=True)

                    st.markdown("<br>", unsafe_allow_html=True)

                    # Show all cluster avg stats for comparison
                    st.markdown("<p class='section-header'>How It Compares to All Clusters</p>",
                                unsafe_allow_html=True)

                    compare_df = df.groupby('KMeans_Cluster').agg(
                        Label        = ('Cluster_Label', 'first'),
                        Avg_Cost     = ('Cost',          'mean'),
                        Avg_Rating   = ('Avg_Rating',    'mean'),
                        Avg_Sentiment= ('Sentiment_Score','mean'),
                        Count        = ('Name',          'count')
                    ).round(2).reset_index(drop=True)

                    # Add input restaurant row
                    new_row = pd.DataFrame([{
                        'Label'        : f"⭐ {rest_name if rest_name else 'Your Restaurant'}",
                        'Avg_Cost'     : cost,
                        'Avg_Rating'   : avg_rating,
                        'Avg_Sentiment': round(sentiment, 3),
                        'Count'        : 1
                    }])
                    compare_df = pd.concat([compare_df, new_row], ignore_index=True)

                    fig = go.Figure()

                    # Cluster bars
                    for i, row in compare_df[:-1].iterrows():
                        fig.add_trace(go.Bar(
                            name=row['Label'],
                            x=['Avg Cost (÷10)', 'Avg Rating', 'Avg Sentiment (+1)'],
                            y=[row['Avg_Cost']/10, row['Avg_Rating'],
                               row['Avg_Sentiment']],
                            marker_color=CLUSTER_COLORS.get(i, '#718096'),
                            opacity=0.7
                        ))

                    # New restaurant bar
                    last = compare_df.iloc[-1]
                    fig.add_trace(go.Bar(
                        name=last['Label'],
                        x=['Avg Cost (÷10)', 'Avg Rating', 'Avg Sentiment (+1)'],
                        y=[last['Avg_Cost']/10, last['Avg_Rating'],
                           last['Avg_Sentiment']],
                        marker_color='#ffffff',
                        opacity=1.0
                    ))

                    fig.update_layout(
                        barmode='group',
                        title='Your Restaurant vs Cluster Averages',
                        plot_bgcolor='#1e2030', paper_bgcolor='#1e2030',
                        font_color='#a0aec0', title_font_color='#e2e8f0',
                        legend=dict(bgcolor='#1e2030'),
                        height=400
                    )
                    st.plotly_chart(fig, use_container_width=True)

                except Exception as e:
                    st.error(f"❌ Prediction failed: {str(e)}")
                    st.info("Make sure zomato_clustering_pipeline.pkl is in the same folder as app.py")

    else:
        # Placeholder when no prediction yet
        st.markdown("""
            <div style='
                background-color:#1e2030;
                border: 1px dashed #2d2f3e;
                border-radius:12px;
                padding: 50px;
                text-align:center;
                color:#4a5568;
            '>
                <div style='font-size:3rem; margin-bottom:12px;'>🔮</div>
                <p style='font-size:1.1rem; margin:0;'>
                    Fill in the restaurant details above and click
                    <b style='color:#e23744;'>Predict Cluster</b> to see results
                </p>
            </div>
        """, unsafe_allow_html=True)