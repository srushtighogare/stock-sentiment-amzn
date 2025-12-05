import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Stock Market Sentiment Analysis - AMZN",
    layout="wide"
)



@st.cache_data
def load_data():
    df_sent = pd.read_csv("data/df_sentiment_headlines.csv")
    daily = pd.read_csv("data/daily_sentiment_amzn.csv")
    strat = pd.read_csv("data/strategy_backtest.csv")

    
    daily["date"] = pd.to_datetime(daily["date"])
    strat["date"] = pd.to_datetime(strat["date"])

    return df_sent, daily, strat


df_sent, daily_sentiment, strat_df = load_data()



def sharpe_ratio(returns):
    return returns.mean() / returns.std() if returns.std() != 0 else 0.0

def max_drawdown(cum_series):
    cum_max = cum_series.cummax()
    dd = cum_series / cum_max - 1
    return dd.min()


st.sidebar.title("Controls")

min_date = strat_df["date"].min()
max_date = strat_df["date"].max()

date_range = st.sidebar.date_input(
    "Select date range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date, end_date = date_range
else:
    start_date, end_date = min_date, max_date

# Filter data
daily_f = daily_sentiment[(daily_sentiment["date"] >= pd.to_datetime(start_date)) &
                          (daily_sentiment["date"] <= pd.to_datetime(end_date))]

strat_f = strat_df[(strat_df["date"] >= pd.to_datetime(start_date)) &
                   (strat_df["date"] <= pd.to_datetime(end_date))]

st.sidebar.write(f"Days in range: {len(strat_f)}")



st.title("Stock Market Sentiment Analysis – AMZN")
st.caption("FinBERT + VADER · Financial News Sentiment · AMZN Trading Strategy")

tab1, tab2, tab3, tab4 = st.tabs(
    ["Overview", "Sentiment vs Price", "Trading Strategy", "Headlines Explorer"]
)


with tab1:
    st.header("Project Overview")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            """
            **Pipeline:**
            1. Collect financial news headlines  
            2. Score sentiment with **VADER** and **FinBERT**  
            3. Aggregate daily sentiment  
            4. Align with **AMZN** daily prices  
            5. Generate sentiment-based trading signals  
            6. Backtest vs buy & hold & compute risk metrics
            """
        )
    with col2:
        st.markdown("**Key Model Result (Validation Set):**")
        st.write("- FinBERT accuracy ≈ **96%** on curated financial headlines")
        st.write("- VADER accuracy ≈ **47%** on the same set")

    st.subheader("Sentiment Distribution (FinBERT)")

    sent_counts = df_sent["finbert_label"].value_counts()
    st.bar_chart(sent_counts)

    st.subheader("Sample Headlines with Sentiment")
    st.dataframe(df_sent[["date", "headline", "vader_label", "finbert_label"]].head(20))


with tab2:
    st.header("Daily Sentiment vs AMZN Price")

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Number of days", len(daily_f))
        st.metric("Average FinBERT daily sentiment", f"{daily_f['finbert_sentiment_mean'].mean():.3f}")
        st.metric("Average AMZN daily return", f"{strat_f['baseline_ret'].mean()*100:.2f}%")
    with col2:
        st.metric("Headline count per day (avg)", f"{daily_f['headline_count'].mean():.2f}")
        st.metric("Max daily sentiment", f"{daily_f['finbert_sentiment_mean'].max():.2f}")
        st.metric("Min daily sentiment", f"{daily_f['finbert_sentiment_mean'].min():.2f}")

    # Price vs sentiment plot
    fig, ax1 = plt.subplots(figsize=(10, 4))
    ax1.plot(daily_f["date"], daily_f["Close"], label="AMZN Close")
    ax1.set_xlabel("Date")
    ax1.set_ylabel("AMZN Close Price")

    ax2 = ax1.twinx()
    ax2.plot(daily_f["date"], daily_f["finbert_sentiment_mean"],
             label="FinBERT Sentiment (mean)", alpha=0.7, linestyle="--")
    ax2.set_ylabel("FinBERT Sentiment")

    ax1.legend(loc="upper left")
    ax2.legend(loc="upper right")
    fig.tight_layout()
    st.pyplot(fig)

    st.subheader("FinBERT Sentiment vs Next-Day Return (scatter)")
    scatter_df = strat_f.dropna(subset=["ret_next"])
    fig2, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(scatter_df["finbert_sentiment_mean"], scatter_df["ret_next"], alpha=0.5)
    ax.axhline(0, linestyle="--")
    ax.axvline(0, linestyle="--")
    ax.set_xlabel("FinBERT Daily Sentiment")
    ax.set_ylabel("Next-day AMZN Return")
    fig2.tight_layout()
    st.pyplot(fig2)


with tab3:
    st.header("FinBERT Sentiment Trading Strategy vs Buy & Hold")

    
    fig3, ax = plt.subplots(figsize=(10, 4))
    ax.plot(strat_f["date"], strat_f["strategy_cum"], label="Sentiment Strategy")
    ax.plot(strat_f["date"], strat_f["baseline_cum"], label="Buy & Hold", linestyle="--")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative Return (x)")
    ax.set_title("Cumulative Performance")
    ax.legend()
    ax.grid(True)
    fig3.tight_layout()
    st.pyplot(fig3)

    
    strat_ret = strat_f["strategy_ret"].dropna()
    base_ret = strat_f["baseline_ret"].dropna()

    strat_cum = strat_f["strategy_cum"]
    base_cum = strat_f["baseline_cum"]

    strat_sharpe = sharpe_ratio(strat_ret)
    base_sharpe = sharpe_ratio(base_ret)
    strat_mdd = max_drawdown(strat_cum)
    base_mdd = max_drawdown(base_cum)
    strat_vol = strat_ret.std()
    base_vol = base_ret.std()

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Final Return (Strategy)",
                  f"{strat_cum.iloc[-1]:.2f}x")
        st.metric("Final Return (Buy & Hold)",
                  f"{base_cum.iloc[-1]:.2f}x")
    with col2:
        st.metric("Sharpe (Strategy)", f"{strat_sharpe:.3f}")
        st.metric("Sharpe (Buy & Hold)", f"{base_sharpe:.3f}")
    with col3:
        st.metric("Max Drawdown (Strategy)", f"{strat_mdd:.2%}")
        st.metric("Max Drawdown (Buy & Hold)", f"{base_mdd:.2%}")

    st.subheader("Drawdown Comparison")

    strat_dd = strat_cum / strat_cum.cummax() - 1
    base_dd = base_cum / base_cum.cummax() - 1

    fig4, ax = plt.subplots(figsize=(10, 4))
    ax.plot(strat_f["date"], strat_dd, label="Strategy Drawdown")
    ax.plot(strat_f["date"], base_dd, label="Buy & Hold Drawdown", linestyle="--")
    ax.set_ylabel("Drawdown")
    ax.set_xlabel("Date")
    ax.set_title("Drawdown Over Time")
    ax.legend()
    ax.grid(True)
    fig4.tight_layout()
    st.pyplot(fig4)

with tab4:
    st.header("Headlines Explorer")

    search_text = st.text_input("Search in headlines (optional):", "")

    df_view = df_sent.copy()
    if search_text:
        df_view = df_view[df_view["headline"].str.contains(search_text, case=False, na=False)]

    st.write(f"Showing {len(df_view)} headlines")
    st.dataframe(df_view[["date", "headline", "vader_label", "finbert_label"]].head(200))
