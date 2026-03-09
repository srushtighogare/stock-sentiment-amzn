Stock Market Sentiment Analysis — AMZN (FinBERT + Finance Analytics)
NLP · Finance Machine Learning · Trading Strategy · Streamlit Dashboard

Designed for end-to-end insight into how financial news sentiment impacts AMZN stock prices.

 Project Overview

This project extracts sentiment from financial news headlines using state-of-the-art NLP models and evaluates whether sentiment can be used as a predictive trading signal for Amazon (AMZN) stock.

 Key Features

Sentiment scoring using:

VADER (baseline)

FinBERT (finance-domain pretrained transformer)

Daily sentiment index aggregation

Correlation with AMZN stock returns

Long-only trading strategy driven by sentiment signal

Backtesting vs Buy-and-Hold

Risk metrics: Sharpe Ratio, Max Drawdown, Volatility

Interactive Streamlit dashboard 

 Motivation

Market mood significantly influences investor behavior.
This project tests:

“Can sentiment from financial headlines improve AMZN trading performance?”

Project Structure

stock-sentiment-amzn/

│

├─ app.py                         # Streamlit dashboard

├─ notebook.ipynb                 # Notebook with full modeling workflow

│

├─ data/

│   ├─ df_sentiment_headlines.csv # Headline-level sentiment results

│   ├─ daily_sentiment_amzn.csv   # Daily aggregated sentiment + AMZN price

│   ├─ strategy_backtest.csv      # Strategy returns & backtest series

│

├─ requirements.txt               # Dependencies for reproducibility

└─ README.md

Tech Stack
Category	Tools
Programming	Python, Pandas, NumPy
NLP	Transformers (FinBERT), NLTK (VADER)
Finance	yfinance, performance metrics
Visualization	Matplotlib, Streamlit
Risk Analytics	Sharpe, Drawdown, Volatility
Key Results
 Classification Performance
Model	Accuracy
FinBERT	96%
VADER	47%

Validated using a curated test-set of financially opinionated headlines.

Trading Strategy Performance
Metric	Strategy	Buy & Hold	Interpretation
Sharpe Ratio	0.069	0.055	Better risk-adjusted returns
Max Drawdown	–18.97%	–38.72%	Strong downside protection
Volatility	1.19%	2.05%	Stable exposure & lower risk

Sentiment helps reduce exposure during negative news cycles,
leading to improved risk-adjusted performance.

Streamlit Dashboard

Run locally:

streamlit run app.py


Features:

Sentiment visualization over time

AMZN price comparison

Trading strategy equity curve

Risk statistics

Headlines explorer & keyword filtering

Next Improvements

Include company-specific AMZN news for stronger signals

Multi-factor model including:

Volume

Volatility (VIX)

Technical indicators

Deploy Streamlit app to cloud (Streamlit Cloud)

License

MIT License.
FinBERT weights © ProsusAI (used under allowed research license).

Author

Srushti Ghogare
Computer Engineering — Machine Learning & Finance Projects
ghogare.srushti@gmail.com
