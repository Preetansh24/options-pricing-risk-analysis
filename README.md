# 📈 Options Pricing & Risk Analysis Framework  
### *A Consulting-Grade Equity Options Intelligence Project*

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?style=for-the-badge&logo=python"/>
  <img src="https://img.shields.io/badge/Finance-Options%20Pricing-darkgreen?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Data-Live%20Market%20Data-orange?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Status-Portfolio%20Ready-success?style=for-the-badge"/>
</p>

---

## 🧠 Project Overview

This project delivers a **clear, intuitive, and decision-oriented framework** to analyze **live equity option contracts** using real market data.  
Designed from the perspective of a **hedge fund junior analyst**, it bridges the gap between **financial theory and practical risk management**.

> 🎯 *Goal:* Understand whether an option is **cheap or expensive**, identify its **key risks**, and propose **actionable hedging strategies** — all without heavy mathematics.

---

## 🔍 What This Project Does

✅ Fetches **live stock & option data** using `yfinance`  
✅ Estimates **historical volatility** from 12 months of price data  
✅ Prices options using **Black–Scholes intuition**  
✅ Computes and explains **key Greeks**:
- **Delta** – sensitivity to stock price
- **Theta** – time decay
- **Vega** – volatility exposure  
✅ Compares **model price vs market price**  
✅ Highlights **risk exposure** and **hedging logic**  
✅ Presents insights in a **consulting-style narrative**

---

## 🧩 Key Insights (Executive Summary)

📌 Options prices are driven not only by stock movement, but also by **time decay and volatility shifts**  
📌 Greeks translate complex math into **simple risk signals**  
📌 Delta can be practically hedged using the **underlying stock**  
📌 Market prices may differ from model prices due to:
- Implied volatility
- Liquidity
- Market sentiment
- Demand–supply imbalance

---

## 🛠️ Tech Stack

| Component | Tool |
|---------|------|
| Language | Python |
| Market Data | yfinance |
| Analytics | NumPy, Pandas |
| Visualization | Matplotlib |
| Finance Logic | Black–Scholes intuition |

---

## 📂 Repository Structure

```text
📁 options-pricing-risk-analysis
│
├── 📘 options_pricing_analysis.ipynb   # Interactive analysis & explanations
├── 📜 options_pricing_analysis.py      # Clean, modular Python script
├── 📄 README.md                        # Project documentation
