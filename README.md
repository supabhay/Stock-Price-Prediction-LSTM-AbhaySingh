# Stock Price Prediction using LSTM  

**Author:** Abhay Singh  
**Internship Project — 2025**  
**Organization:** Sopra Steria  

---

## Project Overview  
This project implements a **Long Short-Term Memory (LSTM)** based deep learning model to forecast stock closing prices.  
It includes:  
- A **Streamlit web app** for interactive predictions.  
- A **Google Colab notebook** for end-to-end training and evaluation.  
- A **slide deck** summarizing the work.  

*This project is for educational and research purposes only. It is **not** intended as financial advice.*  

---

## Features  
- Fetches up to **10 years of historical stock data** via Yahoo Finance.  
- Preprocesses data with **MinMax scaling** and 60-day lookback windows.  
- Trains a **2-layer LSTM** with dropout regularization.  
- Visualizes:  
  - Historical stock prices  
  - Predicted vs Actual prices  
  - Future *n*-day forecast  
- Interactive **Streamlit app** for end users.  

---

## Tech Stack  
- **Python 3.10+**  
- **Streamlit** – web app  
- **TensorFlow/Keras** – LSTM model  
- **scikit-learn** – preprocessing & metrics  
- **yfinance** – stock data  
- **Matplotlib** – visualization  

---