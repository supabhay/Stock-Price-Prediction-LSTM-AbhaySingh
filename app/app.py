import streamlit as st
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

st.title("Stock Price Prediction Using LSTM")
st.write("Enter a stock ticker to fetch historical data and predict future prices.")

ticker = st.text_input("Enter Stock Ticker (e.g., AAPL, TSLA, RELIANCE.NS)", "")
n_days = st.slider("Days to Predict into the Future", 1, 30, 5)

if st.button("Predict Stock Price"):
    # Fetch data
    st.write(f"Fetching data for **{ticker}**...")
    df = yf.download(ticker, period="10y")

    if df.empty:
        st.error("⚠️ Invalid ticker or no data found.")
    else:
        st.success("Data fetched successfully!")

        # Show raw data
        st.subheader("Historical Data")
        st.line_chart(df["Close"])

        # Prepare data
        data = df[['Close']].values
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_data = scaler.fit_transform(data)

        train_size = int(len(scaled_data) * 0.8)
        train_data, test_data = scaled_data[:train_size], scaled_data[train_size:]

        def create_dataset(dataset, time_step=60):
            X, Y = [], []
            for i in range(len(dataset) - time_step - 1):
                X.append(dataset[i:(i + time_step), 0])
                Y.append(dataset[i + time_step, 0])
            return np.array(X), np.array(Y)

        time_step = 60
        X_train, y_train = create_dataset(train_data, time_step)
        X_test, y_test = create_dataset(test_data, time_step)

        X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
        X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

        model = Sequential()
        model.add(LSTM(50, return_sequences=True, input_shape=(time_step, 1)))
        model.add(Dropout(0.2))
        model.add(LSTM(50, return_sequences=False))
        model.add(Dropout(0.2))
        model.add(Dense(1))

        model.compile(optimizer="adam", loss="mean_squared_error")
        model.fit(X_train, y_train, epochs=20, batch_size=32, verbose=0)

        predictions = model.predict(X_test)
        predictions = scaler.inverse_transform(predictions)

        actual_prices = scaler.inverse_transform(y_test.reshape(-1, 1))

        st.subheader("Predicted vs Actual Stock Prices")
        pred_df = pd.DataFrame({
            "Actual Price": actual_prices.flatten(),
            "Predicted Price": predictions.flatten()
        })
        st.line_chart(pred_df)

        st.subheader(f"Predicting Next {n_days} Days")

        last_data = test_data[-time_step:]
        future_input = last_data.reshape(1, -1)

        temp_input = list(future_input[0])
        output = []

        for _ in range(n_days):
            x_input = np.array(temp_input[-time_step:])
            x_input = x_input.reshape(1, time_step, 1)
            yhat = model.predict(x_input, verbose=0)
            temp_input.append(yhat[0][0])
            output.append(yhat[0][0])

        future_predictions = scaler.inverse_transform(np.array(output).reshape(-1, 1))

        future_df = pd.DataFrame(future_predictions, columns=["Future Prediction"])
        st.line_chart(future_df)

st.markdown(
    """
    <style>
    .footer {
        position: fixed;
        left: 0;
        bottom: 0;
        width: 100%;
        background-color: #0E1117;
        color: grey;
        text-align: center;
        padding: 10px;
        font-size: 14px;
        border-top: 1px solid #333;
    }
    </style>
    <div class="footer">
        © 2025 <b>ABHAY SINGH</b> | This project is my <b>Intellectual Property</b>.  
        Unauthorized use, reproduction, or distribution is prohibited.
    </div>
    """,
    unsafe_allow_html=True
)