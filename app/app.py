import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import json
import os

# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------
# -----------------------------------
# PROJECT PATH CONFIGURATION
# -----------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Main project directory (one level above app)
PROJECT_DIR = os.path.dirname(BASE_DIR)

MODEL_PATH = os.path.join(
    PROJECT_DIR,
    "models",
    "yes_bank_decision_tree.pkl"
)

FEATURE_PATH = os.path.join(
    PROJECT_DIR,
    "models",
    "feature_names.json"
)

METRICS_PATH = os.path.join(
    PROJECT_DIR,
    "models",
    "model_metrics.json"
)

DATA_PATH = os.path.join(
    PROJECT_DIR,
    "outputs",
    "yes_bank_cleaned.csv"
)

COMPARISON_PATH = os.path.join(
    PROJECT_DIR, "outputs", "model_comparison.csv"
)

model = joblib.load(MODEL_PATH)

with open(FEATURE_PATH, "r") as file:
    features = json.load(file)

with open(METRICS_PATH, "r") as file:
    metrics = json.load(file)

df = pd.read_csv(DATA_PATH)

df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)
  


# -----------------------------------
# CUSTOM CSS
# -----------------------------------

st.markdown("""
<style>

.main {
    background-color: #0E1117;
}

h1, h2, h3 {
    color: #FFFFFF;
}

.metric-card {
    background-color: #1E2533;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #303A4B;
}

.metric-title {
    color: #AAB4C3;
    font-size: 14px;
}

.metric-value {
    color: #FFFFFF;
    font-size: 26px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)


# -----------------------------------
# SIDEBAR
# -----------------------------------

st.sidebar.title("📈 YES BANK Analytics")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Stock Data Overview",
        "Stock Price Prediction",
        "Model Performance"
    ]
)

st.sidebar.markdown("---")

st.sidebar.info(
    "YES BANK Stock Price Prediction using Machine Learning"
)


# -----------------------------------
# HOME DASHBOARD
# -----------------------------------

if page == "Home":

    st.title("YES BANK Stock Price Prediction")

    st.markdown(
        "### Machine Learning Based Stock Market Analysis"
    )

    st.write(
        "This application uses a trained Decision Tree "
        "Regression model to predict the next month's "
        "YES BANK closing stock price."
    )

    st.markdown("---")

    # KPI CARDS
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Selected Model",
            "Decision Tree"
        )

    with col2:
        st.metric(
            "Historical Records",
            len(df)
        )

    with col3:
        st.metric(
            "Model R² Score",
            f"{metrics['R2_Score']:.4f}"
        )

    st.markdown("---")

    st.subheader("Project Overview")

    st.write("""
    **Project Objective:**

    To analyze historical YES BANK stock market data
    and predict the next month's closing price using
    machine learning techniques.

    **Machine Learning Models Implemented:**

    - Linear Regression
    - Decision Tree Regressor
    - Random Forest Regressor

    **Selected Model:** Decision Tree Regressor
    """)
# -----------------------------------
# STOCK DATA OVERVIEW
# -----------------------------------

elif page == "Stock Data Overview":

    st.title("YES BANK - Historical Stock Analysis")

    st.write(
        "Explore historical YES BANK stock market data "
        "and analyze price movements over time."
    )

    st.markdown("---")

    # Date filtering
    min_date = df["Date"].min().date()
    max_date = df["Date"].max().date()

    date_range = st.date_input(
        "Select Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )

    # Apply date filter
    if isinstance(date_range, (tuple, list)) and len(date_range) == 2:

        filtered_df = df[
            (df["Date"].dt.date >= date_range[0]) &
            (df["Date"].dt.date <= date_range[1])
        ].copy()

    else:
        filtered_df = df.copy()

    if filtered_df.empty:
        st.warning("No stock records found for the selected dates.")

    else:

        # -----------------------------------
        # KPI CARDS
        # -----------------------------------

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Latest Closing Price",
                f"₹{filtered_df['Close'].iloc[-1]:.2f}"
            )

        with col2:
            st.metric(
                "Highest Closing Price",
                f"₹{filtered_df['Close'].max():.2f}"
            )

        with col3:
            st.metric(
                "Lowest Closing Price",
                f"₹{filtered_df['Close'].min():.2f}"
            )

        st.markdown("---")

        # -----------------------------------
        # HISTORICAL CLOSING PRICE
        # -----------------------------------

        st.subheader("Historical Closing Price Trend")

        st.line_chart(
            filtered_df.set_index("Date")["Close"]
        )

        # -----------------------------------
        # OHLC PRICE COMPARISON
        # -----------------------------------

        st.subheader("Open, High, Low and Close Prices")

        price_columns = ["Open", "High", "Low", "Close"]

        st.line_chart(
            filtered_df.set_index("Date")[price_columns]
        )

        # -----------------------------------
        # PRICE RANGE
        # -----------------------------------

        if "Price_Range" in filtered_df.columns:

            st.subheader("Monthly Price Range")

            st.bar_chart(
                filtered_df.set_index("Date")["Price_Range"]
            )

        # -----------------------------------
        # VOLUME CHART (IF AVAILABLE)
        # -----------------------------------

        if "Volume" in filtered_df.columns:

            st.subheader("Trading Volume")

            st.bar_chart(
                filtered_df.set_index("Date")["Volume"]
            )

        # -----------------------------------
        # HISTORICAL DATA TABLE
        # -----------------------------------

        st.markdown("---")

        st.subheader("Historical Stock Records")

        st.dataframe(
            filtered_df,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            f"Displaying {len(filtered_df)} historical records."
        )

# -----------------------------------
# STOCK PRICE PREDICTION
# -----------------------------------

elif page == "Stock Price Prediction":

    st.title("YES BANK - Stock Price Prediction")

    st.write(
        "Predict the next month's YES BANK closing price "
        "using our trained Decision Tree Regression model."
    )

    st.markdown("---")

    if len(df) < 7:
        st.warning("Insufficient historical records for prediction.")

    else:

        # Prepare latest historical observation
        prediction_data = df.copy()

        prediction_data = prediction_data.sort_values(
            "Date"
        ).reset_index(drop=True)

        # Generate required features
        prediction_data["Year"] = (
            prediction_data["Date"].dt.year
        )

        prediction_data["Month"] = (
            prediction_data["Date"].dt.month
        )

        prediction_data["Price_Range"] = (
            prediction_data["High"] - prediction_data["Low"]
        )

        prediction_data["Monthly_Return"] = (
            prediction_data["Close"].pct_change() * 100
        )

        prediction_data["MA_3"] = (
            prediction_data["Close"].rolling(3).mean()
        )

        prediction_data["MA_6"] = (
            prediction_data["Close"].rolling(6).mean()
        )

        prediction_data["Volatility_3M"] = (
            prediction_data["Monthly_Return"].rolling(3).std()
        )

        prediction_data["Close_Lag_1"] = (
            prediction_data["Close"].shift(1)
        )

        prediction_data["Close_Lag_2"] = (
            prediction_data["Close"].shift(2)
        )

        prediction_data["Close_Lag_3"] = (
            prediction_data["Close"].shift(3)
        )

        prediction_data["Return_Lag_1"] = (
            prediction_data["Monthly_Return"].shift(1)
        )

        # Select the latest row
        latest_data = prediction_data.iloc[[-1]].copy()

        # Check required feature availability
        if latest_data[features].isnull().any().any():

            st.error(
                "Unable to generate prediction. "
                "Some required features contain missing values."
            )

        else:

            # Arrange features in the exact training order
            input_features = latest_data[features]

            # Generate prediction
            predicted_price = model.predict(
                input_features
            )[0]

            latest_price = float(
                latest_data["Close"].iloc[0]
            )

            latest_date = latest_data["Date"].iloc[0]

            # Calculate price difference
            price_difference = (
                predicted_price - latest_price
            )

            percentage_change = (
                price_difference / latest_price
            ) * 100 if latest_price != 0 else 0

            # Display prediction
            st.subheader("Prediction Results")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Latest Closing Price",
                    f"₹{latest_price:.2f}"
                )

            with col2:
                st.metric(
                    "Predicted Next Closing Price",
                    f"₹{predicted_price:.2f}"
                )

            with col3:
                st.metric(
                    "Predicted Change",
                    f"{percentage_change:.2f}%"
                )

            st.markdown("---")

            st.subheader("Prediction Summary")

            st.write(
                f"Latest historical observation: "
                f"{latest_date.strftime('%B %Y')}"
            )

            st.write(
                f"Predicted next month's closing price: "
                f"₹{predicted_price:.2f}"
            )

            st.write(
                f"Difference from latest closing price: "
                f"₹{price_difference:.2f}"
            )

            st.info(
                "This is an experimental machine learning "
                "prediction based on historical data. "
                "It is not a guaranteed future stock price "
                "or investment recommendation."
            )

# MODEL PERFORMANCE PAGE
elif page == "Model Performance":

    st.title("YES BANK - Model Performance")

    st.write(
        "This section presents the evaluation results "
        "of the machine learning models used in this project."
    )

    st.markdown("---")

    # Selected Model
    st.subheader("Selected Machine Learning Model")

    st.success("Decision Tree Regression")

    # Evaluation Metrics
    st.subheader("Final Model Evaluation Metrics")

    col1, col2 = st.columns(2)
    col3, col4 = st.columns(2)

    with col1:
        st.metric(
            "Mean Absolute Error (MAE)",
            f"{metrics['MAE']:.4f}"
        )

    with col2:
        st.metric(
            "Mean Squared Error (MSE)",
            f"{metrics['MSE']:.4f}"
        )

    with col3:
        st.metric(
            "Root Mean Squared Error (RMSE)",
            f"{metrics['RMSE']:.4f}"
        )

    with col4:
        st.metric(
            "R² Score",
            f"{metrics['R2_Score']:.4f}"
        )

    st.markdown("---")

    # Model Comparison
    st.subheader("Model Comparison")

    if os.path.exists(COMPARISON_PATH):

        comparison_df = pd.read_csv(COMPARISON_PATH)

        st.dataframe(
            comparison_df,
            use_container_width=True
        )

        # MAE Comparison
        if "Model" in comparison_df.columns and "MAE" in comparison_df.columns:

            st.subheader("MAE Comparison")

            mae_chart = comparison_df.set_index("Model")["MAE"]

            st.bar_chart(mae_chart)

        # RMSE Comparison
        if "Model" in comparison_df.columns and "RMSE" in comparison_df.columns:

            st.subheader("RMSE Comparison")

            rmse_chart = comparison_df.set_index("Model")["RMSE"]

            st.bar_chart(rmse_chart)

        # R2 Comparison
        if "R2 Score" in comparison_df.columns:

            st.subheader("R² Score Comparison")

            r2_chart = comparison_df.set_index("Model")["R2 Score"]

            st.bar_chart(r2_chart)

    else:

        st.warning(
            "Model comparison file was not found in the outputs folder."
        )

    st.markdown("---")

    st.info(
        "The Decision Tree Regression model was selected based on "
        "the evaluation performed during model development. "
        "Lower MAE and RMSE values indicate smaller prediction errors."
    )