# YES BANK Stock Price Prediction 📈

A machine learning-based application that analyzes historical YES BANK stock market data and predicts the next month's closing price using regression techniques.

## 🚀 Live Demo

[**View Live Application**](https://yesbank-2okququaxt7ksuvvgae7pa.streamlit.app/)

## 📌 Project Overview

The objective of this project is to analyze historical YES BANK stock prices, identify patterns and trends, and develop a machine learning model to estimate the next month's closing price.

The project covers the complete machine learning workflow, from data preprocessing and exploratory data analysis to model development, evaluation, and deployment.

## 🎯 Objectives

- Analyze historical YES BANK stock market data.
- Perform data cleaning and preprocessing.
- Explore stock price trends through visualizations.
- Engineer meaningful features for prediction.
- Train and evaluate multiple regression models.
- Select the best-performing model based on evaluation results.
- Deploy the prediction application using Streamlit.

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Analysis | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Statistical Analysis | SciPy, Statsmodels |
| Model Serialization | Joblib |
| Application Development | Streamlit |
| Version Control | Git, GitHub |

## 📊 Dataset Information

- **Dataset:** YES BANK historical stock market data
- **Time Period:** July 2005 – November 2020
- **Total Records:** 185
- **Features:** Date, Open, High, Low, Close

## ⚙️ Project Workflow

1. Data Collection
2. Data Cleaning and Preprocessing
3. Exploratory Data Analysis (15 visualizations)
4. Feature Engineering
5. Hypothesis Testing
6. Feature Selection and Transformation
7. Time-Based Train-Test Split
8. Model Building
9. Hyperparameter Tuning
10. Model Evaluation and Validation
11. Model Saving and Loading
12. Streamlit Application Development
13. Deployment

## 🤖 Machine Learning Models

The following regression algorithms were implemented:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

**Selected Model:** Decision Tree Regression

The Decision Tree model was selected based on the evaluation performed during model development.

## 📈 Model Performance

| Evaluation Metric | Result |
|---|---:|
| MAE | 27.3456 |
| MSE | 1667.9959 |
| RMSE | 40.8411 |
| R² Score | 0.8973 |

Additional model comparisons were performed against a persistence baseline and the other regression models.

## 💻 Application Features

The Streamlit application includes four main sections:

### 1. Home
Provides the project overview, objectives, selected model, and dataset summary.

### 2. Stock Data Overview
- Historical stock price trends
- Date range filtering
- Latest, highest, and lowest closing prices
- Open, High, Low, and Close price visualization
- Monthly price range analysis
- Historical stock records

### 3. Stock Price Prediction
Predicts the next month's closing price using the trained Decision Tree Regression model and displays the estimated price difference.

### 4. Model Performance
Displays evaluation metrics and comparison charts for the implemented models.

## 📂 Project Structure

```text
YES-BANK-STOCK-PREDICTION/
│
├── app/
│   └── app.py
│
├── data/
│
├── models/
│   ├── yes_bank_decision_tree.pkl
│   ├── feature_names.json
│   ├── model_metrics.json
│   └── best_parameters.json
│
├── notebooks/
│   ├── 01_EDA.ipynb
│   └── 02_Machine_Learning.ipynb
│
├── outputs/
│   ├── yes_bank_cleaned.csv
│   └── model_comparison.csv
│
├── requirements.txt
├── .gitignore
└── README.md
```

## ▶️ Run Locally

**1. Clone the repository**

```bash
git clone https://github.com/pujalokku49-stack/yes_bank.git
```

**2. Navigate to the project folder**

```bash
cd yes_bank
```

**3. Create and activate a virtual environment**

```bash
python -m venv venv
```

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

**4. Install dependencies**

```bash
pip install -r requirements.txt
```

**5. Run the Streamlit application**

```bash
streamlit run app/app.py
```

## ⚠️ Disclaimer

This project is developed for educational and machine learning demonstration purposes only. The predicted stock prices are experimental estimates based on historical data and should not be considered guaranteed future prices or investment recommendations.

The dataset used in this project ends in November 2020. Therefore, the displayed prediction represents a historical next-month estimate rather than a current market forecast.

## 👩‍💻 Author

**Puja Lokku**

B.Tech – Computer Science and Engineering (AI & ML)

[GitHub](https://github.com/pujalokku49-stack/)

[LinkedIn](https://linkedin.com/in/puja-lokku-ai/)