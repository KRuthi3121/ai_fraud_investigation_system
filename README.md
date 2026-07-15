# AI Fraud Investigation System

An end-to-end machine learning project for detecting fraudulent financial applications and providing explainable fraud investigations using XGBoost, SHAP, FastAPI, and Large Language Models (LLMs).

---

## Project Overview

Financial institutions process millions of applications every day, making manual fraud detection both time-consuming and costly. Traditional fraud detection systems often produce predictions without explaining why an application was flagged.

This project aims to build an intelligent fraud investigation system that not only predicts fraudulent applications but also generates interpretable explanations to support fraud analysts during investigations.

The project follows a complete machine learning lifecycle, from exploratory data analysis to deployment, while emphasizing explainability and production readiness.

---

## Problem Statement

Develop a machine learning system capable of:

- Detecting fraudulent applications accurately.
- Handling highly imbalanced data.
- Explaining predictions using model interpretability techniques.
- Generating investigation summaries using Large Language Models.
- Deploying the solution as a production-ready REST API.

---

## Dataset

This project uses the **Bank Account Fraud (BAF) Dataset**, a synthetic financial fraud dataset developed for fraud detection research.

### Dataset Characteristics

- **Records:** 1,000,000
- **Features:** 32
- **Target Variable:** `fraud_bool`
- **Fraud Rate:** ~1.1%

The dataset contains customer demographic, behavioural, financial, and device-related information designed to simulate real-world fraud detection scenarios.

### Data Setup

The dataset is not included in this repository due to file size (GitHub's 100MB limit) and licensing. To reproduce the project:

1. Download the dataset from Kaggle: [Bank Account Fraud Dataset Suite (NeurIPS 2022)](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022)
2. Extract the archive into `data/raw/` so that `data/raw/archive/Base.csv` exists.
3. Run `notebooks/02_Data_Preprocessing.ipynb` to generate the processed train/test splits in `data/processed/`.

The dataset documentation (datasheet) is available in the [official BAF repository](https://github.com/feedzai/bank-account-fraud).

---

## Project Structure

```text
ai_fraud_detection_system/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── external/
│
├── notebooks/
│   ├── 01_Exploratory_Data_Analysis.ipynb
│   ├── 02_Data_Preprocessing.ipynb
│   ├── 03_Model_Development.ipynb
│   ├── 04_Model_Evaluation.ipynb
│   └── 05_Model_Explainability.ipynb
│
├── src/
│   ├── api/
│   ├── data/
│   ├── explainability/
│   ├── features/
│   ├── models/
│   └── rag/
│
├── models/
├── docs/
├── tests/
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Technology Stack

### Programming

- Python

### Data Analysis

- Pandas
- NumPy

### Visualization

- Matplotlib

### Machine Learning

- Scikit-learn
- XGBoost

### Explainability

- SHAP

### API Development

- FastAPI

### Deployment

- Docker
- Azure

---

## Project Workflow

```
Exploratory Data Analysis
            ↓
Data Preprocessing
            ↓
Feature Engineering
            ↓
Model Development
            ↓
Model Evaluation
            ↓
Model Explainability
            ↓
Fraud Investigation Assistant
            ↓
FastAPI Deployment
```

---

## Completed

- Dataset exploration
- Missing value analysis
- Target variable analysis
- Numerical feature analysis
- Categorical feature analysis
- Correlation analysis
- Feature relationship analysis
- EDA summary
- Data preprocessing (sentinel values → NaN, constant feature removal)
- Temporal train/test split (months 0–5 train / 6–7 test, per the BAF paper protocol)

---

## In Progress

- Baseline model development
- Class imbalance handling
- Model training

---

## Project Status

| Phase | Status |
|--------|--------|
| Exploratory Data Analysis | ✅ Completed |
| Data Preprocessing | ✅ Completed |
| Feature Engineering | ⏳ Planned |
| Model Development | ⏳ In Progress |
| Explainability | ⏳ Planned |
| Deployment | ⏳ Planned |

## Planned

- XGBoost optimisation
- SHAP explainability
- FastAPI deployment
- Docker containerisation
- Azure deployment
- LLM-powered fraud investigation assistant

---

## Key Findings from EDA

- The dataset contains no missing values.
- Fraud accounts for approximately **1.1%** of all applications.
- Several numerical variables exhibit strong skewness but do not require transformation for tree-based models.
- Behavioural features contain informative outliers that should be retained.
- Housing status, employment status, payment type, and device operating system show noticeable differences in fraud rates.
- `device_fraud_count` contains zero variance and will be removed during preprocessing.

---

## Future Improvements

- Hyperparameter optimisation
- Model monitoring
- Feature drift detection
- Streaming fraud detection
- Real-time investigation reports

---

## Author

**Kruthi Jangam**

MSc Computer Science  
University College Dublin