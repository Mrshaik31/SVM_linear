# SVM_linear
# Lung Cancer Prediction using SVM

## Overview

A machine learning classification project that uses **Support Vector Machine (SVM)** to predict lung cancer based on health and lifestyle-related features.

The project compares multiple SVM kernels and uses **5-fold cross-validation** to select the best-performing model. A **Linear SVM** was selected for the final prediction model.

## Features

* Data preprocessing and cleaning
* SVM classification
* Comparison of Linear, Polynomial, and RBF kernels
* 5-fold cross-validation
* Model evaluation using accuracy and classification metrics
* Interactive prediction interface using **Streamlit**

## Tech Stack

* Python
* Pandas
* NumPy
* Scikit-learn
* Matplotlib
* Streamlit
* Joblib

## Run the Application

Install dependencies:

```bash
pip install -r requirements.txt
```

Run Streamlit:

```bash
streamlit run app.py
```

## Project Structure

```text
├── app.py
├── SVM_linear.pkl
├── lcs_synthetic_20000.csv
├── requirements.txt
└── README.md
```



