# ChurnCite | Churn Prediction, Customer Segmentation and Local RAG Assistant

<p align="center">
End-to-end Machine Learning, K-Means Customer Segmentation, Power BI Analytics, and Evidence-Grounded Local RAG Assistant for customer retention and business insights.
</p>

---

# Project Overview

**ChurnCite** analyzes telecommunications customer behavior, predicts churn probability, segments customers into actionable behavioral groups, and answers analytical questions using a citation-verified Retrieval-Augmented Generation (RAG) assistant.

The platform combines supervised churn classification, unsupervised K-Means clustering, statistical cohort comparisons with 95% Wilson confidence intervals, an interactive Power BI dashboard, and a local LLM workflow powered by **Ollama** (`Llama 3.2`) and **TF-IDF** retrieval over dataset cohorts, documentation, and AST-parsed training notebook code.

---

# Live Demo

https://churncite.streamlit.app/

---

# Features

Customer Data Analysis  
Exploratory Data Analysis (EDA)  
Data Cleaning and Preprocessing  
K-Means Customer Segmentation (4 Behavioral Clusters)  
Customer Churn Prediction with Risk Scoring  
Cohort Comparison with 95% Wilson Confidence Intervals  
Evidence-Grounded RAG Assistant (TF-IDF + AST Notebook Provenance)  
Local LLM Explanations via Ollama with `[n]` Source Citation Checks  
Automated Regression & Citation Evaluation Suite  
Interactive Power BI Dashboard & Data Visualization  
Classification Report & Confusion Matrix Analysis  

---

# Dataset Information

**Dataset:** Telco Customer Churn Dataset

Dataset Source:

https://www.kaggle.com/datasets/blastchar/telco-customer-churn

### Dataset Description

The dataset contains customer information from a telecommunications company and is used to predict customer churn behavior and segment customer profiles.

Dataset includes:

- Customer demographics (`gender`, `SeniorCitizen`, `Partner`, `Dependents`)
- Customer account details (`tenure`, `Contract`, `PaymentMethod`)
- Monthly charges (`MonthlyCharges`)
- Total charges (`TotalCharges`)
- Service subscriptions (`InternetService`, `PhoneService`, `OnlineSecurity`, `TechSupport`, etc.)
- Customer churn status (`Churn`)

### Target Variable

```text
Churn

Yes → Customer Leaves Service
No  → Customer Stays
```

Total Records:

```text
7043 Customer Records (7032 valid records after cleaning non-numeric TotalCharges)
```

---

# Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-Learn (Classification, StandardScaler, K-Means, TF-IDF)
- Ollama (Local LLM Inference — Llama 3.2)
- Streamlit
- Power BI
- Jupyter Notebook

---

# Tools Used

| Tool | Purpose |
|--------|----------|
| PyCharm | Application Development Environment |
| Jupyter Notebook | EDA, Clustering, and Model Building |
| Git | Version Control |
| GitHub | Repository Hosting |
| Streamlit | Interactive Web Application |
| Ollama | Local LLM Inference for RAG Explanations |
| Power BI | Business Intelligence Dashboard |

---

# Project Workflow

### Step 1: Data Collection

- Loaded Telco Customer Churn dataset (`7,043` records)
- Imported required Python data science and ML libraries

### Step 2: Data Cleaning

- Coerced `TotalCharges` to numeric and excluded `11` non-numeric rows (`7,032` valid records)
- Checked duplicate values and standardized target encoding

### Step 3: Exploratory Data Analysis

- Customer churn distribution analysis across tenure, contracts, and services
- Monthly charges and total charges distribution analysis
- Correlation analysis and data visualization

### Step 4: Data Preprocessing

- Feature encoding and target mapping
- Feature scaling using `StandardScaler` (`tenure`, `MonthlyCharges`, `TotalCharges`)
- Train-test split

### Step 5: Supervised Model Building & Evaluation

- Trained machine learning classification model (`churn_model.pkl`, `scaler.pkl`)
- Generated confusion matrix and classification report (Accuracy, Precision, Recall, F1 Score)

### Step 6: Unsupervised Customer Segmentation

- Trained a 4-cluster K-Means model (`segmentation_model.pkl`, `segmentation_scaler.pkl`)
- Mapped clusters into business segments: *Long-term, Low-spend*, *High-value, Long-term*, *New, Low-spend*, and *New, High-spend*

### Step 7: Evidence-Grounded RAG & Evaluation Pipeline

- Indexed cohort statistics, `README.md`, and AST-parsed training cells from `Model_Building.ipynb` using TF-IDF
- Integrated local Ollama (`llama3.2:3b`) with strict `[n]` source citation validation and an 8-point regression test suite

### Step 8: Deployment

- Deployed multi-workspace Streamlit app (`Ask about churn`, `Compare cohorts`, `Predict a customer`, `Evaluate assistant`)
- Built executive Power BI dashboard for stakeholder reporting

---

# Local Setup

```bash
git clone [https://github.com/adityasourav/ChurnCite.git](https://github.com/adityasourav/ChurnCite.git)
cd ChurnCite
pip install -r requirements.txt
streamlit run app/app.py
```

To enable local LLM explanations in **Ask about churn**:

```bash
ollama pull llama3.2:3b
ollama serve
```

---

# Power BI Dashboard

To complement the machine learning and RAG system, an interactive Power BI dashboard was developed for business intelligence and customer retention analysis.

The dashboard enables stakeholders to:

- Monitor customer churn metrics
- Analyze churn distribution across customer segments
- Explore contract-based churn behavior
- Evaluate internet service impact on churn
- Analyze customer tenure patterns
- Compare churn across payment methods
- Apply interactive filters for deeper business insights

---

# Dashboard Features

### KPI Cards

- Total Customers
- Churned Customers
- Churn Rate (%)

### Interactive Filters

- Gender
- Contract Type
- Internet Service
- Senior Citizen

### Business Insights Visualizations

- Customer Churn Distribution
- Contract Type vs Churn Analysis
- Internet Service vs Churn Analysis
- Customer Tenure Distribution
- Payment Method vs Churn Analysis

---

# Power BI Dashboard Preview

## Dashboard Overview

<p align="center">
<img src="./images/dashboard_Overview.png" width="900">
</p>

## Contract Type Analysis

<p align="center">
<img src="./images/contract_analysis.png" width="900">
</p>

## Internet Service Analysis

<p align="center">
<img src="./images/Internet_service_analysis.png" width="900">
</p>

## Customer Tenure Analysis

<p align="center">
<img src="./images/Tenure_analysis.png" width="900">
</p>

## Payment Method Analysis

<p align="center">
<img src="./images/monthly_charges.png" width="900">
</p>

---

# Key Business Insights

- Overall customer churn rate is **26.58%** (`1,869` of `7,032` valid customers).
- Month-to-Month contract customers exhibit the highest churn behavior across all tenure cohorts.
- Customers in their first six months (`tenure <= 6`) have a **53.33%** churn rate, reaching **74.15%** among early-tenure Fiber Optic users on Month-to-Month contracts.
- Fiber Optic users and Electronic Check payers show comparatively higher churn rates.
- Customers with longer tenure are significantly more likely to remain subscribed.
- K-Means customer segmentation isolates high-risk behavioral cohorts (such as *New, High-spend*) for targeted retention outreach.

---

# Project Impact

ChurnCite combines Machine Learning, Unsupervised Clustering, Retrieval-Augmented Generation (RAG), and Business Intelligence into a single customer retention solution.

The integration of Streamlit, Scikit-Learn, Ollama, and Power BI provides predictive risk scoring, statistical cohort analysis, citation-verified Q&A, and executive reporting suitable for Data Science, Machine Learning, and Business Analyst roles.

---

# Workflow Diagram

<p align="center">
<img src="./images/workflow.png" width="900">
</p>

---

# Project Visualizations

## Customer Churn Distribution

<p align="center">
<img src="./images/churn_distribution.png" width="700">
</p>

Shows distribution of customer churn.

---

## Correlation Heatmap

<p align="center">
<img src="./images/correlation_heatmap.png" width="700">
</p>

Displays relationships among multiple features.

---

## Monthly Charges Analysis

<p align="center">
<img src="./images/monthly_charges.png" width="700">
</p>

Shows effect of monthly charges.

---

## Scatter Plot Analysis

<p align="center">
<img src="./images/scatter_plot.png" width="700">
</p>

Displays feature relationships.

---

## Customer Churn Analysis

<p align="center">
<img src="./images/cus_churn.png" width="700">
</p>

Shows churn-related customer patterns.

---

## Customer Retention Analysis

<p align="center">
<img src="./images/cus_stay.png" width="700">
</p>

Shows customer retention patterns.

---

## Confusion Matrix

<p align="center">
<img src="./images/confusion_matrix.png" width="700">
</p>

Illustrates model prediction performance.

---

## Classification Report

<p align="center">
<img src="./images/classification_report.png" width="700">
</p>

Displays precision, recall, and F1 score.

---

# Results

Performance metrics & verification:

- Accuracy
- Precision
- Recall
- F1 Score
- 8/8 Deterministic RAG Regression & Citation Grounding Checks Passed

---

# Future Improvements

- Include categorical contract and service features in the live prediction pipeline
- Add dense vector embeddings alongside TF-IDF for hybrid retrieval
- Integrate SHAP feature importance explanations for individual customer predictions
- Add randomized holdout experiment tracking for retention campaign uplift measurement
