# OIBSIP — Data Science Internship

**Oasis Infobyte Internship Program | 2027**

A collection of data science and machine learning projects developed as part of the Oasis Infobyte Data Science Internship.

## Repository Overview

| Task | Project | Area |
|---|---|---|
| 01 | Iris Flower Classification | Machine Learning / Classification |
| 02 | Unemployment Analysis | Exploratory Data Analysis |
| 03 | Car Price Prediction | Regression / Predictive Modelling |
| 04 | Email Spam Detection | NLP / Classification |
| 05 | Sales Prediction | Regression / Forecasting |

## Task 01 — Iris Flower Classification

A machine learning project that predicts Iris flower species using four measurements: sepal length, sepal width, petal length and petal width.

**Implemented features:**
- Exploratory data analysis and visualizations
- Comparison of Logistic Regression, KNN, SVM and Random Forest
- Cross-validation and model evaluation
- Saved machine learning pipeline
- Interactive Streamlit prediction dashboard
- Automated tests using pytest

**Selected model:** Support Vector Machine (SVM)

**Reported test accuracy:** 96.7%

[View Task 01 Project](./DataScience-Task1-IrisFlowerClassification/)

## Technology Stack

- Python
- pandas and NumPy
- scikit-learn
- Matplotlib and Seaborn
- Streamlit
- Jupyter Notebook
- pytest
- Git and GitHub

## Repository Structure

```text
OIBSIP/
├── DataScience-Task1-IrisFlowerClassification/
├── DataScience-Task2-UnemploymentAnalysis/
├── DataScience-Task3-CarPricePrediction/
├── DataScience-Task4-EmailSpamDetection/
├── DataScience-Task5-SalesPrediction/
├── .gitignore
└── README.md
```

## Getting Started

### Prerequisites
- Python 3.10 or later
- Git
- Visual Studio Code (recommended)

### Run Task 01

Clone the repository:

```bash
git clone https://github.com/vaibhavzipare/OIBSIP.git
cd OIBSIP
```

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install Task 01 dependencies:

```powershell
cd DataScience-Task1-IrisFlowerClassification
python -m pip install -r requirements.txt
```

Launch the dashboard:

```powershell
python -m streamlit run app.py
```

Run automated tests:

```powershell
python -m pytest -v
```

Refer to the README inside each task directory for project-specific instructions.

## Learning Objectives

- Data cleaning and preparation
- Exploratory data analysis
- Machine learning algorithm implementation
- Model evaluation and validation
- Interactive application development
- Python testing and documentation

## Author

**Vaibhav Satish Zipare**

Computer Science and Engineering Student

- GitHub: [@vaibhavzipare](https://github.com/vaibhavzipare)
- Repository: [OIBSIP](https://github.com/vaibhavzipare/OIBSIP)

---

*Developed as part of the Oasis Infobyte Data Science Internship Program, 2027.*
