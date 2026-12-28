# Iris Flower Classification

**Oasis Infobyte Data Science Internship, Task 01** · Vaibhav Satish Zipare

## Project overview
A machine learning project that classifies Iris flowers as Setosa, Versicolor or Virginica,
with an analysis notebook, a saved model, a Streamlit dashboard and automated tests.

## Problem statement
Given sepal length, sepal width, petal length and petal width (in cm), predict the species.

## Objectives
- Explore the data and identify the most useful features.
- Compare four classifiers without data leakage.
- Save the best pipeline and use it in a dashboard.

## Dataset and attribution
The Iris dataset from `sklearn.datasets.load_iris`: 150 flowers, 50 per species, 4 numeric
features, no missing values, one repeated row (kept).

Attribution: R. A. Fisher, "The use of multiple measurements in taxonomic problems", *Annals of
Eugenics*, 1936; measurements collected by Edgar Anderson. Also distributed by the
[UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/53/iris).
The scikit-learn copy differs from the UCI copy in two data points.

## Technologies
Python 3.12, pandas, NumPy, scikit-learn, Matplotlib, seaborn, Streamlit (with Altair), Joblib,
Jupyter, pytest.

## Workflow
1. Load and inspect the data
2. Exploratory data analysis
3. Feature analysis
4. Stratified 80:20 split (`random_state=42`)
5. Pipelines for Logistic Regression, KNN, SVM and Random Forest
6. Stratified 5-fold cross-validation on the training set
7. Model selection and test evaluation
8. Save the pipeline, predict, visualise

## Project structure
```text
DataScience-Task1-IrisFlowerClassification/
├── VaibhavZipare_Task1.ipynb
├── app.py
├── README.md
├── CONCEPTS.md
├── requirements.txt
├── .streamlit/config.toml      (dashboard colours)
├── models/iris_model.joblib    (created by the notebook)
├── outputs/                    (charts and metrics, created by the notebook)
└── tests/test_prediction.py
```

## Installation (Windows PowerShell)
```powershell
cd C:\Users\VAIBHAV\Desktop\OIBSIP
.\.venv\Scripts\Activate.ps1
cd DataScience-Task1-IrisFlowerClassification
python -m pip install -r requirements.txt   # only installs what is missing
```

## Run the notebook
In VS Code, open the notebook, choose the **Python (OIBSIP)** kernel and click **Run All**.

Or from PowerShell, in the project folder with `.venv` active:
```powershell
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=python3 VaibhavZipare_Task1.ipynb
```

## Launch the dashboard
```powershell
python -m streamlit run app.py
```

## Run the tests
```powershell
python -m pytest -v
```

## Evaluation methodology
- The test set (30 flowers) is separated first; scaling is learned inside each pipeline.
- The model is chosen by mean 5-fold cross-validation macro F1 on the 120 training flowers.
  Ties go to the smaller standard deviation, then the simpler model.
- Test results are reported for all four but do not affect the choice.

### Results
From a run with `random_state=42`. Different library versions may change them slightly;
`outputs/model_metrics.json` holds the values from your latest run.

| Model | CV macro F1 | Test accuracy | Test macro F1 |
|---|---|---|---|
| Logistic Regression | 0.958 ± 0.027 | 93.3% | 0.933 |
| K-Nearest Neighbours | 0.958 ± 0.027 | 93.3% | 0.933 |
| Support Vector Machine | 0.967 ± 0.017 | 96.7% | 0.967 |
| Random Forest | 0.949 ± 0.032 | 90.0% | 0.900 |

Selected model: **Support Vector Machine**. With such a small test set, one flower is worth about
3.3 accuracy points, so these differences are not strong evidence that one model is better.

## Visualisations
| Species distribution | Pairplot |
|---|---|
| ![Species distribution](outputs/species_distribution.png) | ![Pairplot](outputs/pairplot.png) |

| Feature distributions | Boxplots |
|---|---|
| ![Distributions](outputs/feature_distributions.png) | ![Boxplots](outputs/boxplots.png) |

| Correlation | Feature importance |
|---|---|
| ![Correlation](outputs/correlation_heatmap.png) | ![Importance](outputs/feature_importance.png) |

| Petal scatter | Sepal scatter |
|---|---|
| ![Petal](outputs/petal_scatter.png) | ![Sepal](outputs/sepal_scatter.png) |

| Model comparison | Confusion matrices |
|---|---|
| ![Comparison](outputs/model_comparison.png) | ![Confusion](outputs/confusion_matrices.png) |

## Limitations
- Small dataset and a single train-test split.
- Only three species; any input is assigned to one of them.
- Probability estimates are rough with this little data.
- Only load model files you created yourself, because Joblib files can execute code.

## Future improvements
Repeated or nested cross-validation, light hyperparameter tuning, a low-confidence "unsure"
option, and testing on newly measured flowers.

## Author and AI assistance
Vaibhav Satish Zipare, [github.com/vaibhavzipare/OIBSIP](https://github.com/vaibhavzipare/OIBSIP).
The code and documentation in this project were generated with Claude (Anthropic).
