# Bank Marketing – Term Deposit Subscription Prediction

## Project Overview

This project aims to predict whether a bank customer will subscribe to a term deposit based on demographic, financial, and previous marketing campaign information.

The task is formulated as a **binary classification problem** using the UCI Bank Marketing dataset.

The main objective is to identify potential customers while evaluating the trade-off between precision and recall.

## Dataset

- **Source:** [UCI Machine Learning Repository – Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing)
- **Dataset file:** `bank-full.csv`
- **Samples:** 45,211
- **Features:** 16
- **Target:** `y` (yes/no)

The dataset contains information about bank customers and their interactions with previous marketing campaigns.

### Target Distribution

| Class | Count | Percentage |
|---|---:|---:|
| No | 39,922 | 88.30% |
| Yes | 5,289 | 11.70% |

The target variable is imbalanced, so accuracy alone is not sufficient for evaluating model performance.

**Note:** The raw dataset is not included in this repository. Download it from the UCI repository and place `bank-full.csv` inside `data/raw/`.

## Project Structure

```text
Bank-Marketing-ML/
│
├── data/
│   └── raw/
│       └── bank-full.csv
│
├── notebooks/
│   ├── 01_EDA.ipynb
│   └── 02_Modeling.ipynb
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Methodology

### 1. Exploratory Data Analysis

The dataset was examined to understand:

- Target class distribution
- Missing and duplicate values
- Categorical feature distributions
- Subscription rates across customer groups
- Relationships between campaign-related variables

No missing values or duplicate rows were found.

### 2. Data Preprocessing

The following preprocessing steps were applied:

- Target variable converted into binary format (`yes = 1`, `no = 0`).
- `duration` excluded from model features because call duration is only known after the marketing call. Including it could introduce data leakage.
- Numerical features scaled using `StandardScaler`.
- Categorical features encoded using `OneHotEncoder`.
- Preprocessing and models combined using Scikit-learn Pipelines.

### 3. Train, Validation and Test Split

The dataset was divided using stratified sampling:

| Dataset | Samples | Percentage |
|---|---:|---:|
| Training | 27,126 | 60% |
| Validation | 9,042 | 20% |
| Test | 9,043 | 20% |

The test set was kept separate during model selection and hyperparameter tuning.

### 4. Models

The following models were evaluated:

- Dummy Classifier (Baseline)
- Logistic Regression
- K-Nearest Neighbors (KNN)
- Random Forest

RandomizedSearchCV and stratified cross-validation were used for hyperparameter tuning.

Average Precision was selected as the primary model selection metric because of the imbalanced target distribution.

### 5. Threshold Selection

The tuned Random Forest model was selected based on its validation performance.

A classification threshold of **0.2** was selected using validation predictions to improve the balance between precision and recall, with F1-score as the selection criterion.

The same threshold was retained for the final test evaluation.

## Results

### Validation Results

| Metric | Tuned Random Forest | Tuned Logistic Regression |
|---|---:|---:|
| Average Precision | 0.4543 | 0.4055 |
| ROC-AUC | 0.7951 | 0.7652 |
| Balanced Accuracy | 0.5802 | 0.5765 |

Random Forest achieved better Average Precision and ROC-AUC, making it the selected final model.

### Final Test Results – Random Forest

**Classification threshold: 0.2**

| Metric | Score |
|---|---:|
| Accuracy | 0.8679 |
| Precision | 0.4495 |
| Recall | 0.5766 |
| F1-score | 0.5052 |
| Balanced Accuracy | 0.7415 |
| Average Precision | 0.4887 |
| ROC-AUC | 0.8041 |

### Confusion Matrix

| | Predicted No | Predicted Yes |
|---|---:|---:|
| Actual No | 7,238 | 747 |
| Actual Yes | 448 | 610 |

The final model correctly identified 610 out of 1,058 customers who subscribed to a term deposit.

The recall score of 0.5766 indicates that the model identified approximately 57.66% of actual subscribers.

## Error Analysis and Feature Importance

Error analysis was performed on the validation set using the selected threshold.

The analysis identified different false positive and false negative patterns across customer groups.

Some notable observations included:

- Customers with unknown contact information showed a high false negative rate.
- Customers with housing loans showed a relatively high false negative rate.
- Blue-collar customers also showed a high false negative rate.

Permutation Feature Importance was calculated using Average Precision as the scoring metric.

The most influential features were:

1. `month`
2. `poutcome`
3. `contact`
4. `housing`
5. `day`

These results indicate that campaign-related information played an important role in the model's predictions.

Feature importance measures model reliance on features and should not be interpreted as evidence of causation.

## Limitations

- The target variable is imbalanced.
- The selected threshold creates a trade-off between precision and recall.
- Some customer categories have relatively small sample sizes, making their error rates less stable.
- The model relies heavily on campaign-related variables.
- Model performance on new data may differ from the reported test results.
- The dataset may not fully represent current banking customer behavior.

## Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/Bedirhan03Kilic/Bank-Marketing-ML.git
cd Bank-Marketing-ML
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the dataset

Download the Bank Marketing dataset from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/222/bank+marketing).

Extract the dataset and place `bank-full.csv` in:

```text
data/raw/bank-full.csv
```

### 5. Run the notebooks

Start Jupyter Notebook:

```bash
jupyter notebook
```

Run the notebooks in order:

1. `01_EDA.ipynb`
2. `02_Modeling.ipynb`

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook
- Git and GitHub

## Author

**Bedirhan Kılıç**

GitHub: [Bedirhan03Kilic](https://github.com/Bedirhan03Kilic)
