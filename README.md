# Student Grade Prediction

A machine learning project that explores student academic performance and predicts final grades using demographic, social, and study-related attributes.

## Project Overview

The objective of this project is to estimate a student's final mathematics/Portuguese course grade (`G3`) from other available student attributes. The project focuses on understanding which factors are associated with academic performance, building regression models, and comparing their predictive performance.

The implementation is available in both a Jupyter/Colab notebook and a Python script.

## Dataset

The project uses the student performance dataset for the Portuguese course from the dataset: 
Title: Student Performance Data Set by UCI
link : https://www.kaggle.com/datasets/dskagglemt/student-performance-data-set

The target variable is:

- `G3` — the student's final grade.

The input features are the remaining selected student attributes. The earlier-period grades (`G1` and `G2`) are excluded from the feature set so that the model predicts the final grade without using those previous grades directly.

Examples of the attributes include study time, absences, previous class failures, age, family and social factors, and other student characteristics.

## What We Did

### 1. Data inspection and exploratory analysis

- Loaded the student dataset using Pandas.
- Inspected the dataset structure, column information, and missing-value count.
- Checked for duplicate records.
- Examined the distribution of final grades.
- Visualized the relationship between study time and final grades.
- Used a correlation heatmap to examine relationships among selected academic attributes.

### 2. Feature and target selection

- Selected `G3` as the prediction target.
- Excluded `G1`, `G2`, and `G3` from the input feature set.
- Split the data into training and testing sets using an 80:20 ratio.
- Used `random_state=42` to make the split reproducible.

### 3. Automatic preprocessing

Built a preprocessing pipeline using Scikit-learn's `ColumnTransformer` and `Pipeline`.

Numerical features:
- Missing values are filled using the median.
- Features are standardized using `StandardScaler`.

Categorical features:
- Missing values are filled using the most frequent value.
- Categories are converted into numerical representations using `OneHotEncoder`.
- `handle_unknown="ignore"` allows the pipeline to handle categories that were not seen during training.

Keeping preprocessing inside the model pipeline ensures that the transformations are fitted on the training data and then applied consistently to the test data.

### 4. Model development

Two regression algorithms were implemented and compared:

**Linear Regression**

Used as a baseline model to learn a linear relationship between the selected student attributes and the final grade.

**Random Forest Regressor**

Used to model potentially non-linear relationships between student attributes and final grades. The main configuration uses 200 trees, a maximum depth of 10, a minimum of 3 samples per leaf, and `random_state=42`.

Both models use the same preprocessing approach and training/testing split.

### 5. Model evaluation

The models are evaluated using:

- **Mean Absolute Error (MAE):** the average absolute difference between predicted and actual grades.
- **Root Mean Squared Error (RMSE):** penalizes larger prediction errors more strongly.
- **R² score:** indicates how much of the variation in final grades is explained by the model.

The project compares the Linear Regression and Random Forest results using these metrics.

### 6. Visualization and feature importance

- Plotted actual grades against predicted grades to inspect prediction errors.
- Extracted feature importance values from the trained Random Forest model.
- Displayed and plotted the ten most important transformed features.

These analyses help interpret model behavior and identify which input attributes contribute most to the Random Forest predictions.

### 7. Cross-validation and feature-set comparison

- Applied 5-fold cross-validation to the Random Forest pipeline.
- Compared a baseline feature set with reduced and minimal feature sets.
- Evaluated feature-set variants using MAE, RMSE, and R².
- Ran cross-validation for selected feature-set variants to examine performance across multiple folds.

This provides a more thorough comparison than relying only on a single train/test split.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook / Google Colab

## Repository Structure

```text
student-grade-prediction/
├── ML_project.ipynb
├── ml_project.py
└── .gitignore
```

- `ML_project.ipynb` — notebook containing the analysis and model development workflow.
- `ml_project.py` — Python script version of the project.
- `.gitignore` — specifies files Git should ignore.

## Running the Project

### 1. Clone the repository

```bash
git clone https://github.com/tansheed/student-grade-prediction.git
cd student-grade-prediction
```

### 2. Install the dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn openpyxl
```

### 3. Prepare the dataset

Place the student dataset in the location expected by the notebook/script and update the file path if necessary.

### 4. Run the notebook or script

Open `ML_project.ipynb` in Jupyter Notebook or Google Colab, or run:

```bash
python ml_project.py
```

## Scope and Limitations

- This is an educational machine learning project for exploring and predicting student performance.
- The model estimates grades from patterns in the dataset; it does not establish that any input factor causes a particular academic outcome.
- Predictions should not be treated as definitive judgments about a student's ability or future performance.
- The repository currently contains the analysis notebook and Python script; it does not include a deployed prediction web application.

## Possible Future Improvements

- Add a requirements file and a clearly documented dataset download/source.
- Correct and standardize dataset loading and preprocessing in the notebook and script.
- Save the fitted preprocessing-and-model pipeline for reuse with new student records.
- Add a prediction interface that validates user input.
- Report the final test and cross-validation metrics in this README after confirming the latest run outputs.
