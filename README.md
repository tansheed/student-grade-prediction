# Student Grade Prediction

A machine learning project that predicts students' final Portuguese-course grades using demographic, family, social, and school-related attributes. The project explores the dataset, builds regression pipelines, evaluates two models, examines feature importance, and compares different feature sets.

## Project Objective

The goal is to predict a student's final grade (`G3`) from the other available student attributes.

The project deliberately excludes `G1` and `G2` (the first- and second-period grades) from the model inputs. This means the models do not rely on earlier grades when estimating the final grade.

## Dataset

The project uses the **Student Performance** dataset distributed through KaggleHub:

- Kaggle dataset: [`dskagglemt/student-performance-data-set`](https://www.kaggle.com/datasets/dskagglemt/student-performance-data-set)
- Original dataset: [UCI Student Performance](https://archive.ics.uci.edu/dataset/320/student+performance)

### Dataset Selection

The program allows users to choose between two datasets:

| Option | Dataset | Records |
|---|---|---:|
| 0 | Portuguese (`student-por.csv`) | 649 |
| 1 | Maths (`student-mat.csv`) | 395 |

The user selects the dataset at runtime.
The prediction target is `G3`, representing the final course grade.

The notebook also contains a selection option for `student-mat.csv` (Maths), but the recorded outputs and results documented here are from the Portuguese dataset.

## Workflow

### 1. Data loading and inspection

The notebook downloads the dataset with KaggleHub and loads the selected CSV with Pandas, using `sep=";"` because the source CSV is semicolon-delimited.

The data is inspected with `head()`, `info()`, and a missing-value count. The recorded Portuguese dataset contains 649 rows and 33 columns, with no missing values reported.

### 2. Exploratory data analysis

The notebook uses visualizations to inspect the data:

- **Final-grade histogram:** shows the distribution of `G3`, with a KDE curve.
- **Study-time boxplot:** compares final-grade distributions across the four study-time categories.
- **Correlation heatmap:** examines correlations among `studytime`, `absences`, `failures`, `G1`, `G2`, and `G3`.

The heatmap is exploratory: `G1` and `G2` are shown for analysis, but are excluded from the prediction features.

### 3. Target and feature selection

- Target (`y`): `G3`
- Inputs (`X`): all columns except `G1`, `G2`, and `G3`
- Input shape: **(649, 30)**

The 30 input features are divided by data type:

**13 numerical features**

`age`, `Medu`, `Fedu`, `traveltime`, `studytime`, `failures`, `famrel`, `freetime`, `goout`, `Dalc`, `Walc`, `health`, `absences`

**17 categorical features**

`school`, `sex`, `address`, `famsize`, `Pstatus`, `Mjob`, `Fjob`, `reason`, `guardian`, `schoolsup`, `famsup`, `paid`, `activities`, `nursery`, `higher`, `internet`, `romantic`

### 4. Train/test split

The dataset is split into training and testing subsets:

- Test size: **20%**
- Random state: **42**
- Training features: **519 × 30**
- Testing features: **130 × 30**
- Training targets: **519**
- Testing targets: **130**

### 5. Preprocessing pipeline

A Scikit-learn `ColumnTransformer` combines separate preprocessing pipelines for numerical and categorical columns.

| Feature type | Processing |
|---|---|
| Numerical | Median imputation, followed by `StandardScaler` |
| Categorical | Most-frequent imputation, followed by `OneHotEncoder(handle_unknown="ignore")` |

The preprocessing is placed inside each model's Scikit-learn `Pipeline`. This ensures that preprocessing is fitted on the training data during model fitting and applied consistently to test data.

### 6. Regression models

Two regression models are trained and evaluated on the same test split.

**Linear Regression**

Used as a baseline regression model.

**Random Forest Regressor**

The main Random Forest model uses:

| Parameter | Value |
|---|---:|
| `n_estimators` | 200 |
| `max_depth` | 10 |
| `min_samples_leaf` | 3 |
| `random_state` | 42 |

Both models use the preprocessing pipeline described above.

### 7. Test-set evaluation

The models are evaluated using Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and the coefficient of determination (R²).

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 2.156 | 2.862 | 0.160 |
| Random Forest | **2.033** | **2.770** | **0.213** |

The Random Forest model performs better on this test split across all three reported metrics. Its MAE of 2.033 means that its predictions differ from the actual grades by about 2.03 grade points on average.

### 8. Prediction visualization

The notebook plots actual test grades against Random Forest predictions. A dashed diagonal line represents perfect predictions; points closer to this line indicate smaller prediction errors.

### 9. Random Forest feature importance

The fitted Random Forest model's feature importances are extracted after preprocessing. The ten highest-importance transformed features are:

| Feature | Importance |
|---|---:|
| `num__failures` | 0.264591 |
| `num__absences` | 0.073503 |
| `num__Fedu` | 0.045286 |
| `num__Dalc` | 0.041732 |
| `num__Walc` | 0.034291 |
| `num__health` | 0.033819 |
| `num__Medu` | 0.032350 |
| `num__studytime` | 0.031091 |
| `cat__school_GP` | 0.029609 |
| `cat__school_MS` | 0.029060 |

`failures` has the highest feature importance in this fitted Random Forest model. Feature importance indicates how the model uses features for prediction; it does not establish that a feature causes a change in grades.

### 10. Five-fold cross-validation

The main Random Forest pipeline is evaluated with shuffled 5-fold cross-validation on the training set, using `KFold(n_splits=5, shuffle=True, random_state=42)`.

| Metric | Mean |
|---|---:|
| MAE | 1.974 |
| RMSE | 2.673 |
| R² | 0.297 |

The scoring uses negative MAE and negative RMSE because of Scikit-learn's scoring convention; the notebook negates these values when reporting the results.

### 11. Feature-set comparison

The notebook also compares three feature sets using Random Forest models:

- **Model A — Baseline:** all 30 input features.
- **Model B — Reduced:** 24 features, removing `freetime`, `goout`, `Medu`, `Fedu`, `Walc`, and `higher`.
- **Model C — Minimal:** four features: `failures`, `absences`, `age`, and `studytime`.

The test-set comparison is:

| Feature set | Number of features | MAE | RMSE | R² |
|---|---:|---:|---:|---:|
| Model A — Baseline | 30 | 2.045 | 2.817 | 0.186 |
| Model B — Reduced | 24 | 2.060 | 2.761 | 0.218 |
| Model C — Minimal | 4 | 2.251 | 3.055 | 0.043 |

The notebook then performs 5-fold cross-validation for the Baseline and Reduced feature sets:

| Feature set | MAE (mean) | MAE (std) | RMSE (mean) | RMSE (std) | R² (mean) |
|---|---:|---:|---:|---:|---:|
| Model A — Baseline | 2.010 | 0.095 | 2.719 | 0.300 | 0.272 |
| Model B — Reduced | 2.068 | 0.098 | 2.791 | 0.314 | 0.232 |

The reduced feature set uses fewer inputs, but its reported MAE, RMSE, and R² are slightly worse than the baseline in cross-validation. The minimal feature set has the weakest test-set performance among the three.

**Implementation detail:** The feature-set comparison cells instantiate Random Forest models with `n_estimators=200` and `random_state=42`; they do not set `max_depth=10` or `min_samples_leaf=3`. The main model and its initial cross-validation use the fully specified configuration in the model section above. The feature-set comparison results should therefore be understood as a separate experiment, not as a direct re-evaluation of an identical model configuration.

## Evaluation Metrics

- **MAE (Mean Absolute Error):** average absolute difference between predicted and actual grades. Lower is better.
- **RMSE (Root Mean Squared Error):** square root of the average squared prediction error; larger errors receive more weight. Lower is better.
- **R²:** measures the proportion of target variance explained by the model relative to a mean-prediction baseline. Higher is better; it can be negative on some datasets.

## Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- KaggleHub
- Jupyter Notebook / Google Colab

## Repository Contents

```text
student-grade-prediction/
├── ML_project.ipynb
├── ml_project.py
└── .gitignore
```

- `ML_project.ipynb` — notebook containing data inspection, exploratory analysis, preprocessing, model training, evaluation, and feature-set experiments.
- `ml_project.py` — Python script version of the project.
- `.gitignore` — Git ignore configuration.

## Running the Project

### 1. Clone the repository

```bash
git clone https://github.com/tansheed/student-grade-prediction.git
cd student-grade-prediction
```

### 2. Install dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn kagglehub
```

### 3. Run the notebook

Open `ML_project.ipynb` in Google Colab or Jupyter Notebook. The notebook downloads the dataset through KaggleHub and prompts you to select:

- `0` — Portuguese dataset (`student-por.csv`)
- `1` — Maths dataset (`student-mat.csv`)

The results in this README correspond to selecting `0` (Portuguese).

Alternatively, run the Python script:

```bash
python ml_project.py
```

## Limitations

- The reported metrics describe this dataset and split; they do not guarantee performance on students from other schools or populations.
- The test-set R² values are relatively modest, so the models explain only a limited share of variation in final grades.
- The models identify statistical patterns and associations, not causal relationships.
- The reported feature importances are specific to the fitted Random Forest model and should not be interpreted as causal effects.
- The feature-set comparison uses a different Random Forest configuration from the main model, as noted above.
- This repository is a machine learning analysis project; it does not currently include a deployed prediction application.

## Possible Future Improvements

- Add a `requirements.txt` file with pinned dependency versions.
- Save the fitted preprocessing and model pipeline for predictions on new records.
- Add a small prediction interface with input validation.
- Evaluate model performance on additional splits or external data.
- Investigate model errors, especially for very low and very high final grades.
