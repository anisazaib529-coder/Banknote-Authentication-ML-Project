# Banknote Authentication – Machine Learning Project

## Project Overview

This project uses Machine Learning to classify banknote samples into two classes based on four numerical features extracted from images of genuine and forged banknotes.

The project follows a complete Machine Learning workflow, including data loading, preprocessing, exploratory data analysis (EDA), visualization, model training, evaluation, and prediction.

## Dataset Information

- **Dataset:** Banknote Authentication Dataset
- **Source:** UCI Machine Learning Repository
- **Original records:** 1,372
- **Records after removing duplicates:** 1,348
- **Features:** 4
- **Target column:** class

### Dataset Features

| Feature | Description |
|---|---|
| variance | Variance of Wavelet Transformed Image |
| skewness | Skewness of Wavelet Transformed Image |
| curtosis | Curtosis of Wavelet Transformed Image |
| entropy | Entropy of Image |
| class | Target class (0 or 1) |

## Project Structure

```text
Banknote_ML_Project/
│
├── data/
│   ├── banknote+authentication/
│   │   └── data_banknote_authentication.txt
│   ├── cleaned_banknote.csv
│   ├── class_distribution.png
│   ├── feature_histograms.png
│   ├── feature_boxplots.png
│   └── correlation_heatmap.png
│
├── fetch_data.py
├── preprocessing.py
├── visualization.py
├── train_test_split.py
├── model_training.py
├── prediction.py
├── banknote_model.pkl
└── README.md
```

## Data Preprocessing

The following preprocessing steps were performed:

- Loaded the original dataset using Pandas.
- Assigned column names to the dataset.
- Checked for missing values.
- Identified 24 duplicate records.
- Removed duplicate records.
- Saved the cleaned dataset as `cleaned_banknote.csv`.

### Dataset After Cleaning

- Original records: 1,372
- Duplicate records removed: 24
- Final records: 1,348
- Missing values: 0

## Exploratory Data Analysis (EDA)

Four visualizations were created:

1. Class Distribution – Displays the distribution of target classes.
2. Feature Histograms – Shows the distribution of numerical features.
3. Feature Boxplots – Helps inspect feature spread and potential outliers.
4. Correlation Heatmap – Shows relationships between numerical features.

## Train-Test Split

The cleaned dataset was divided into:

- Training data: 80% (1,078 records)
- Testing data: 20% (270 records)
- Random state: 42
- Stratified splitting was used to preserve class proportions.

## Machine Learning Algorithms

Two classification algorithms were trained and evaluated:

1. Logistic Regression
2. Decision Tree Classifier

## Model Evaluation

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix
- Classification Report

### Results

| Metric | Logistic Regression | Decision Tree |
|---|---:|---:|
| Accuracy | 98.52% | 99.63% |
| Precision | 96.83% | 100.00% |
| Recall | 100.00% | 99.18% |
| F1 Score | 98.39% | 99.59% |

### Confusion Matrix – Logistic Regression

```text
[[144   4]
 [  0 122]]
```

### Confusion Matrix – Decision Tree

```text
[[148   0]
 [  1 121]]
```

Based on this test split, the Decision Tree achieved the higher accuracy and F1 score.

## Model Prediction

The trained Decision Tree model was saved using Joblib in:

`banknote_model.pkl`

The `prediction.py` script:

- Loads the saved model.
- Accepts four feature values from the user.
- Creates a DataFrame.
- Predicts the target class.

### Example Input

```text
Variance: 3.62160
Skewness: 8.6661
Curtosis: -2.8073
Entropy: -0.44699
```

### Example Output

```text
Prediction Result:
Predicted Class: 0

Prediction completed successfully!
```

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- VS Code

## How to Run the Project

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Open the project folder

```bash
cd Banknote_ML_Project
```

### 3. Install dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib
```

### 4. Run the scripts

```bash
python fetch_data.py
python preprocessing.py
python visualization.py
python train_test_split.py
python model_training.py
python prediction.py
```

Run the scripts in this order.

## Conclusion

This project demonstrates a complete beginner-level Machine Learning classification workflow. Both Logistic Regression and Decision Tree were successfully trained and evaluated.

The Decision Tree achieved 99.63% accuracy on the selected test set.

**Note:** These results are based on one train-test split and do not guarantee the same performance on unseen real-world data.

## Author

Machine Learning Project – Banknote Authentication

