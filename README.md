# ML Model Comparison: Logistic Regression vs KNN vs Gaussian Naive Bayes

A beginner-friendly classification project comparing Logistic Regression, K-Nearest Neighbors (KNN), and Gaussian Naive Bayes on the Breast Cancer Wisconsin Diagnostic dataset.

**Project type:** Learning project (B.Tech CSE - AI & ML)

## Objective

Compare three classifiers using the same dataset, stratified train/test split, preprocessing approach, and evaluation metrics. The notebook reports:

1. Logistic Regression
2. K-Nearest Neighbors (`k = 5`)
3. Gaussian Naive Bayes

### Key takeaway

- Logistic Regression outperformed KNN and Gaussian Naive Bayes on every metric on this dataset because the classes are close to linearly separable.

## Dataset

The notebook loads the checked-in [`data.csv`](data.csv), a copy of the Breast Cancer Wisconsin Diagnostic dataset.

| Property | Value |
|---|---:|
| Samples | 569 |
| Raw columns | 33 |
| Numeric model features | 30 |
| Target | `diagnosis` (`M` = malignant, `B` = benign) |
| Class distribution | 357 benign (62.7%), 212 malignant (37.3%) |
| Empty column | `Unnamed: 32` (all values missing) |
| Duplicate rows | 0 |

### Preprocessing

- Drops `id`, which is an identifier, and `Unnamed: 32`, which is empty.
- Encodes the target as malignant `M → 1` and benign `B → 0`.
- Uses the 30 numeric measurements as features.
- Splits the data with an 80/20 stratified train/test split and `random_state=42` (455 training rows, 114 test rows).
- Uses `StandardScaler` inside each model's scikit-learn `Pipeline`, so scaling parameters are fitted on training data only.

## Results

The following results are recorded in the notebook's saved outputs. The positive class is malignant (`1`).

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | False negatives | False positives |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9649 | 0.9750 | 0.9286 | 0.9512 | 0.9960 | 3 | 1 |
| KNN (`k=5`) | 0.9561 | 0.9744 | 0.9048 | 0.9383 | 0.9823 | 4 | 1 |
| Gaussian Naive Bayes | 0.9211 | 0.9231 | 0.8571 | 0.8889 | 0.9891 | 6 | 3 |

### Confusion matrices

Rows are actual classes (benign, malignant); columns are predicted classes (benign, malignant).

```text
Logistic Regression       KNN (k=5)             Gaussian Naive Bayes
[[71  1]                   [[71  1]              [[69  3]
 [ 3 39]]                   [ 4 38]]              [ 6 36]]
```

In this test split, Logistic Regression has the highest accuracy, recall, and F1-score of the three. For this medical classification example, recall for the malignant class is particularly important because false negatives represent malignant samples predicted as benign. These are results on a single fixed split, not a clinical performance guarantee.

## Current notebook contents

[`ML_Model_Comparison.ipynb`](ML_Model_Comparison.ipynb) currently covers:

1. Loading and exploring the dataset
2. Checking column types, missing values, target balance, and duplicate rows
3. Dropping the identifier and empty column, then encoding the target
4. Creating a stratified train/test split
5. Fitting Logistic Regression, KNN, and Gaussian Naive Bayes pipelines
6. Reporting accuracy, precision, recall, F1-score, ROC-AUC, and confusion matrices where printed
7. Plotting model accuracies in a bar chart
8. Visualizing the three test-set confusion matrices as side-by-side heatmaps
9. Plotting the three ROC curves with AUC values
10. Summarizing results, limitations, and next steps

### Accuracy comparison chart

The notebook creates this chart in Step 11a and saves it to [`images/accuracy_comparison.png`](images/accuracy_comparison.png).

![Accuracy comparison](images/accuracy_comparison.png)

### Confusion matrix heatmaps

Step 11b plots all three test-set confusion matrices side by side and saves them to [`images/confusion_matrices.png`](images/confusion_matrices.png).

![Confusion matrix heatmaps](images/confusion_matrices.png)

### ROC curves

Step 11c overlays the three models' ROC curves and saves the plot to [`images/roc_curves.png`](images/roc_curves.png).

![ROC curves](images/roc_curves.png)

Step 12 includes a consolidated results table and a final discussion of the model comparison, limitations, and possible improvements. All results were produced using the same stratified 80/20 split and saved inside the notebook.

## Run the project

### Requirements

- Python 3.9+
- Jupyter Notebook or JupyterLab
- NumPy
- Pandas
- Matplotlib
- Seaborn
- scikit-learn

Install the libraries from `requirements.txt`:

```bash
python -m pip install -r requirements.txt
```

### Steps

```bash
git clone https://github.com/lalli444/Ml-model-comparison.git
cd Ml-model-comparison
python -m jupyter notebook
```

Open `ML_Model_Comparison.ipynb` and run the cells in order. Keep `data.csv` in the same directory as the notebook. If you restart the kernel, run the cells again from the top.

## Skills practiced

- Exploratory data analysis with Pandas
- Stratified train/test splitting
- Avoiding preprocessing leakage with scikit-learn pipelines
- Training Logistic Regression, KNN, and Gaussian Naive Bayes
- Interpreting classification metrics and confusion matrices

## Possible extensions

- Explore decision-threshold tuning with attention to malignant-class recall.
- Compare K values for KNN.
- Use cross-validation and hyperparameter search for more robust estimates.
- Explore feature selection or PCA.

## Author

**Pranjal Dwivedi**<br>
B.Tech CSE (AI & ML) · Bhopal, India<br>
[GitHub](https://github.com/lalli444) · [LinkedIn](https://www.linkedin.com/in/pranjal-dwivedi-a63b60378) · [LeetCode](https://leetcode.com/u/Pranjaldwivedi11/)
