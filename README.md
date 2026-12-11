# Diabetes Data Analysis

A classroom data-analysis and machine-learning project using the Diabetes Health Indicators dataset (BRFSS 2015).

## Project overview

This project explores 253,680 survey records and 22 columns, performs descriptive analysis and visualizations, studies correlations, and trains a Decision Tree classifier to predict the dataset's diabetes indicator.

## Files

- `diabetes.csv` — dataset used by the notebook.
- `Diabetes_Data_Analysis.ipynb` — complete step-by-step analysis with code and executed outputs.
- `diabetes_analysis.py` — a compact Python script for running a basic version of the analysis.
- `Diabetes_Project_Report.pdf` — summary report with model metrics and conclusions.

## Run the notebook

1. Install Python 3.
2. Install the required libraries:

   ```bash
   pip install pandas numpy matplotlib scikit-learn jupyter
   ```

3. Keep `diabetes.csv` in the same folder as `Diabetes_Data_Analysis.ipynb`.
4. Start Jupyter:

   ```bash
   jupyter notebook
   ```

5. Open `Diabetes_Data_Analysis.ipynb` and run the cells from top to bottom.

## Method

- Inspect the dataset and check missing and duplicate records.
- Explore Age, BMI, HighBP, HighChol, and PhysActivity.
- Create a bar chart, histogram, box plot, and correlation heatmap.
- Split the data into 80% training and 20% testing with stratification.
- Train a Decision Tree classifier (`max_depth=5`, `class_weight="balanced"`).
- Evaluate with Accuracy, Precision, Recall, F1-score, and a confusion matrix.

## Important note

This is an educational machine-learning project. Its predictions are not a medical diagnosis and must not be used for clinical decisions. Correlation and feature importance do not prove causation.
