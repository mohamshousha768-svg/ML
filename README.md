# Comparative Analysis of Machine Learning Algorithms for Hotel Booking Cancellation Prediction

## How to Run
1. Clone the repository and open the project folder:
   ```bash
   git clone https://github.com/mohamshousha768-svg/ML.git
   cd ML
   ```
2. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```
3. Open `ML_project.ipynb` in Jupyter and run all cells from top to bottom:
   ```bash
   jupyter notebook ML_project.ipynb
   ```

The dataset `hotel_bookings.csv` is already included in the repository, so there is nothing else to download.

## Project Overview
This project addresses a real-world binary classification problem: predicting whether a hotel booking will be canceled (`is_canceled`: `0` = Not Canceled, `1` = Canceled) using the **Hotel Bookings** dataset (`hotel_bookings.csv`). Multiple machine learning models are trained, tuned, and compared to identify the most effective approach for this task.

## Dataset & Exploratory Data Analysis (EDA)
- **Initial Dataset:** `119,390` records and `32` columns.
- **Exploratory Analysis:** Inspected dataset structure (`info()`), statistical summaries (`describe()`), target class distribution (`is_canceled`), feature distributions via boxplots (such as `lead_time` and `adr`), and numerical relationships via a correlation heatmap.

## Data Preprocessing
- Handled missing values in `agent`, `country`, and `children`, and removed high-missing / post-outcome columns (`company`, `reservation_status`, `reservation_status_date`).
- Filtered invalid records and extreme outliers (`adr`, guest counts, stay duration, `adults`, and `lead_time`), and applied IQR bounds (`0` to `210.0`) on `adr`.
- Removed duplicate rows, leaving **`82,407` records**.
- Grouped rare country categories outside the top 10 into `"other"`, applied one-hot encoding (`pd.get_dummies(..., drop_first=True)`) resulting in **`77` features**, and split the data **`80%` train (`65,925` rows) / `20%` test (`16,482` rows)** with `stratify=y`.

## Models, Optimization & Evaluation
Each model was trained and evaluated independently using:
- **5-Fold Stratified Cross-Validation** (`StratifiedKFold`)
- **Hyperparameter Tuning** (`GridSearchCV`)
- **Train vs. Test Accuracy** comparison to inspect overfitting
- **Confusion Matrix & Classification Report** (`Precision`, `Recall`, `F1-Score`, `Accuracy`)

### Summary of Results

| Model | 5-Fold CV Mean | Train Accuracy | Test Accuracy |
| :--- | :---: | :---: | :---: |
| Logistic Regression (`StandardScaler` + Pipeline) | `0.7905` | `0.7914` | `0.7904` |
| Decision Tree (Tuned: `max_depth=15`, `min_samples_split=20`) | `0.8282` | `0.8610` | `0.8367` |
| Random Forest (Tuned: `max_depth=None`, `n_estimators=100`) | `0.8470` | `0.9972` | `0.8507` |

## Key Findings & Limitations
- **Best Model:** **Random Forest** achieved the highest performance on both cross-validation (`0.8470`) and the test set (`85.07%`), along with the highest `F1-score` (`0.70` for canceled bookings `1` and `0.90` for non-canceled `0`), outperforming Decision Tree (`83.67%`) and Logistic Regression (`79.04%`) due to capturing non-linear patterns in booking behavior.
- **Limitation:** Recall on canceled bookings (`1`) is lower (`0.64` for Random Forest) than on non-canceled bookings (`0.93`), reflecting class imbalance and overlapping patterns between canceled and completed reservations.

## Project Structure
```text
├── hotel_bookings.csv
├── ML_project.ipynb
├── requirements.txt
├── .gitignore
└── README.md
