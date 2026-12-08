# 🚗 CodeAlpha_CarPricePrediction

**Car Price Prediction with Machine Learning** — CodeAlpha Data Science Internship, Task 3

Regression models that predict the selling price of a used car from its present price, age, kilometres driven, fuel type, transmission and more.

## 📌 Project Overview

The goal of this task is to train a regression model that predicts car prices, with data preprocessing, feature engineering and model evaluation.
Three models are compared (Linear Regression, Random Forest and Gradient Boosting), and each step of the notebook is followed by a written observation.

## 📊 Dataset

`car_data.csv`

- **301 rows and 9 columns**, no missing values
- **Target:** `Selling_Price`
- **Features:** `Present_Price`, `Car_Name`, `Year`, `Driven_kms`, `Fuel_Type`, `Selling_type`, `Transmission`, `Owner`
- The file does not state the price unit. The prices look like **lakh** (1 lakh = 100,000), so charts are labelled "lakh".

## 🧹 Data Cleaning

- Removed **2 duplicated rows** (299 left).
- Cleaned **11 names** that had extra spaces.
- Found that **101 of the 299 rows are motorcycles and scooters** (for example Bajaj, Royal Enfield, Activa), not cars. Their prices are far lower (median about 0.50 against 5.25 for cars), and all of them are sold by an Individual. They were removed, leaving **198 cars**. The rule used is a naming pattern in the file (cars are written in lowercase, motorcycles start with a capital letter), not an official label.
- Checked extreme kilometres with the IQR rule and with kilometres per year of age. Six cars are above the IQR fence (about 101,107 km), but all are consistent with the age of the car, so they were kept.

## 🛠️ Feature Engineering and Encoding

- **`Car_Age`** = newest year in the data (2018) − `Year`.
- `Car_Name` (37 different values) and `Year` were dropped.
- `Fuel_Type`, `Selling_type` and `Transmission` were one-hot encoded (`drop_first=True`).
- Final data: **198 rows, 8 features and the target**.

## 🔍 Key Findings from the Analysis

- The selling price is **right-skewed** (skewness 2.70): most cars sell between about 3.6 and 7.5, with a few expensive cars up to 35.
- **`Present_Price` has by far the strongest link with the selling price (+0.82).** `Car_Age` is next (-0.35), and `Driven_kms` is weak (-0.11).
- Diesel and Automatic cars have higher median prices than Petrol and Manual cars. This may partly reflect the type of car, not the fuel or gearbox alone.
- Only 2 cars use CNG and only 5 are sold by an Individual, so nothing can be concluded about those groups.

## 🤖 Models

Train/test split of 80/20 (158 / 40 cars), and 5-fold cross-validation on all 198 cars.

| Model | Test MAE | Test RMSE | Test R² | Train R² | CV mean R² |
|---|---|---|---|---|---|
| Linear Regression | 1.422 | 2.616 | 0.797 | 0.884 | 0.827 |
| Random Forest | 1.092 | 2.601 | 0.799 | 0.991 | 0.855 |
| Gradient Boosting | 1.133 | 2.724 | 0.780 | 0.997 | **0.886** |

**Gradient Boosting has the best cross-validated score.** The differences between the models are small compared with the spread between the folds, so the ranking is a mild preference, not a proven winner.

## 💡 What the Evaluation Shows

- **One car changes the score.** The test set holds a `land cruiser` sold for 35 (present price 92.6, far above every other car). Linear Regression over-predicts it (about 49), and the two tree models under-predict it (about 20 and 19). Without that car, the test R² rises from about 0.8 to between 0.84 and 0.91, so the headline score says more about this one car than about the typical car.
- **The tree models overfit** (train R² about 0.99 against test R² about 0.78 to 0.80). Limiting their depth makes the gap smaller but does not improve the cross-validation score, so the default settings were kept.
- Linear Regression predicted a **negative price for 1 of the 40** test cars (about -0.17).

## ⚠️ Limitations

- Only **198 cars** are left, and the test set has **40**, so every score has a wide margin of error.
- No hyperparameter tuning was done.
- The motorcycles were removed using a naming pattern, not an official label.
- The data has no horsepower or engine size, so it cannot say how those features affect the price.
- The results show associations, not proven causes.

## 🛠️ Tech Stack

Python · pandas · NumPy · scikit-learn · matplotlib · seaborn · Jupyter Notebook

## ▶️ How to Run

```bash
# 1. Clone the repository
git clone https://github.com/riniramadhannaim99/CodeAlpha_CarPricePrediction.git
cd CodeAlpha_CarPricePrediction

# 2. Install the requirements
pip install numpy pandas matplotlib seaborn scikit-learn jupyter

# 3. Open the notebook (the CSV file must stay in the same folder)
jupyter notebook CarPricePrediction.ipynb
```

## 📁 Repository Structure

```
CodeAlpha_CarPricePrediction/
├── CarPricePrediction.ipynb   # full analysis and models
├── car_data.csv               # dataset
└── README.md
```

## 👤 Author

**Rini Ramadhan Naim**
[LinkedIn](https://www.linkedin.com/in/rini-ramadhan-naim-1b0286429)

Completed as part of the **CodeAlpha Data Science Internship** · #CodeAlpha
