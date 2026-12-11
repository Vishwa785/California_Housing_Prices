# 🏡 California Housing Price Prediction (Regression Model)

## 📌 1. The "Why" (Business Problem)
Real estate investment firms and online property listing platforms need accurate property valuation mechanisms to price homes dynamically, prevent under-listing, and give buyers transparent market expectations. 
* **The Goal:** Build a supervised machine learning **Regression** model[[2](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQGmGX1PN0OGEDC-_poWIbJ7nHJaKxb36eR__FTPUe8-UeCQYmbpQSUUxFxtNcbo9wBfXizgvBypMFDKEgSSfYpkDX4PX0UMWV-58EbUsn-IQ5wTh_fjwSv_dvOzxRQA3-GhsD1IBPp3KMOr-3k2ezKhh4cV0kwq)] to predict median house values based on geographical block statistics, median income, and house characteristics.
* **Why it matters:** Instead of relying purely on human appraisal heuristics, a data-driven regression model allows stakeholders to instantly estimate property pricing dynamics relative to external economic indicators (like median neighborhood income).

## 📊 2. Dataset Overview
* **Source:** Scikit-Learn's built-in California Housing Dataset (derived from the 1990 U.S. Census).
* **Target Variable (`y`):** `MedHouseVal` — Median house value for districts in California (measured in units of $100,000).
* **Features (`X`):** 
  * `MedInc`: Median income in block group
  * `HouseAge`: Median house age in block group
  * `AveRooms`: Average number of rooms per household
  * `AveBedrms`: Average number of bedrooms per household
  * `Population`: Block group population
  * `AveOccup`: Average house occupancy
  * `Latitude` & `Longitude`: Geographic coordinates

## 🛠️ 3. Methodology & Approach
1. **Exploratory Data Analysis & Validation:** Checked feature distributions and verified dataset integrity (zero missing/null values identified).
2. **Data Splitting:** Partitioned the dataset using an 80/20 train-test split (`random_state=42`) to ensure unbiased evaluation on unseen data[[3](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQEwcSPoNeyrZlMj0CJnw8qq6YyDh_ShxPFjPzbIByzb7G1fukbOzUNWfaaE64l4XLwhwvtG-8G4bfD1GpGtMLnyEo3_WznmVyZD72-diannNqVt6LlxLuVQV3ieoJrA7zygTlWJd-ARcn_xjom7)].
3. **Model Training:** Implemented a **Multiple Linear Regression** algorithm using Python's `scikit-learn` library[[3](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQEwcSPoNeyrZlMj0CJnw8qq6YyDh_ShxPFjPzbIByzb7G1fukbOzUNWfaaE64l4XLwhwvtG-8G4bfD1GpGtMLnyEo3_WznmVyZD72-diannNqVt6LlxLuVQV3ieoJrA7zygTlWJd-ARcn_xjom7)].
4. **Model Evaluation:** Assessed prediction accuracy utilizing **Root Mean Squared Error (RMSE)** and the **Coefficient of Determination ($R^2$ Score)**[[3](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQEwcSPoNeyrZlMj0CJnw8qq6YyDh_ShxPFjPzbIByzb7G1fukbOzUNWfaaE64l4XLwhwvtG-8G4bfD1GpGtMLnyEo3_WznmVyZD72-diannNqVt6LlxLuVQV3ieoJrA7zygTlWJd-ARcn_xjom7)].

## 📈 4. Key Results & Insights
* **Model Performance:** 
  * **$R^2$ Score:** Achieved an $R^2$ of ~0.58, indicating that the linear model explains roughly 58% of the variance in housing prices.
  * **RMSE:** Maintained a low error margin relative to property pricing scales.
* **Top Price Drivers (Feature Coefficients):** 
  * `MedInc` (Median Income) had by far the highest positive coefficient, proving that local neighborhood purchasing power is the strongest indicator of real estate valuation.
  * Geographic features (`Latitude` and `Longitude`) played a vital secondary role, confirming standard real-estate maxims ("location, location, location").

## 📊 Visualizing Model Accuracy
The scatter plot below contrasts actual housing prices against the model's predictions. The red dashed line represents ideal 1:1 parity.

![Actual vs Predicted Regression Results](regression_results.png)

## 💻 7. How to Run Locally
1. Clone the repository:
   ```bash
   git clone https://github.com/your-username/housing-price-regression.git
2. Install dependencies:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn
4. Run the script:
   ```bash
   python regression_model.py   
