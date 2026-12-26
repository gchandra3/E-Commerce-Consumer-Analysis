# E-Commerce Consumer Behaviour Analysis

A capstone data science project for **DSC2001 — Python for Data Science**, analyzing consumer purchasing patterns from a 900+ row ecommerce dataset and building predictive models.

## Dataset

**Ecommerce_Consumer_Behavior_Analysis_Data.csv** — 902 rows × 27 features including demographics (age, gender, income, education), purchase details (category, amount, channel, time), satisfaction scores, ad engagement, and loyalty indicators.

## Project Workflow

### 1. Data Cleaning & Preprocessing
- Removed 2 duplicate rows and 5 rows with critical missing values (Age, Income, Purchase Amount)
- Converted `Purchase_Amount` from currency strings (`$333.80`) to float
- Corrected typos in categorical columns (`Purchase_Category`, `Discount_Used`)
- Imputed ~25% missing values in `Social_Media_Influence` and `Engagement_with_Ads` under the MCAR assumption
- Removed IQR outliers from `Purchase_Amount` and `Time_to_Decision`
- Consolidated 8 gender values into 4 standard categories

### 2. Exploratory Data Analysis
- Distribution visualizations for all numeric and categorical variables
- Correlation matrix analysis (all correlations between -0.09 and +0.09)
- Chi-square tests for categorical associations
- One-way ANOVA for categorical-numeric relationships
- 7/14/30-day rolling window analysis on purchase metrics
- ROAS, adstock, and saturation modeling (marketing mix modeling concepts)

### 3. Machine Learning
Models trained with **5-fold cross-validation** and **GridSearchCV** hyperparameter tuning:

| Model | Target | Technique |
|-------|--------|------------|
| Logistic Regression | Discount Used, Churn Risk, Shipping Priority | Classification with class weighting |
| K-Nearest Neighbors | Discount Used, Loyalty Program Membership | Classification (k=5) |
| Random Forest Regressor | Purchase Amount | Regression (100 trees) |

**Preprocessing pipeline:** `ColumnTransformer` with `OneHotEncoder` (nominal features) + `StandardScaler` (numeric features)

### 4. Key Findings
- Dataset exhibits **uniform distributions** with no meaningful correlations — strongly suggests synthetic generation
- All models performed at or below majority-class baseline (~52% accuracy)
- PCA required many components to reach 90% variance, confirming lack of latent structure
- No trend, seasonality, or ad-driven purchase behaviour detected

### 5. Methodological Highlights
- Prevented **data leakage** by excluding target-derived features (e.g., removed satisfaction scores from churn model features)
- Applied formal statistical testing (chi-square, ANOVA) alongside visual EDA
- Evaluated all models on both internal hold-out and external test set
- Documented limitations and actionable recommendations for production data collection

## Technologies

`Python` · `Pandas` · `NumPy` · `Scikit-learn` · `Matplotlib` · `Seaborn` · `Jupyter Notebook`

## Files

- `59825342.ipynb` — Full analysis notebook (cleaning → EDA → modeling → conclusions)
- `Ecommerce_Consumer_Behavior.csv` — Main dataset (893 rows after cleaning)
- `test.csv` — External test set for model evaluation

## Author

Glenn Jefferson Chandra  
DSC2001 — Python for Data Science
