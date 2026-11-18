# Health Insurance Cost Drivers Analysis

What drives annual medical charges, and can we flag likely high-cost members early?

**Data:** Kaggle "Medical Cost Personal Datasets" (`insurance.csv`), 1,338 members with age, sex, BMI, children, smoker status, region, and annual charges.

**Run:**
1. Download `insurance.csv` from [Kaggle: Medical Cost Personal Datasets](https://www.kaggle.com/datasets/mirichoi0218/insurance) and place it in this folder.
2. `pip install -r requirements.txt`
3. `python analysis.py` (prints the results and writes `results.json`).

## Key findings
- **Data quality:** no missing values; 1 duplicate row removed (1,337 members analyzed).
- **Smoking is the biggest cost driver:** smokers are 20.5% of members but 49.5% of total charges. Average charge is $32,050 for smokers vs. $8,441 for non-smokers (3.8x, Welch t-test p < 0.001).
- **Smoking plus obesity compounds cost:** smokers with BMI 30+ average $41,558, 1.95x smokers with BMI under 30 ($21,363).
- **Age:** among non-smokers, charges rise about $267 per year of age.
- **Model:** Random Forest beat Linear Regression and Gradient Boosting (5-fold CV R² 0.85 vs. 0.74 linear). On a 20% holdout: R² 0.90, mean absolute error $2,456 vs. $9,294 for a median baseline (74% lower).
- **Drivers:** smoking, BMI, and age account for 99% of model feature importance (permutation importance).
- **High-cost members:** the top 20% of members (charges of $20,269+) drive 51.7% of all charges. Flagging the 20% of members the model scores highest catches 83% of high-cost members with 91% precision (AUC 0.94).

## Why it matters for a health plan
Targeting smoking-cessation and weight-management programs at the small group of high-risk members could address about half of total plan spend.
