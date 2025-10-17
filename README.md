# DA5401 – Assignment 6  
## Imputation via Regression

**Student:** Abesech Inbasekar  
**Roll Number:** ME21B003  

---


### Overview
This assignment explores different strategies for handling missing data under the **Missing At Random (MAR)** assumption using the **UCI Credit Card Default** dataset.  
Three imputation techniques and one deletion-based approach are compared in terms of downstream classification performance using Logistic Regression.

---
## Repository Structure
├── Assignment_6.ipynb # Main Jupyter notebook with all code, results, and discussion  
├── README.md # This file – project overview and instructions


---

### Tasks Implemented

#### **Part A – Data Preprocessing and Imputation (20 points)**
1. **Load and Prepare Data:**  
   - Introduced MAR missingness (≈ 8%) in `AGE`, `BILL_AMT1`, and `BILL_AMT2` columns.  
   - Target variable: `default_payment_next_month`.

2. **Imputation Strategies:**  
   - **Dataset A:** *Median Imputation* – baseline robust approach.  
   - **Dataset B:** *Linear Regression Imputation* – predicts one feature (`BILL_AMT1`) using all other **non-missing** features.  
   - **Dataset C:** *Non-Linear Regression Imputation* – uses **KNNRegressor** for the same feature to capture non-linear relationships.  
   - **Dataset D:** *Listwise Deletion* – drops all rows with any missing value.

---

#### **Part B – Model Training and Performance Assessment (10 points)**
1. **Data Split:**  
   - 80 % train / 20 % test (split stratified by target).  
2. **Standardization:**  
   - Applied `StandardScaler` separately to each dataset after splitting.  
3. **Classifier Training:**  
   - `LogisticRegression(max_iter=1000, class_weight='balanced')`  
   - Evaluated with full **Classification Reports** (Accuracy, Precision, Recall, F1).  
4. **Results Summary:**  
   | Model | Method | Accuracy | F1 (class 1) | Weighted F1 |
   |:------|:--------|:----------|:-------------|:-------------|
   | A | Median Imputation | 0.678 | 0.4599 | 0.7020 |
   | B | Linear Regression | 0.679 | 0.4596 | 0.7024 |
   | C | Non-Linear KNN | **0.679 | 0.4602 | 0.7030** |
   | D | Listwise Deletion | 0.676 | 0.4546 | 0.7007 |

---

#### **Part C – Results Comparison and Efficacy Discussion (20 points)**
- Compared the classification metrics across all four models.  
- Discussed **imputation vs deletion** trade-offs and **linear vs non-linear** regression performance.  
- **Key Findings:**
  - Imputation methods outperform listwise deletion by retaining more data.  
  - Non-linear (KNN) imputation gives a slight F1 gain but at higher computational cost.  
  - Median imputation remains a **robust, efficient, and practically sufficient** strategy for MAR data.

---

###  Conceptual Insights
- **MAR Assumption:** Missingness depends on observed features (e.g., `PAY_0`), not on the missing values themselves.  
- **Linear vs Non-Linear Imputation:**  
  Linear methods assume additive relationships; KNN captures local non-linearities.  
- **Deletion vs Imputation:**  
  Deletion reduces data → higher variance; imputation keeps all samples → more stable, slightly biased estimates.

---

###  How to Run

1. Clone the repository  
   ```bash
   git clone https://github.com/<Abesech-Inbasekar>/DA5401_Assignment-6.git

## Dependencies

```bash
python>=3.10
numpy
pandas
matplotlib
scikit-learn
scipy



