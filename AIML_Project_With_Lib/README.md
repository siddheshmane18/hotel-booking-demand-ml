# Hotel Booking Demand Machine Learning System

**AIML Practical Examination Comprehensive Project**  
| Candidate | Roll Number | PRN |
| :--- | :--- | :--- |
| Vaishnav Tarde | `` | `2024010401` |
| Siddhesh Mane | `46` | `202401040187` |
| Vedant Patil | `` | `2024010402` |

- **Course:** Artificial Intelligence & Machine Learning Practical Exam  
- **Dataset Citation:** Antonio, N., de Almeida, A., and Nunes, L. (2019). *Hotel booking demand datasets*. Data in Brief, 22, 41–49. DOI: [10.1016/j.dib.2018.11.126](https://doi.org/10.1016/j.dib.2018.11.126).  
- **Dataset SHA-256 Fingerprint:** `7c2ae42a7353905ea136e5c2287f17c92c5435826598bfbb8491c6f0c7b1fc06`

---

## Quick Start: Exact Setup, Training & Launch Commands

### 1. Install Dependencies
```bash
# Python backend & ML dependencies
pip install -r requirements.txt

# React Vite frontend dependencies
cd frontend
npm install
npm run build
cd ..
```

### 2. Run Data Pipeline, Model Training & Evaluation
```bash
# Trains all 10 models, generates splits, EDA plots, metrics.json and chart_data.json
python src/train_all.py
```

### 3. Run Automated Verification Suite
```bash
python tests/test_verification.py
```

### 4. Launch Application (FastAPI + React Dashboard)
```bash
# Starts FastAPI server on http://localhost:8000
# Serves both backend REST APIs (/api/*) and the React SPA on /
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```
Open **[http://localhost:8000](http://localhost:8000)** in your browser to view the interactive dashboard.

*(Alternative Dev Server: Run `npm run dev` inside `frontend/` to launch Vite dev server at `http://localhost:5173` with automatic API proxy).*

### 5. Generate Exam PDF Report & Walkthrough Notebook
```bash
python report/generate_pdf_report.py
python notebooks/generate_notebook.py
```

---

## Project Architecture & Directory Structure

```
AIML_Project/
├── data/
│   └── hotel_bookings.csv             # Raw dataset (119,390 records)
├── artifacts/
│   ├── splits.json                    # Seed 42 80/20 holdouts & 5 CV folds
│   ├── metrics.json                   # Verified master metrics across all 10 models
│   ├── chart_data.json                # ROC, PR curves, actual vs predicted, K-means curves
│   ├── eda_stats.json                 # Training summary statistics & observations
│   ├── eda_plots/                     # 5 EDA visualizations + 2D PCA segment plot
│   └── models/                        # Serialized scikit-learn pipelines (.joblib)
├── src/
│   ├── config.py                      # Constants, allowlists, paths, seed
│   ├── data_loader.py                 # Schema validation, hashing, splits generator
│   ├── features.py                    # Reusable feature engineering (train + inference)
│   ├── pipeline.py                    # Scikit-learn preprocessor constructors
│   ├── eda.py                         # EDA generator (plots & descriptive stats)
│   ├── train_adr.py                   # Room rate regression trainer (3 models + baseline)
│   ├── train_cancellation.py          # Cancellation classifier trainer (6 models + baseline)
│   ├── train_clustering.py            # K-Means customer segmentation (k=2..8)
│   └── train_all.py                   # Master orchestration script
├── backend/
│   ├── main.py                        # FastAPI application with lifespan model loading
│   └── schemas.py                     # Strict Pydantic input/output schemas & validations
├── frontend/                          # React 19 + TypeScript + Vite + Recharts dashboard
│   ├── src/
│   │   ├── components/                # 4 screen components + Navbar + SharedBookingForm
│   │   ├── types.ts                   # TypeScript interfaces
│   │   └── App.tsx                    # Main interactive application shell
│   └── dist/                          # Production build bundled directly with FastAPI
├── notebooks/
│   ├── hotel_booking_demand_walkthrough.ipynb # Executable Jupyter notebook
│   └── generate_notebook.py
├── report/
│   ├── generate_pdf_report.py         # ReportLab PDF report generator
│   └── hotel_booking_demand_report.pdf# Formatted submission report with exam fields
├── tests/
│   └── test_verification.py           # Automated test suite
├── submission_package/                # Complete package ready for Moodle / Google Drive
├── viva_presentation.md               # Viva Voce defense slides & questions
├── requirements.txt
└── README.md
```

---

## All 10 Algorithms Benchmark Summary

### Task 1: Room Rate (ADR) Regression (Target: `adr`)
- **Median Baseline:** Predicts training median `$94.00`.
- **Selection Metric:** 5-Fold Cross-Validation MAE.

| Algorithm | Features Used | Tuning Grid | CV MAE ($) | Holdout MAE ($) | Holdout RMSE ($) | Holdout R² | Latency |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Median Baseline** | None | None | $35.81 ± 0.22 | $35.81 | $52.79 | -0.0224 | 0.8 ms |
| **Simple Linear Regression** | `lead_time` only | None (Closed-form OLS) | $36.25 ± 0.23 | $36.25 | $52.07 | 0.0052 | 6.1 ms |
| **Multiple Linear Regression** | All allowlisted features | None (Closed-form OLS) | $23.53 ± 0.21 | $23.53 | $35.38 | 0.5413 | 11.0 ms |
| **Polynomial Regression (Deg 3)**| Poly continuous + One-hot | Degree ∈ {2, 3} | **$22.08 ± 0.20** | **$22.08** | **$34.19** | **0.5716** | 10.7 ms |

*Why Simple & Multiple Linear have no tuning grid:*  
Ordinary Least Squares has an exact analytical solution $\beta = (X^T X)^{-1} X^T y$. Without complexity penalty terms ($\lambda$ or $C$), the objective function contains no tunable hyperparameters.

---

### Task 2: Cancellation Risk Classification (Target: `is_canceled`)
- **Baseline:** Majority Class Classifier (`predict 0`).
- **Selection Metric:** Mean 5-Fold Cross-Validation Average Precision (PR-AUC) on training set.

| Classifier | Chosen Hyperparameters | Mean CV PR-AUC | Holdout Acc | Precision (Canceled) | Recall (Canceled) | F1 Score | ROC-AUC | Holdout PR-AUC | Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Majority Baseline** | `strategy='most_frequent'` | 0.3704 | 62.96% | 0.0% | 0.0% | 0.0000 | 0.5000 | 0.3704 | 0.6 ms |
| **Logistic Regression** | `C=1.0` | 0.6088 | 68.66% | 61.2% | 40.5% | 0.4870 | 0.7161 | 0.6088 | 11.7 ms |
| **K-Nearest Neighbors** | `n_neighbors=21, weights='distance'` | 0.7656 | 76.48% | 71.9% | 60.1% | 0.6548 | 0.8171 | 0.7656 | 13.8 ms |
| **Gaussian Naive Bayes** | `var_smoothing=0.1` | 0.5843 | 60.58% | 48.7% | 75.3% | 0.5919 | 0.6962 | 0.5843 | 9.0 ms |
| **Decision Tree** | `max_depth=12, min_samples_leaf=20` | 0.7485 | 74.78% | 68.4% | 59.8% | 0.6382 | 0.8069 | 0.7485 | 8.9 ms |
| **Random Forest** | `trees=100, depth=16, leaf=10` | **0.7688** | **76.03%** | **74.1%** | **54.5%** | **0.6284** | **0.8203** | **0.7688** | 32.2 ms |
| **Linear SVM** | `C=0.1, dual='auto'` | 0.6078 | 68.66% | 61.2% | 40.5% | 0.4870 | 0.7161 | 0.6078 | 9.8 ms |

*Gaussian Naive Bayes Limitation:* GNB assumes features follow continuous normal bell curves $P(x_i|y) \sim \mathcal{N}(\mu, \sigma^2)$. Applying Gaussian likelihoods to binary indicators (`has_children`) and one-hot flags violates Bernoulli distribution physics. Variance smoothing avoids division-by-zero, but leaves posterior probabilities uncalibrated.

---

### Task 3: Unsupervised Booking Segmentation (K-Means)
- Features: `lead_time`, `total_nights`, `weekend_share`, `party_size` (median-imputed & standard-scaled within fold).
- Tested $k \in [2..8]$ on fixed sample $N = 5,000$.
- Selected **$k = 4$** (Silhouette: `0.3185`, Davies–Bouldin: `1.1685`).

| Cluster ID | Actionable Hospitality Segment Name | Volume Share | Median Lead Time | Median Total Nights | Median Weekend Share | Median Party Size |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **0** | **Advance Long-Lead Planners** | 24.3% | 206 days | 3 nights | 33.3% | 2 guests |
| **1** | **Short-Lead Transient Corporate** | 43.6% | 26 days | 2 nights | 0.0% | 2 guests |
| **2** | **Family & Group Travelers** | 8.8% | 68 days | 3 nights | 33.3% | 3 guests |
| **3** | **Weekend Leisure Getaways** | 23.3% | 47 days | 3 nights | 66.7% | 2 guests |

---

## Production & Responsible AI Notes

1. **KNN Production Scaling Considerations:**  
   Brute-force KNN computes $O(N \cdot d)$ distances per query (~13.8 ms). In high-throughput reservation backends with millions of records, querying unindexed vectors creates memory and latency bottlenecks. Production deployments should index vectors with Approximate Nearest Neighbors (ANN) frameworks (e.g., HNSW or FAISS) or pre-filter candidates by hotel and cluster.

2. **Responsible Use of Cancellation Risk Estimates:**  
   Cancellation probabilities must be used for proactive customer care (e.g. sending courtesy check-in reminders, flexible date modification offers, or complimentary room upgrades) rather than discriminatory overbooking or punitive automatic cancellation without traveler consent.

3. **Model Versioning & Reproducibility:**  
   All split definitions (`splits.json`) use seed `42` with stable integer row IDs. Preprocessors and estimators are packaged into scikit-learn `Pipeline` objects to guarantee zero train/test data leakage.
