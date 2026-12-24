# Ethical Customer Churn Prediction Platform

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Vercel-000000?logo=vercel&logoColor=white)](https://ethical-churn-platform.vercel.app)
[![CI Pipeline](https://github.com/adeeshachathurmina-ux/ethical-churn-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/adeeshachathurmina-ux/ethical-churn-platform/actions/workflows/ci.yml)
[![CD Pipeline](https://github.com/adeeshachathurmina-ux/ethical-churn-platform/actions/workflows/cd.yml/badge.svg)](https://github.com/adeeshachathurmina-ux/ethical-churn-platform/actions/workflows/cd.yml)

> **Live Web App:** https://ethical-churn-platform.vercel.app  
> **Demo Login:** `analyst` / `nsbm2026` *(or click **Fill Demo Analyst** on the login page)*

An end-to-end, ethical Data Science web application built with **React (Vite)**, **FastAPI**, **Scikit-learn**, and **SQLite**.  
Designed as a Year 2 portfolio project for **NSBM Green University — BSc (Honours) in Data Science**, combining Statistical Analysis, Privacy-by-Design, Explainable AI, Algorithmic Fairness Auditing, REST APIs, and Automated CI/CD.

---

## System Architecture

```mermaid
flowchart LR
    UI["React (Vite) Dashboard\nOverview · Predictor · Ethics Audit"] <-->|"REST API (JSON + Bearer Auth)"| API["FastAPI Backend\nPydantic Validation · CORS"]
    API --> ML["Scikit-learn Pipeline\nRandom Forest + Log-Odds Explainer"]
    API --> ETH["Ethical AI Module\nFairness Audit · PII Masking"]
    API --> DB[("SQLite Database\nusers · customers · prediction_logs")]
    GH["GitHub Actions CI/CD\npytest · ESLint · Vite Build · Deploy Hooks"] -.-> UI
    GH -.-> API
```

---

## NSBM Curriculum Modules Applied (Year 1 & Year 2)

| NSBM Module | How It Is Applied in This Project |
| :--- | :--- |
| **Introduction to Data Science** | End-to-end data cleaning (fixing 11 blank `TotalCharges` records), EDA, stratified 80/20 splitting, class imbalance handling (`class_weight="balanced"`). |
| **Data Science in Python** | `Pandas`, `NumPy`, `Matplotlib`, `Seaborn`, and `Scikit-learn` (`ColumnTransformer`, `Pipeline`, `LogisticRegression`, `RandomForestClassifier`, `Joblib`). |
| **Statistics for Data Science** | Chi-Square Tests of Independence (`Contract` vs `Churn`, demographic parity tests), Welch's two-sample t-test (`MonthlyCharges`), ROC-AUC & log-odds attribution. |
| **Ethics in Data Science** | Irreversible `SHA-256` customer ID anonymization, UI PII masking (`75******EG`), `gender` & `SeniorCitizen` Fairness Audit, and the **Fairness Through Unawareness** experiment. |
| **Database Management Systems** | Normalized 3-table `SQLite` schema (`users`, `customers`, `prediction_logs`) with PK/FK, `CHECK` constraints, SQL indexes, `GROUP BY` KPIs, and parameterized queries. |
| **Fundamentals of Data Communication & Security** | Salted `PBKDF2-HMAC-SHA256` password hashing, constant-time `HMAC-SHA256` signed Bearer session tokens, CORS protection, and SQL Injection prevention. |
| **Development of Enterprise Applications I & IT Solutions Architecture** | Multi-tier REST API architecture (`FastAPI` + `Pydantic`), Swagger OpenAPI docs (`/docs`), startup lifecycle caching, and clean backend/frontend separation. |
| **Web Development & Human-Computer Interaction (HCI)** | Clean, accessible `React 19` (`Vite`) dashboard with visual risk gauge, color-coded semantic badges, preset test scenarios, and non-technical retention guidance. |
| **Introduction to Software Engineering** | GitHub Flow (feature branches + Pull Requests + merges), 14 automated `pytest` unit/integration tests, ESLint, and GitHub Actions CI/CD pipelines. |

---

## Key Data Science & Ethical AI Findings

**Dataset:** IBM Telco Customer Churn (`7,043` customers, `21` features — `73.46%` retained vs `26.54%` churned).

### 1. Statistical Hypothesis Tests (`alpha = 0.05`)
* **Contract Type vs Churn (Chi-Square):** Month-to-month customers churn at **42.71%**, One-year at **11.27%**, and Two-year at **2.83%** (`Chi2 = 1184.60`, `p = 5.86e-258` — statistically significant).
* **Monthly Charges (Welch's t-test):** Churned customers pay significantly more (**$74.44/mo**) than retained customers (**$61.27/mo**, `t = 18.41`, `p = 8.59e-73`).

### 2. ML Model Comparison (20% Stratified Test Set — `1,409` rows)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Logistic Regression` (Explainer) | 73.74% | 50.34% | **79.14%** | 61.54% | 0.8385 |
| **`Random Forest` (Selected Best)** | **75.09%** | **52.05%** | 78.07% | **62.46%** | **0.8408** |

### 3. Algorithmic Fairness Audit & Unawareness Experiment
* **`gender` (`Fair`):** Female predicted churn `40.17%` vs Male `39.47%` — **Demographic Parity Gap = `0.70%`**, `Chi2 p = 0.8304`.
* **`SeniorCitizen` (`Bias Alert`):** Non-Senior `35.13%` (FPR `23.27%`) vs Senior Citizen `64.86%` (FPR `45.97%`) — **Demographic Parity Gap = `29.73%`**, **FPR Gap = `22.70%`**.
* **Fairness Through Unawareness Trap:** Removing `gender` and `SeniorCitizen` columns before training still leaves a **30.22%** Senior parity gap (vs **29.73%** full model) due to correlated proxy features (`Contract`, `MonthlyCharges`, `Dependents`). Therefore, predictions are governed strictly for **supportive retention offers**, never punitive actions.

### EDA Visuals
| Churn Distribution | Churn by Contract | Monthly Charges vs Churn |
| :---: | :---: | :---: |
| ![Churn Distribution](backend/notebooks/charts/01_churn_distribution.png) | ![Churn by Contract](backend/notebooks/charts/02_churn_by_contract.png) | ![Monthly Charges vs Churn](backend/notebooks/charts/03_monthly_charges_vs_churn.png) |

---

## Project Structure

```text
ethical-churn-platform/
├── .github/workflows/
│   ├── ci.yml                   # Automated PR checks (pytest + ESLint + Vite build)
│   └── cd.yml                   # Main-branch release packaging & cloud deploy hooks
├── backend/
│   ├── data/telco_churn.csv     # IBM Telco Customer Churn dataset (7,043 rows)
│   ├── notebooks/               # Interactive EDA Jupyter Notebook & saved charts
│   ├── src/
│   │   ├── eda_analysis.py      # Step 1: Data cleaning, EDA & statistical tests
│   │   ├── privacy.py           # Step 2: SHA-256 PII masking & PBKDF2 password hashing
│   │   ├── database.py          # Step 2: SQLite 3-table relational database & SQL KPIs
│   │   ├── train_model.py       # Step 3: ML pipelines, model comparison & explainability
│   │   ├── fairness.py          # Step 3: Demographic fairness audit & unawareness test
│   │   └── auth.py              # Step 4: HMAC-SHA256 signed Bearer token auth
│   ├── tests/                   # 14 automated pytest unit & FastAPI integration tests
│   ├── main.py                  # Step 4: FastAPI REST API server
│   ├── requirements.txt
│   └── .env.example
├── frontend/
│   ├── src/
│   │   ├── api.js               # REST API client connecting React -> FastAPI
│   │   ├── pages/               # LoginPage, OverviewPage, PredictPage, FairnessPage
│   │   ├── App.jsx
│   │   └── App.css
│   ├── vercel.json              # Vercel SPA deployment configuration
│   ├── package.json
│   └── .env.example
├── render.yaml                  # Render Blueprint configuration for FastAPI backend
└── README.md
```

---

## Quick Start (Run Locally)

### Prerequisites
* **Python 3.11+** (tested on Python 3.13)
* **Node.js 20+** and **npm**

### 1. Start the FastAPI Backend (Terminal 1)
```powershell
cd backend
python -m venv venv
.\venv\Scripts\pip.exe install -r requirements.txt
.\venv\Scripts\uvicorn.exe main:app --reload --port 8000
```
* Interactive Swagger UI Docs: `http://127.0.0.1:8000/docs`
* Run automated tests: `.\venv\Scripts\pytest.exe -v`

### 2. Start the React Frontend (Terminal 2)
```powershell
cd frontend
npm install
npm run dev
```
* Open **`http://localhost:5173`** in your browser.
* **Demo Login Credentials:** `analyst` / `nsbm2026` *(or `admin` / `admin2026`)*.

---

## REST API Endpoints

| Method | Endpoint | Auth | Description |
| :--- | :--- | :---: | :--- |
| `GET` | `/api/health` | Public | Health check, DB row count & loaded model name |
| `POST` | `/api/login` | Public | Verify credentials and issue Bearer session token |
| `GET` | `/api/me` | Bearer | Current authenticated user profile |
| `GET` | `/api/dashboard/overview` | Bearer | SQLite KPIs, contract churn rates, model comparison & masked samples |
| `POST` | `/api/predict` | Bearer | Predict churn probability, risk level, Top 3 reasons & log to SQLite |
| `GET` | `/api/predictions/recent` | Bearer | Retrieve recent prediction audit logs from SQLite |
| `GET` | `/api/fairness/audit` | Bearer | Gender/Senior fairness audit, Unawareness test & PII masking preview |

---

## Free Cloud Deployment (No Credit Card Required)

### Option 1: All-in-One on [Vercel](https://vercel.com) *(Recommended — Frontend + FastAPI in 1 Click)*
This repository is configured with **Vercel Services** (Beta on all plans, including Hobby Free) via root `vercel.json`, deploying both the `React` frontend (`/*`) and `FastAPI` backend (`/api/*`) on one single URL with zero CORS setup:
1. Go to **[vercel.com/new](https://vercel.com/new)** and sign in with GitHub (no credit card needed).
2. Import `adeeshachathurmina-ux/ethical-churn-platform` and keep **Root Directory** at the repository root (`.`).
3. Click **Deploy** — Vercel automatically builds `frontend/` and `backend/` together and redeploys on every merge to `main`!
*(Note: On Vercel Serverless, SQLite runs in `/tmp` for fast demo execution; prediction logs reset on cold starts.)*

### Option 2: Separate Hosts (Render Web Service + Vercel)
1. **Backend on [Render](https://render.com):** Create a **New Web Service** (Root Directory: `backend`, Build: `pip install -r requirements.txt`, Start: `uvicorn main:app --host 0.0.0.0 --port $PORT`).
2. **Frontend on [Vercel](https://vercel.com):** Set Root Directory to `frontend` and add `VITE_API_URL=<your-render-url>`.
