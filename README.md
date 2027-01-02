# Medical Insurance Cost Predictor

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-3.x-189AB4)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Pipeline-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-Data-150458?logo=pandas&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-3.x-0194E2?logo=mlflow&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![Uvicorn](https://img.shields.io/badge/Uvicorn-ASGI-499848)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib%20%26%20Seaborn-EDA-11557C)

## About

Estimating annual individual medical insurance charges from basic demographic and lifestyle information helps students, analysts, and policyholders understand how factors such as smoking status, BMI, age, dependents, sex, and region relate to billed healthcare costs. This project explores a U.S. medical insurance dataset, compares linear and tree-based regression models in MLflow, and serves the winning pipeline through a lightweight local FastAPI web form.

### How to use it

- **Explore & train:** Open `eda_and_modeling.ipynb` and run all cells to inspect the dataset, train baseline models (`LinearRegression`, `RandomForestRegressor`) alongside 5 `XGBRegressor` configurations, log metrics and pipelines to MLflow, and save the best model URI to `best_model.txt`.
- **Compare runs:** Start `mlflow ui` and open `http://127.0.0.1:5000` to inspect the `xgboost-exercise` experiment, compare RMSE/MAE/R² across runs, and browse logged model artifacts.
- **Predict live:** Start the FastAPI server, open `http://127.0.0.1:8000`, enter profile values in the generated form, and submit to view the predicted annual medical cost.

## Installation

1. **Clone the repository and switch to the `simply` branch:**

   ```bash
   git clone https://github.com/Drewron0/alp-ml.git
   cd alp-ml
   git checkout simply
   ```

2. **Create and activate a Python 3.12 virtual environment:**

   ```bash
   # Git Bash (Windows)
   py -3.12 -m venv .venv
   source .venv/Scripts/activate
   ```

   - **PowerShell:** `.\.venv\Scripts\Activate.ps1`
   - **macOS / Linux:** `source .venv/bin/activate`

3. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

4. **Run the notebook to train models and select the winner:**

   Open `eda_and_modeling.ipynb` in VS Code or Jupyter, select the `.venv` Python 3.12 kernel, and click **Run All**. This populates `mlflow.db`, `mlruns/`, and `best_model.txt`.

5. **Inspect experiments in MLflow UI** *(terminal 1, with `.venv` active)*:

   ```bash
   mlflow ui
   ```

   Open `http://127.0.0.1:5000`.

6. **Start the prediction server** *(terminal 2, with `.venv` active)*:

   ```bash
   uvicorn app:app --reload
   ```

   Open `http://127.0.0.1:8000` (API docs are available at `http://127.0.0.1:8000/docs`).

## Architecture

The project uses a flat, end-to-end workflow where a Jupyter notebook tracks and exports the best scikit-learn pipeline via MLflow, and a thin FastAPI server loads that model to serve real-time predictions to a plain HTML form.

```text
alp-ml/
├── data/
│   └── dataset.csv            # Source medical insurance dataset (1,338 rows × 7 columns)
├── eda_and_modeling.ipynb   # EDA, model comparison, MLflow logging, and evaluation plots
├── app.py                   # FastAPI server serving the UI, schema, and /predict endpoint
├── index.html               # Minimal HTML form and live prediction display
├── requirements.txt         # Python dependencies
├── mlflow.db                # Generated MLflow SQLite tracking database (gitignored)
├── mlruns/                  # Generated MLflow model artifacts (gitignored)
└── best_model.txt           # Generated URI pointing app.py to the best MLflow run (gitignored)
```
