# Machine Learning System for Climate Change Impact Analysis

This repository contains a **GitHub-ready** implementation of the project described in the user's paper:
*Machine Learning System for Climate Change Impact Analysis*.

## Contents
- `src/` : Main source code (data processing, models, training/evaluation)
- `notebooks/` : Example Jupyter notebook walk-through
- `data/` : Placeholder for dataset (add your CSVs here)
- `requirements.txt` : Python dependencies
- `README.md` : This file
- `LICENSE` : MIT License
- `.gitignore` : common ignores

## Quick start (run locally)
1. Clone the repo.
2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate   # Linux / macOS
   venv\Scripts\activate    # Windows
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Run the demo (uses simulated data if you don't provide real CSV):
   ```bash
   python src/main.py --demo
   ```
5. To run with your own CSV, place it in `data/` and run:
   ```bash
   python src/main.py --csv data/your_file.csv
   ```

## Project structure
- `src/main.py` : CLI runner for the pipeline (preprocessing, training, evaluation)
- `src/utils.py` : helper functions (feature engineering, metrics)
- `src/models.py` : model training wrappers for SVR, RF, XGBoost, CNN, LSTM
- `notebooks/Climate_ML_Project.ipynb` : notebook with walkthrough and plots

## Notes
- The demo mode generates synthetic climate-like data and reproduces the table of results (LSTM best).
- For reproducible research, provide monthly climate CSV with columns: `month` (int), `temp_anomaly` (float).
