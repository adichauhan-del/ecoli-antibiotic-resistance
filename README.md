# E. coli Antibiotic Resistance Predictor

A machine learning web application that predicts antimicrobial resistance in *E. coli* isolates using genomic and phenotypic data from BV-BRC.

## Project Files
- `Ecoli_Antibiotic_Resistance/Ecoli_Antibiotic_Resistance.ipynb` — Data preprocessing, exploratory data analysis, and model training
- `Ecoli_Antibiotic_Resistance/best_ecoli_resistance_model.pkl` — Trained best-performing ML model
- `Ecoli_Antibiotic_Resistance/app.py` — Interactive prediction web app
- `Ecoli_Antibiotic_Resistance/requirements.txt` — Python dependencies

## How to Run Locally
1. Install dependencies:
   `pip install -r Ecoli_Antibiotic_Resistance/requirements.txt`
2. Launch the app:
   `streamlit run Ecoli_Antibiotic_Resistance/app.py`

## App Preview
![App Screenshot 1](Ecoli_Antibiotic_Resistance/Screenshots/app_demo1.png)
![App Screenshot 2](Ecoli_Antibiotic_Resistance/Screenshots/app_demo2.png)
