# Machine Learning Assignment - Diabetes Outcome Classification
Random Forest vs XGBoost, and ChatGPT vs Claude as machine-learning assistants.

**Student:** [YOUR NAME]  **Student ID:** [YOUR ID]  **GitHub:** [YOUR REPO URL]

## Problem
Binary classification of diabetes outcome (Negative/Positive) from 8 clinical features. The raw workbook is deliberately messy
(units inside cells, decimal commas, quoted numbers, `?`/`missing`/`zero` tokens, 8 duplicate rows, 10 target spellings,
sentinel values such as BloodPressure = -999 and Age = 500).

## Structure
```
dataset/    original_dataset.xlsx, cleaned_dataset.csv (formats repaired), processed_dataset.csv (invalid values -> NaN)
claude/     preprocessing.py  eda.py  random_forest.py  xgboost_model.py  evaluation.py
chatgpt/    preprocessing.py  eda.py  random_forest.py  xgboost_model.py  evaluation.py
outputs/    figures/{claude,chatgpt}   metrics/{claude,chatgpt}
reports/    final_report.docx  genai_evaluation.docx  genai_evaluation.pdf
requirements.txt
```

## Run - Claude implementation (reproduces all Claude figures and metrics)
```bash
pip install -r requirements.txt
cd claude
python preprocessing.py    # writes dataset/cleaned_dataset.csv and processed_dataset.csv
python eda.py              # outputs/figures/claude/eda_*.png
python random_forest.py    # tuning + final model (about 4-5 min on one CPU core)
python xgboost_model.py
python evaluation.py       # tables, figures, bootstrap CIs, repeated CV
```
Python 3.10+, CPU only. All randomness uses seed 42; imputation is fitted inside each training fold (no leakage).
Run the scripts in the order shown (the later scripts read files written by the earlier ones).

## Run - ChatGPT implementation
The ChatGPT scripts are ChatGPT's own code, copied from the chat (duplicate blank lines removed); they read/write in the current folder.
```bash
cd chatgpt
cp ../dataset/original_dataset.xlsx MLNN_data.xlsx
python preprocessing.py    # writes MLNN_data_cleaned_preserve.csv, MLNN_data_model_ready.csv
python eda.py              # writes EDA_Plots/ and EDA_Summary_Report.xlsx
python random_forest.py    # writes Random_Forest_Results/
python xgboost_model.py    # writes XGBoost_Results/
python evaluation.py       # re-tunes both models, writes Model_Comparison_Results/ (about 6-8 min on one CPU core)
```
Notes: `eda.py` contains **one human correction** (marked in a comment): ChatGPT's script expected the target column
`Outcome / Target`, but its own preprocessing output names it `Outcome`, so the unedited script crashes.
`evaluation.py` is ChatGPT's P5 script (copied from the chat by the student) and runs unmodified. Its closing "automatic ranking" groups by model-and-split labels, so it ranks four rows instead of averaging over the two splits (documented in the GenAI evaluation).

## Reports
`reports/final_report.docx` (main report, 5 pages) and `reports/genai_evaluation.docx` / `.pdf` (prompts, outputs, code, errors and
comparison). Read section 0b of the GenAI document for method, bias and limitations.
