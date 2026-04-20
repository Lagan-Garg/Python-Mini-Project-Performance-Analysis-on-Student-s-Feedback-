# Mini Project: Faculty Feedback Performance Analysis using LSTM

Student: **Lagan Garg**  
Enrollment No: **00614803123**  
Semester/Section: **6th Sem, 6AIMLA**

## Project Overview
This project performs sentiment-based performance analysis on student feedback for faculty members using an LSTM model.

Dataset source (web):
- EduRABSA (Education Review ABSA Dataset):  
  https://github.com/yhua219/edurabsa_dataset_and_annotation_tool
- Teacher-feedback sentiment files used (APC format):
  - `train.txt`
  - `dev.txt`
  - `test.txt`

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run
```bash
source .venv/bin/activate
python src/download_dataset.py
python src/train_lstm.py
python src/generate_report.py
```

## Output Files
- `outputs/lstm_model.pt`
- `outputs/metrics.json`
- `outputs/confusion_matrix.png`
- `outputs/training_curves.png`
- `MINI_PROJECT_REPORT_LAGAN_GARG.docx`
