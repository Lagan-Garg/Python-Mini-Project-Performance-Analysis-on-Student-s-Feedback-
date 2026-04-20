from __future__ import annotations

import json
from pathlib import Path

from docx import Document


def replace_in_paragraph(paragraph, key: str, value: str) -> None:
    if key not in paragraph.text:
        return
    full_text = "".join(run.text for run in paragraph.runs)
    full_text = full_text.replace(key, value)
    if paragraph.runs:
        paragraph.runs[0].text = full_text
        for run in paragraph.runs[1:]:
            run.text = ""


def replace_everywhere(doc: Document, mapping: dict[str, str]) -> None:
    for paragraph in doc.paragraphs:
        for k, v in mapping.items():
            replace_in_paragraph(paragraph, k, v)
        if "Project Link:" in paragraph.text:
            paragraph.text = "Project Link: https://github.com/<your-username>/mait-py-mini-lagan"

    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    for k, v in mapping.items():
                        replace_in_paragraph(paragraph, k, v)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    template_path = Path("/Users/akshitmehta/Downloads/MINI PROJECT Submssion Format.docx")
    output_path = project_root / "MINI_PROJECT_REPORT_LAGAN_GARG.docx"
    metrics_path = project_root / "outputs" / "metrics.json"

    metrics = {}
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    test_acc = metrics.get("test_accuracy", 0.0)
    best_dev_acc = metrics.get("best_dev_accuracy", 0.0)
    ds = metrics.get("dataset", {})

    doc = Document(template_path)
    mapping = {
        "Project Title": "Performance Analysis on Students' Feedback for Faculty using LSTM Algorithm",
        "Group Number: __________": "Group Number: 1",
        "Student Name(s): __________": "Student Name(s): Lagan Garg",
        "Enrollment Number(s): __________": "Enrollment Number(s): 00614803123",
        "Course / Semester: __________": "Course / Semester: B.Tech AIML / 6th Sem",
        "Subject: __________": "Subject: Mini Project",
        "Briefly describe:": (
            "This project analyzes student feedback about faculty performance using an LSTM-based sentiment classifier. "
            "The EduRABSA teacher-review dataset was downloaded from a public academic repository and preprocessed into train/dev/test splits. "
            "Feedback text and target faculty mentions were combined and tokenized, then modeled with a bidirectional LSTM in PyTorch. "
            "The system predicts Positive, Neutral, or Negative sentiment and provides performance metrics and confusion matrix plots. "
            "The outcome is an automated pipeline for faculty feedback analysis that supports evidence-based teaching quality insights."
        ),
        "Clearly define the problem your project solves.": (
            "Manual analysis of large-scale student feedback is time-consuming and subjective. "
            "This project solves the problem of automatically classifying faculty-related feedback sentiment to support faster and more consistent performance analysis."
        ),
        "Objective 1": "Objective 1: Collect and preprocess a real-world student feedback dataset for faculty evaluation.",
        "Objective 2": "Objective 2: Train an LSTM-based deep learning model for multi-class sentiment classification.",
        "Objective 3": "Objective 3: Evaluate model performance and visualize insights for academic decision support.",
        "Tools/Technologies used (e.g., Python, ML, Web, etc.)": (
            "Python, PyTorch, NumPy, scikit-learn, Matplotlib, Seaborn, and public dataset resources from GitHub/EduRABSA."
        ),
        "Steps followed (brief explanation)": (
            "1) Downloaded EduRABSA APC dataset files from web source. "
            "2) Parsed text-aspect-sentiment triplets and replaced aspect tokens. "
            "3) Created vocabulary and padded sequences. "
            "4) Built and trained bidirectional LSTM classifier. "
            "5) Evaluated using accuracy, classification report, and confusion matrix."
        ),
        "Key features of your system": (
            "Automated data download, preprocessing, LSTM training, evaluation metrics export, and visual output generation."
        ),
        "Add small screenshots (if needed)": (
            "Screenshots/plots generated in outputs/: confusion_matrix.png and training_curves.png."
        ),
        "What you achieved": (
            f"Built an end-to-end sentiment analysis project for faculty feedback. "
            f"Dataset size used: train={ds.get('train_samples', 'NA')}, dev={ds.get('dev_samples', 'NA')}, test={ds.get('test_samples', 'NA')}."
        ),
        "Performance / accuracy (if applicable)": (
            f"Best dev accuracy: {best_dev_acc:.4f} | Test accuracy: {test_acc:.4f} (from trained LSTM model)."
        ),
        "Learning outcomes": (
            "Learned text preprocessing, sequence modeling with LSTM, model evaluation for NLP tasks, and reporting with reproducible scripts."
        ),
        "Summary of the work": (
            "The project demonstrates that LSTM-based NLP can effectively process student feedback text and produce actionable faculty-performance sentiment insights."
        ),
        "Possible improvements": (
            "Use larger annotated datasets, transformer models (BERT), class-balancing strategies, hyperparameter tuning, and a dashboard for faculty-wise trends."
        ),
        "Mapped SDG": "Mapped SDG: SDG 4 - Quality Education",
        "Project Link: https://github.com/your-repo-link": "Project Link: https://github.com/<your-username>/mait-py-mini-lagan",
        "https://github.com/your-repo-link": "https://github.com/<your-username>/mait-py-mini-lagan",
        "Insert QR Code here (Insert → Image)": "QR Code placeholder: Generate and insert QR for the GitHub project link.",
        "Generate using Chrome or any QR generator": "QR created from the same GitHub link.",
    }
    replace_everywhere(doc, mapping)
    doc.save(output_path)
    print(f"Saved report: {output_path}")


if __name__ == "__main__":
    main()
