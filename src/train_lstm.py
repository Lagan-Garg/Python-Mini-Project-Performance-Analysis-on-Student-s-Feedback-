from __future__ import annotations

import json
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader, Dataset


LABEL_TO_ID = {"Negative": 0, "Neutral": 1, "Positive": 2}
ID_TO_LABEL = {v: k for k, v in LABEL_TO_ID.items()}
TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def parse_apc_file(path: Path) -> tuple[list[str], list[int]]:
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(lines) % 3 != 0:
        raise ValueError(f"Unexpected file format for {path}")

    texts: list[str] = []
    labels: list[int] = []
    for i in range(0, len(lines), 3):
        text, aspect, sentiment = lines[i], lines[i + 1], lines[i + 2]
        if sentiment not in LABEL_TO_ID:
            continue
        merged = text.replace("$T$", aspect)
        texts.append(merged)
        labels.append(LABEL_TO_ID[sentiment])
    return texts, labels


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def build_vocab(texts: Iterable[str], min_freq: int = 2) -> dict[str, int]:
    counter = Counter()
    for text in texts:
        counter.update(tokenize(text))

    vocab = {"<PAD>": 0, "<UNK>": 1}
    for token, freq in counter.items():
        if freq >= min_freq:
            vocab[token] = len(vocab)
    return vocab


def encode_text(text: str, vocab: dict[str, int], max_len: int) -> tuple[list[int], int]:
    ids = [vocab.get(tok, 1) for tok in tokenize(text)]
    ids = ids[:max_len]
    length = len(ids)
    ids += [0] * (max_len - length)
    return ids, length


class FeedbackDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], vocab: dict[str, int], max_len: int) -> None:
        self.inputs = []
        self.lengths = []
        self.labels = labels
        for text in texts:
            encoded, length = encode_text(text, vocab, max_len=max_len)
            self.inputs.append(encoded)
            self.lengths.append(max(1, length))

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.tensor(self.inputs[idx], dtype=torch.long),
            torch.tensor(self.lengths[idx], dtype=torch.long),
            torch.tensor(self.labels[idx], dtype=torch.long),
        )


class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int = 128, hidden_dim: int = 128, num_classes: int = 3) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(emb_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(x)
        packed = nn.utils.rnn.pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.lstm(packed)
        # Concatenate final forward and backward hidden states
        hidden_cat = torch.cat((hidden[-2], hidden[-1]), dim=1)
        out = self.dropout(hidden_cat)
        return self.fc(out)


@dataclass
class Config:
    max_len: int = 80
    batch_size: int = 64
    epochs: int = 8
    lr: float = 1e-3


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_preds: list[int] = []
    all_labels: list[int] = []
    with torch.no_grad():
        for x, lengths, y in loader:
            x, lengths, y = x.to(device), lengths.to(device), y.to(device)
            logits = model(x, lengths)
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(y.cpu().numpy().tolist())
    return np.array(all_labels), np.array(all_preds)


def main() -> None:
    set_seed(42)
    cfg = Config()

    project_root = Path(__file__).resolve().parents[1]
    data_dir = project_root / "data" / "raw"
    out_dir = project_root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_texts, train_labels = parse_apc_file(data_dir / "train.txt")
    dev_texts, dev_labels = parse_apc_file(data_dir / "dev.txt")
    test_texts, test_labels = parse_apc_file(data_dir / "test.txt")

    vocab = build_vocab(train_texts, min_freq=2)

    train_ds = FeedbackDataset(train_texts, train_labels, vocab, max_len=cfg.max_len)
    dev_ds = FeedbackDataset(dev_texts, dev_labels, vocab, max_len=cfg.max_len)
    test_ds = FeedbackDataset(test_texts, test_labels, vocab, max_len=cfg.max_len)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    dev_loader = DataLoader(dev_ds, batch_size=cfg.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LSTMClassifier(vocab_size=len(vocab)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    history = {"train_loss": [], "dev_acc": []}
    best_dev_acc = -1.0
    best_state = None

    for epoch in range(cfg.epochs):
        model.train()
        running_loss = 0.0
        for x, lengths, y in train_loader:
            x, lengths, y = x.to(device), lengths.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x, lengths)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        avg_loss = running_loss / max(1, len(train_loader))
        dev_true, dev_pred = evaluate(model, dev_loader, device=device)
        dev_acc = accuracy_score(dev_true, dev_pred)

        history["train_loss"].append(avg_loss)
        history["dev_acc"].append(dev_acc)
        print(f"Epoch {epoch + 1}/{cfg.epochs} - train_loss: {avg_loss:.4f} - dev_acc: {dev_acc:.4f}")

        if dev_acc > best_dev_acc:
            best_dev_acc = dev_acc
            best_state = model.state_dict()

    if best_state is not None:
        model.load_state_dict(best_state)

    y_true, y_pred = evaluate(model, test_loader, device=device)
    test_acc = accuracy_score(y_true, y_pred)
    report = classification_report(
        y_true,
        y_pred,
        target_names=[ID_TO_LABEL[i] for i in range(3)],
        digits=4,
        zero_division=0,
        output_dict=True,
    )

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[ID_TO_LABEL[i] for i in range(3)],
        yticklabels=[ID_TO_LABEL[i] for i in range(3)],
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("LSTM Confusion Matrix")
    plt.tight_layout()
    plt.savefig(out_dir / "confusion_matrix.png", dpi=220)
    plt.close()

    plt.figure(figsize=(7, 4))
    plt.plot(history["train_loss"], marker="o", label="Train Loss")
    plt.plot(history["dev_acc"], marker="s", label="Dev Accuracy")
    plt.title("Training Curves")
    plt.xlabel("Epoch")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "training_curves.png", dpi=220)
    plt.close()

    metrics = {
        "test_accuracy": test_acc,
        "classification_report": report,
        "best_dev_accuracy": best_dev_acc,
        "dataset": {
            "train_samples": len(train_ds),
            "dev_samples": len(dev_ds),
            "test_samples": len(test_ds),
            "vocab_size": len(vocab),
        },
        "config": cfg.__dict__,
    }

    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    torch.save({"model_state_dict": model.state_dict(), "vocab": vocab, "config": cfg.__dict__}, out_dir / "lstm_model.pt")
    print(f"Test accuracy: {test_acc:.4f}")
    print(f"Saved outputs to: {out_dir}")


if __name__ == "__main__":
    main()
