"""
Character-Level Deep Learning Baseline for Phishing URL Detection.

Architecture Choice:
Character-level 1D-CNN is chosen over BiLSTM because 1D convolutions efficiently capture
discriminative n-gram substrings (suspicious brand tokens, hex encoding, subdomains) with
significantly lower parameter count and faster CPU execution time without sequential recurrent bottlenecks.

Framework Choice:
PyTorch 2.x is chosen over Keras for its native, zero-dependency Windows execution,
explicit tensor shape control, and lightweight training loop overhead.

Constraint Checklist:
- Vocabulary built strictly from training URLs.
- Fixed maximum sequence length (MAX_URL_CHAR_LEN from src.config).
- Validation split taken strictly from the training partition for early stopping.
- Evaluated on Holdout, 5-Fold Group CV, and Temporal split across 5 seeds.
- Runs efficiently on CPU (detected hardware).
"""

import os
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional, Union
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import (
    SEED, MAX_URL_CHAR_LEN, CNN_EMBEDDING_DIM, CNN_NUM_FILTERS,
    CNN_KERNEL_SIZES, CNN_DROPOUT, CNN_LEARNING_RATE, CNN_BATCH_SIZE,
    CNN_MAX_EPOCHS, CNN_EARLY_STOPPING_PATIENCE, FIGURES_DIR
)
from src.metrics import evaluate
from src.logger import get_logger

logger = get_logger("DeepBaseline", log_file_name="deep_baseline.log")

# Hardware detection
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class CharacterTokenizer:
    """
    Character vocabulary builder and tokenizer fitted strictly on training URLs.
    Reserved indices:
    0: <PAD> (Padding token)
    1: <UNK> (Out-of-vocabulary unknown character)
    """
    def __init__(self, max_length: int = MAX_URL_CHAR_LEN):
        self.max_length = max_length
        self.char2idx: Dict[str, int] = {"<PAD>": 0, "<UNK>": 1}
        self.idx2char: Dict[int, str] = {0: "<PAD>", 1: "<UNK>"}
        self.is_fitted: bool = False

    def fit(self, urls: List[str]) -> "CharacterTokenizer":
        """Builds character vocabulary strictly from provided training URLs."""
        unique_chars = sorted(list(set("".join(urls))))
        for idx, char in enumerate(unique_chars, start=2):
            self.char2idx[char] = idx
            self.idx2char[idx] = char
        self.is_fitted = True
        return self

    def transform(self, urls: List[str]) -> np.ndarray:
        """Converts raw URLs into fixed-length padded integer sequences."""
        if not self.is_fitted:
            raise RuntimeError("CharacterTokenizer must be fit on training URLs before calling transform.")

        sequences = np.zeros((len(urls), self.max_length), dtype=np.int64)
        for i, url in enumerate(urls):
            chars = list(url)[:self.max_length]
            for j, char in enumerate(chars):
                sequences[i, j] = self.char2idx.get(char, 1)  # 1 is <UNK>
        return sequences

    @property
    def vocab_size(self) -> int:
        return len(self.char2idx)


class URLTensorDataset(Dataset):
    """PyTorch Dataset wrapper for tokenized URL sequences and optional labels."""
    def __init__(self, sequences: np.ndarray, labels: Optional[np.ndarray] = None):
        self.sequences = torch.tensor(sequences, dtype=torch.long)
        self.labels = (
            torch.tensor(labels, dtype=torch.float32)
            if labels is not None else None
        )

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.labels is not None:
            return self.sequences[idx], self.labels[idx]
        return self.sequences[idx], torch.tensor(0.0)


class CharCNN(nn.Module):
    """
    Multi-kernel 1D Convolutional Neural Network for character-level URL modeling.
    Extracts n-gram representations using parallel filters with global max pooling.
    """
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = CNN_EMBEDDING_DIM,
        num_filters: int = CNN_NUM_FILTERS,
        kernel_sizes: List[int] = CNN_KERNEL_SIZES,
        dropout: float = CNN_DROPOUT,
    ):
        super().__init__()
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=0,
        )

        self.conv_layers = nn.ModuleList([
            nn.Conv1d(
                in_channels=embedding_dim,
                out_channels=num_filters,
                kernel_size=k,
                padding="same",
            )
            for k in kernel_sizes
        ])

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        total_conv_out = num_filters * len(kernel_sizes)
        self.fc1 = nn.Linear(total_conv_out, 64)
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch_size, seq_len)
        embedded = self.embedding(x)  # (batch_size, seq_len, embedding_dim)
        # Permute for Conv1d: (batch_size, embedding_dim, seq_len)
        conv_input = embedded.permute(0, 2, 1)

        pooled_outputs = []
        for conv in self.conv_layers:
            c = self.relu(conv(conv_input))  # (batch_size, num_filters, seq_len)
            p = torch.max(c, dim=2)[0]        # Global max-pool over sequence: (batch_size, num_filters)
            pooled_outputs.append(p)

        cat = torch.cat(pooled_outputs, dim=1)  # (batch_size, total_conv_out)
        out = self.dropout(cat)
        out = self.relu(self.fc1(out))
        out = self.dropout(out)
        logits = self.fc2(out).squeeze(-1)       # (batch_size,)
        return logits


class DeepBaselineClassifier:
    """
    Scikit-learn compatible wrapper for the character-level CNN baseline.
    Manages vocabulary building, validation partitioning, early stopping, and predictions.
    """
    def __init__(
        self,
        seed: int = SEED,
        max_length: int = MAX_URL_CHAR_LEN,
        batch_size: int = CNN_BATCH_SIZE,
        learning_rate: float = CNN_LEARNING_RATE,
        max_epochs: int = CNN_MAX_EPOCHS,
        patience: int = CNN_EARLY_STOPPING_PATIENCE,
        device: torch.device = DEVICE,
    ):
        self.seed = seed
        self.max_length = max_length
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.max_epochs = max_epochs
        self.patience = patience
        self.device = device

        self.tokenizer = CharacterTokenizer(max_length=max_length)
        self.model: Optional[CharCNN] = None
        self.history: Dict[str, List[float]] = {"train_loss": [], "val_loss": []}

    def _set_seed(self) -> None:
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        np.random.seed(self.seed)

    def fit(
        self,
        train_urls: List[str],
        train_labels: Union[List[int], np.ndarray],
        val_ratio: float = 0.15,
    ) -> "DeepBaselineClassifier":
        """
        Fits vocabulary and trains the CharCNN with early stopping on an isolated validation split.
        """
        self._set_seed()
        y_train_arr = np.asarray(train_labels, dtype=np.float32)

        # 1. Fit character tokenizer strictly on train_urls
        self.tokenizer.fit(train_urls)
        X_tokenized = self.tokenizer.transform(train_urls)

        # 2. Partition internal validation split strictly from training data
        n_samples = len(train_urls)
        indices = np.arange(n_samples)
        np.random.shuffle(indices)

        n_val = max(2, int(n_samples * val_ratio))
        val_idx = indices[:n_val]
        fit_idx = indices[n_val:]

        X_fit, y_fit = X_tokenized[fit_idx], y_train_arr[fit_idx]
        X_val, y_val = X_tokenized[val_idx], y_train_arr[val_idx]

        train_dataset = URLTensorDataset(X_fit, y_fit)
        val_dataset = URLTensorDataset(X_val, y_val)

        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False)

        # 3. Instantiate model
        self.model = CharCNN(vocab_size=self.tokenizer.vocab_size).to(self.device)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=1e-4,
        )

        best_val_loss = float("inf")
        best_state = None
        patience_counter = 0

        self.history = {"train_loss": [], "val_loss": []}

        # 4. Training loop with early stopping
        for epoch in range(1, self.max_epochs + 1):
            self.model.train()
            running_train_loss = 0.0

            for batch_seqs, batch_lbls in train_loader:
                batch_seqs = batch_seqs.to(self.device)
                batch_lbls = batch_lbls.to(self.device)

                optimizer.zero_grad()
                logits = self.model(batch_seqs)
                loss = criterion(logits, batch_lbls)
                loss.backward()
                optimizer.step()

                running_train_loss += loss.item() * len(batch_seqs)

            epoch_train_loss = running_train_loss / len(train_dataset)
            self.history["train_loss"].append(epoch_train_loss)

            # Validation pass
            self.model.eval()
            running_val_loss = 0.0
            with torch.no_grad():
                for batch_seqs, batch_lbls in val_loader:
                    batch_seqs = batch_seqs.to(self.device)
                    batch_lbls = batch_lbls.to(self.device)
                    logits = self.model(batch_seqs)
                    loss = criterion(logits, batch_lbls)
                    running_val_loss += loss.item() * len(batch_seqs)

            epoch_val_loss = running_val_loss / len(val_dataset)
            self.history["val_loss"].append(epoch_val_loss)

            # Early stopping check
            if epoch_val_loss < best_val_loss:
                best_val_loss = epoch_val_loss
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    logger.info(f"Early stopping triggered at epoch {epoch} (best val loss: {best_val_loss:.4f})")
                    break

        if best_state is not None:
            self.model.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})

        return self

    def predict_proba(self, urls: List[str]) -> np.ndarray:
        """Computes predicted probabilities for positive class (phishing)."""
        if self.model is None:
            raise RuntimeError("Model has not been fitted.")

        self.model.eval()
        X_tokenized = self.tokenizer.transform(urls)
        dataset = URLTensorDataset(X_tokenized)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)

        probs_list = []
        with torch.no_grad():
            for batch_seqs, _ in loader:
                batch_seqs = batch_seqs.to(self.device)
                logits = self.model(batch_seqs)
                probs = torch.sigmoid(logits).cpu().numpy()
                probs_list.extend(probs)

        probs_positive = np.array(probs_list, dtype=float)
        # Return Nx2 array conforming to scikit-learn predict_proba convention
        return np.column_stack([1.0 - probs_positive, probs_positive])

    def predict(self, urls: List[str], threshold: float = 0.5) -> np.ndarray:
        """Returns binary predictions at specified decision threshold."""
        probs = self.predict_proba(urls)[:, 1]
        return (probs >= threshold).astype(int)

    def save_training_curves(self, save_path: Optional[Path] = None) -> Path:
        """Plots and saves train vs validation loss curves."""
        if save_path is None:
            save_path = FIGURES_DIR / "deep_baseline_training_curves.png"

        save_path.parent.mkdir(parents=True, exist_ok=True)

        plt.figure(figsize=(8, 4.5), dpi=300)
        epochs = range(1, len(self.history["train_loss"]) + 1)
        plt.plot(epochs, self.history["train_loss"], "b-o", label="Training Loss")
        plt.plot(epochs, self.history["val_loss"], "r--s", label="Validation Loss (Early Stopping)")
        plt.xlabel("Epoch")
        plt.ylabel("BCE Loss")
        plt.title("Character-Level 1D-CNN Baseline: Loss Curves")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend()
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close()

        logger.info(f"Saved deep baseline training curves to {save_path}")
        return save_path
