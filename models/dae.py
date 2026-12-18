import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split


class Autoencoder(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size, 16, padding_idx=0
        )

        self.encoder = nn.Sequential(
            nn.Conv1d(16, 32, 5, 2, 2),
            nn.ReLU(),
            nn.Conv1d(32, 32, 3, 2, 1),
            nn.ReLU(),
            nn.Conv1d(32, 16, 3, 2, 1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(512, 32)
        )

        self.decoder = nn.Sequential(
            nn.Linear(32, 512),
            nn.ReLU(),
            nn.Unflatten(1, (16, 32)),
            nn.ConvTranspose1d(16, 32, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose1d(32, 32, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose1d(32, 16, 4, 2, 1),
            nn.ReLU(),
            nn.Conv1d(16, vocab_size, 1)
        )

    def forward(self, x):
        x = self.embedding(x).transpose(1, 2)
        return self.decoder(self.encoder(x))


class DAEClassifier:
    def tokenize(self, texts):
        rows = []

        for text in texts:
            ids = [
                self.vocab.get(c, 1)
                for c in text[:256]
            ]

            ids += [0] * (256 - len(ids))
            rows.append(ids)

        return torch.tensor(rows, dtype=torch.long)

    def fit(self, texts, labels):
        torch.manual_seed(42)

        normal = [
            text for text, label in zip(texts, labels)
            if label == 0
        ]

        train, calibration = train_test_split(
            normal, test_size=0.2, random_state=42
        )

        chars = sorted(set("".join(train)))

        self.vocab = {
            c: i + 3 for i, c in enumerate(chars)
        }

        self.model = Autoencoder(len(chars) + 3)

        x = self.tokenize(train)

        loader = DataLoader(
            TensorDataset(x),
            batch_size=32,
            shuffle=True
        )

        optimizer = torch.optim.Adam(
            self.model.parameters(), lr=0.001
        )

        self.model.train()

        for epoch in range(20):
            losses = []

            for (clean,) in loader:
                noisy = clean.clone()

                mask = (
                    (torch.rand(clean.shape) < 0.15)
                    & (clean != 0)
                )

                noisy[mask] = 2

                logits = self.model(noisy)

                loss = F.cross_entropy(
                    logits, clean, ignore_index=0
                )

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                losses.append(loss.item())

            print(
                f"Epoch {epoch+1}: "
                f"loss={np.mean(losses):.4f}"
            )

        self.model.eval()

        scores = self.score_samples(calibration)
        self.threshold = np.quantile(scores, 0.95)

        print("DAE threshold:", self.threshold)
        return self

    @torch.inference_mode()
    def score_samples(self, texts):
        x = self.tokenize(texts)
        logits = self.model(x)

        ce = F.cross_entropy(
            logits, x,
            ignore_index=0,
            reduction="none"
        )

        scores = []

        for losses, tokens in zip(ce, x):
            valid = losses[tokens != 0]

            if len(valid) >= 5:
                score = valid.unfold(0, 5, 1).mean(1).max()
            elif len(valid):
                score = valid.mean()
            else:
                score = torch.tensor(0.0)

            scores.append(score.item())

        return np.array(scores)
