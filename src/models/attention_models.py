import torch
import torch.nn as nn


class MLPClassifier(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, hidden_dim: int = 64, dropout: float = 0.2):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class FeatureTokenizer(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()

        self.weight = nn.Parameter(torch.randn(input_dim, hidden_dim) * 0.02)
        self.bias = nn.Parameter(torch.zeros(input_dim, hidden_dim))

    def forward(self, x):
        return x.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)


class SHATClassifier(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, hidden_dim: int = 64, dropout: float = 0.2):
        super().__init__()

        self.tokenizer = FeatureTokenizer(input_dim, hidden_dim)

        self.self_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=1,
            dropout=dropout,
            batch_first=True,
        )

        self.norm = nn.LayerNorm(hidden_dim)

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        tokens = self.tokenizer(x)
        attended, _ = self.self_attention(tokens, tokens, tokens)
        tokens = self.norm(tokens + attended)
        pooled = tokens.mean(dim=1)
        return self.classifier(pooled)


class SHATCAClassifier(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, hidden_dim: int = 64, dropout: float = 0.2):
        super().__init__()

        self.tokenizer = FeatureTokenizer(input_dim, hidden_dim)

        self.self_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=1,
            dropout=dropout,
            batch_first=True,
        )

        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=1,
            dropout=dropout,
            batch_first=True,
        )

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        tokens = self.tokenizer(x)

        self_attended, _ = self.self_attention(tokens, tokens, tokens)
        self_tokens = self.norm1(tokens + self_attended)

        cross_attended, _ = self.cross_attention(
            query=self_tokens,
            key=tokens,
            value=tokens,
        )

        fused = self.norm2(self_tokens + cross_attended)
        pooled = fused.mean(dim=1)

        return self.classifier(pooled)


def build_model(
    variant: str,
    input_dim: int,
    num_classes: int,
    hidden_dim: int,
    dropout: float,
):
    variant = variant.upper()

    if variant == "MLP":
        return MLPClassifier(input_dim, num_classes, hidden_dim, dropout)

    if variant in ["SHAT", "SHAT_MI"]:
        return SHATClassifier(input_dim, num_classes, hidden_dim, dropout)

    if variant in ["SHAT_CA", "SHAT_CA_MI"]:
        return SHATCAClassifier(input_dim, num_classes, hidden_dim, dropout)

    raise ValueError(f"Unknown model variant: {variant}")