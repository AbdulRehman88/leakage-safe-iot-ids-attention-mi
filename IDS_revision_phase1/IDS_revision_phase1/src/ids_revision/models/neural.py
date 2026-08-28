from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import nn


SUPPORTED_NEURAL_VARIANTS = (
    "MLP",
    "SHAT",
    "SHAT+MI",
    "SHAT+CA",
    "SHAT+CA+MI",
)


@dataclass(frozen=True)
class NeuralModelSpec:
    variant: str
    input_dim: int
    number_of_classes: int
    hidden_dim: int
    dropout: float
    uses_shat: bool
    uses_channel_attention: bool
    uses_mutual_information: bool
    trainable_parameters: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def canonical_variant_name(variant: str) -> str:
    normalized = (
        str(variant)
        .strip()
        .upper()
        .replace(" ", "")
        .replace("_", "+")
    )

    aliases = {
        "MLP": "MLP",
        "SHAT": "SHAT",
        "SHAT+MI": "SHAT+MI",
        "SHAT+CA": "SHAT+CA",
        "SHAT+CA+MI": "SHAT+CA+MI",
    }

    if normalized not in aliases:
        raise ValueError(
            f"Unsupported neural variant: {variant}. "
            f"Expected one of {SUPPORTED_NEURAL_VARIANTS}."
        )

    return aliases[normalized]


def variant_uses_mi(variant: str) -> bool:
    return canonical_variant_name(variant) in {
        "SHAT+MI",
        "SHAT+CA+MI",
    }


def variant_uses_shat(variant: str) -> bool:
    return canonical_variant_name(variant) != "MLP"


def variant_uses_channel_attention(
    variant: str,
) -> bool:
    return canonical_variant_name(variant) in {
        "SHAT+CA",
        "SHAT+CA+MI",
    }


def count_trainable_parameters(
    model: nn.Module,
) -> int:
    return int(
        sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        )
    )


class DenseBlock(nn.Module):
    """
    Operation order is intentionally fixed as:

        Linear -> ReLU -> Dropout -> BatchNorm

    This matches the locked architecture description.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()

        self.linear = nn.Linear(
            input_dim,
            output_dim,
        )

        self.activation = nn.ReLU()

        self.dropout = nn.Dropout(
            p=float(dropout),
        )

        self.batch_norm = nn.BatchNorm1d(
            output_dim
        )

    def forward(
        self,
        values: torch.Tensor,
    ) -> torch.Tensor:
        values = self.linear(values)
        values = self.activation(values)
        values = self.dropout(values)
        values = self.batch_norm(values)
        return values


class MLPClassifier(nn.Module):
    def __init__(
        self,
        input_dim: int,
        number_of_classes: int,
        hidden_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()

        self.network = nn.Sequential(
            DenseBlock(
                input_dim=input_dim,
                output_dim=hidden_dim,
                dropout=dropout,
            ),
            DenseBlock(
                input_dim=hidden_dim,
                output_dim=hidden_dim,
                dropout=dropout,
            ),
            nn.Linear(
                hidden_dim,
                number_of_classes,
            ),
        )

        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(
                    module.weight
                )

                if module.bias is not None:
                    nn.init.zeros_(
                        module.bias
                    )

            elif isinstance(
                module,
                nn.BatchNorm1d,
            ):
                nn.init.ones_(
                    module.weight
                )
                nn.init.zeros_(
                    module.bias
                )

    def forward(
        self,
        values: torch.Tensor,
    ) -> torch.Tensor:
        if values.ndim != 2:
            raise ValueError(
                "MLP input must have shape "
                "[batch_size, number_of_features]."
            )

        return self.network(values)


class ScalarFeatureTokenizer(nn.Module):
    """
    Converts each scalar tabular feature into a learned hidden-
    dimensional token without changing the feature ordering.
    """

    def __init__(
        self,
        number_of_features: int,
        hidden_dim: int,
    ) -> None:
        super().__init__()

        self.number_of_features = int(
            number_of_features
        )
        self.hidden_dim = int(hidden_dim)

        self.feature_weights = nn.Parameter(
            torch.empty(
                self.number_of_features,
                self.hidden_dim,
            )
        )

        self.feature_biases = nn.Parameter(
            torch.empty(
                self.number_of_features,
                self.hidden_dim,
            )
        )

        self.normalization = nn.LayerNorm(
            self.hidden_dim
        )

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(
            self.feature_weights
        )
        nn.init.zeros_(
            self.feature_biases
        )

        nn.init.ones_(
            self.normalization.weight
        )
        nn.init.zeros_(
            self.normalization.bias
        )

    def forward(
        self,
        values: torch.Tensor,
    ) -> torch.Tensor:
        if values.ndim != 2:
            raise ValueError(
                "Tokenizer input must have shape "
                "[batch_size, number_of_features]."
            )

        if (
            values.shape[1]
            != self.number_of_features
        ):
            raise ValueError(
                "Tokenizer received an unexpected number "
                f"of features: {values.shape[1]} != "
                f"{self.number_of_features}."
            )

        tokens = (
            values.unsqueeze(-1)
            * self.feature_weights.unsqueeze(0)
            + self.feature_biases.unsqueeze(0)
        )

        return self.normalization(tokens)


class SingleHeadAttentionBlock(nn.Module):
    """
    Lightweight single-head self-attention over tabular feature
    tokens with residual connection and layer normalization.
    """

    def __init__(
        self,
        hidden_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()

        self.hidden_dim = int(hidden_dim)

        self.query = nn.Linear(
            hidden_dim,
            hidden_dim,
            bias=False,
        )

        self.key = nn.Linear(
            hidden_dim,
            hidden_dim,
            bias=False,
        )

        self.value = nn.Linear(
            hidden_dim,
            hidden_dim,
            bias=False,
        )

        self.output_projection = nn.Linear(
            hidden_dim,
            hidden_dim,
            bias=False,
        )

        self.attention_dropout = nn.Dropout(
            p=float(dropout)
        )

        self.output_dropout = nn.Dropout(
            p=float(dropout)
        )

        self.normalization = nn.LayerNorm(
            hidden_dim
        )

        self.last_attention_weights: (
            torch.Tensor | None
        ) = None

        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in (
            self.query,
            self.key,
            self.value,
            self.output_projection,
        ):
            nn.init.xavier_uniform_(
                module.weight
            )

        nn.init.ones_(
            self.normalization.weight
        )
        nn.init.zeros_(
            self.normalization.bias
        )

    def forward(
        self,
        tokens: torch.Tensor,
        return_attention: bool = False,
    ) -> (
        torch.Tensor
        | tuple[torch.Tensor, torch.Tensor]
    ):
        if tokens.ndim != 3:
            raise ValueError(
                "Attention input must have shape "
                "[batch_size, features, hidden_dim]."
            )

        queries = self.query(tokens)
        keys = self.key(tokens)
        values = self.value(tokens)

        scale = math.sqrt(
            float(self.hidden_dim)
        )

        attention_logits = torch.matmul(
            queries,
            keys.transpose(-2, -1),
        ) / scale

        attention_weights = torch.softmax(
            attention_logits,
            dim=-1,
        )

        dropped_attention = (
            self.attention_dropout(
                attention_weights
            )
        )

        attended = torch.matmul(
            dropped_attention,
            values,
        )

        attended = self.output_projection(
            attended
        )

        attended = self.output_dropout(
            attended
        )

        output = self.normalization(
            tokens + attended
        )

        # Detached diagnostic only. It does not participate in
        # optimization or alter model output.
        self.last_attention_weights = (
            attention_weights.detach()
        )

        if return_attention:
            return output, attention_weights

        return output


class ChannelAttentionBlock(nn.Module):
    """
    Squeeze-and-excitation-style attention over latent channels.
    """

    def __init__(
        self,
        hidden_dim: int,
        reduction: int,
    ) -> None:
        super().__init__()

        reduction = max(
            1,
            int(reduction),
        )

        bottleneck_dim = max(
            1,
            int(hidden_dim) // reduction,
        )

        self.gate = nn.Sequential(
            nn.Linear(
                hidden_dim,
                bottleneck_dim,
            ),
            nn.ReLU(),
            nn.Linear(
                bottleneck_dim,
                hidden_dim,
            ),
            nn.Sigmoid(),
        )

        self.normalization = nn.LayerNorm(
            hidden_dim
        )

        self.last_channel_weights: (
            torch.Tensor | None
        ) = None

        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(
                    module.weight
                )

                if module.bias is not None:
                    nn.init.zeros_(
                        module.bias
                    )

        nn.init.ones_(
            self.normalization.weight
        )
        nn.init.zeros_(
            self.normalization.bias
        )

    def forward(
        self,
        tokens: torch.Tensor,
        return_attention: bool = False,
    ) -> (
        torch.Tensor
        | tuple[torch.Tensor, torch.Tensor]
    ):
        if tokens.ndim != 3:
            raise ValueError(
                "Channel-attention input must have shape "
                "[batch_size, features, hidden_dim]."
            )

        channel_summary = tokens.mean(
            dim=1
        )

        channel_weights = self.gate(
            channel_summary
        )

        weighted_tokens = (
            tokens
            * channel_weights.unsqueeze(1)
        )

        output = self.normalization(
            tokens + weighted_tokens
        )

        self.last_channel_weights = (
            channel_weights.detach()
        )

        if return_attention:
            return output, channel_weights

        return output


class SHATClassifier(nn.Module):
    def __init__(
        self,
        input_dim: int,
        number_of_classes: int,
        hidden_dim: int,
        dropout: float,
        use_channel_attention: bool,
        channel_reduction: int,
    ) -> None:
        super().__init__()

        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.use_channel_attention = bool(
            use_channel_attention
        )

        self.tokenizer = ScalarFeatureTokenizer(
            number_of_features=input_dim,
            hidden_dim=hidden_dim,
        )

        self.shat = SingleHeadAttentionBlock(
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

        self.channel_attention = (
            ChannelAttentionBlock(
                hidden_dim=hidden_dim,
                reduction=channel_reduction,
            )
            if self.use_channel_attention
            else None
        )

        self.classifier = nn.Sequential(
            DenseBlock(
                input_dim=hidden_dim,
                output_dim=hidden_dim,
                dropout=dropout,
            ),
            nn.Linear(
                hidden_dim,
                number_of_classes,
            ),
        )

        self.reset_classifier_parameters()

    def reset_classifier_parameters(
        self,
    ) -> None:
        for module in self.classifier.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(
                    module.weight
                )

                if module.bias is not None:
                    nn.init.zeros_(
                        module.bias
                    )

            elif isinstance(
                module,
                nn.BatchNorm1d,
            ):
                nn.init.ones_(
                    module.weight
                )
                nn.init.zeros_(
                    module.bias
                )

    def forward(
        self,
        values: torch.Tensor,
        return_attention: bool = False,
    ) -> (
        torch.Tensor
        | dict[str, torch.Tensor | None]
    ):
        if values.ndim != 2:
            raise ValueError(
                "SHAT input must have shape "
                "[batch_size, number_of_features]."
            )

        tokens = self.tokenizer(values)

        tokens, feature_attention = self.shat(
            tokens,
            return_attention=True,
        )

        channel_weights = None

        if self.channel_attention is not None:
            tokens, channel_weights = (
                self.channel_attention(
                    tokens,
                    return_attention=True,
                )
            )

        pooled = tokens.mean(
            dim=1
        )

        logits = self.classifier(
            pooled
        )

        if return_attention:
            return {
                "logits": logits,
                "feature_attention":
                    feature_attention,
                "channel_attention":
                    channel_weights,
            }

        return logits


def build_neural_model(
    variant: str,
    input_dim: int,
    number_of_classes: int,
    hidden_dim: int,
    dropout: float = 0.3,
    channel_reduction: int = 4,
) -> tuple[nn.Module, NeuralModelSpec]:
    canonical_variant = (
        canonical_variant_name(variant)
    )

    input_dim = int(input_dim)
    number_of_classes = int(
        number_of_classes
    )
    hidden_dim = int(hidden_dim)
    dropout = float(dropout)

    if input_dim < 1:
        raise ValueError(
            "input_dim must be at least 1."
        )

    if number_of_classes < 2:
        raise ValueError(
            "number_of_classes must be at least 2."
        )

    if hidden_dim < 1:
        raise ValueError(
            "hidden_dim must be at least 1."
        )

    if not 0.0 <= dropout < 1.0:
        raise ValueError(
            "dropout must be within [0, 1)."
        )

    uses_shat = variant_uses_shat(
        canonical_variant
    )

    uses_ca = (
        variant_uses_channel_attention(
            canonical_variant
        )
    )

    uses_mi = variant_uses_mi(
        canonical_variant
    )

    if canonical_variant == "MLP":
        model: nn.Module = MLPClassifier(
            input_dim=input_dim,
            number_of_classes=
                number_of_classes,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )
    else:
        model = SHATClassifier(
            input_dim=input_dim,
            number_of_classes=
                number_of_classes,
            hidden_dim=hidden_dim,
            dropout=dropout,
            use_channel_attention=uses_ca,
            channel_reduction=
                channel_reduction,
        )

    specification = NeuralModelSpec(
        variant=canonical_variant,
        input_dim=input_dim,
        number_of_classes=
            number_of_classes,
        hidden_dim=hidden_dim,
        dropout=dropout,
        uses_shat=uses_shat,
        uses_channel_attention=uses_ca,
        uses_mutual_information=uses_mi,
        trainable_parameters=
            count_trainable_parameters(
                model
            ),
    )

    return model, specification