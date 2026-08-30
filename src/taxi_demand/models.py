"""The two architectures under comparison.

Both take (batch, 168, n_features) and return (batch, horizon, n_boroughs), so
the training loop, the evaluator and the run artefacts are identical for either
one and the comparison is of the architectures rather than of two pipelines.

Both forecast the whole horizon in a single forward pass — twenty-four outputs
at once, not one output fed back in twenty-four times. Rolling a model forward
on its own predictions compounds its errors and makes a fair comparison harder
to read, since the two architectures would be accumulating different mistakes.

The difference between them is how they compress a week of history into one
vector. The LSTM walks the 168 hours in order and carries state forward, so
recent hours reach the output through less machinery than distant ones. The
Transformer sees all 168 hours at once and lets attention decide which matter,
which in principle suits a series whose strongest signal sits 168 hours back.
Whether that advantage survives contact with 12,500 training windows is the
question the project is actually asking.
"""

import math

import torch
from torch import nn


class LSTMForecaster(nn.Module):
    """Two stacked LSTM layers, read out from the final hidden state.

    The last hidden state is the model's summary of the whole week. Dropout sits
    between the two layers, which is where nn.LSTM applies it.
    """

    def __init__(self, n_features, horizon, n_boroughs=4, hidden=128, layers=2, dropout=0.2):
        super().__init__()
        self.horizon, self.n_boroughs = horizon, n_boroughs
        self.lstm = nn.LSTM(
            input_size=n_features, hidden_size=hidden, num_layers=layers,
            dropout=dropout if layers > 1 else 0.0, batch_first=True,
        )
        self.head = nn.Linear(hidden, horizon * n_boroughs)

    def forward(self, x):
        output, _ = self.lstm(x)
        return self.head(output[:, -1]).view(-1, self.horizon, self.n_boroughs)


class PositionalEncoding(nn.Module):
    """Fixed sinusoidal position signal.

    Attention has no inherent notion of order, so without this the encoder would
    treat the 168 hours as an unordered bag and the daily and weekly structure —
    the entire signal in this series — would be invisible to it. Fixed rather
    than learned, because 168 positions is not enough data to learn them from.
    """

    def __init__(self, d_model, max_len=512):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1).float()
        divisor = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        encoding = torch.zeros(max_len, d_model)
        encoding[:, 0::2] = torch.sin(position * divisor)
        encoding[:, 1::2] = torch.cos(position * divisor)
        self.register_buffer("encoding", encoding.unsqueeze(0))

    def forward(self, x):
        return x + self.encoding[:, :x.size(1)]


class TransformerForecaster(nn.Module):
    """Encoder-only Transformer, mean-pooled over time.

    No causal mask: the whole lookback is history that has already happened, so
    every hour is legitimately allowed to attend to every other. Masking here
    would withhold information the model is entitled to.

    Pre-norm layers, because post-norm Transformers this deep need a warmup
    schedule to train stably and the point of this comparison is that both
    models get the same plain Adam setup.
    """

    def __init__(self, n_features, horizon, n_boroughs=4, d_model=128, nhead=4,
                 layers=3, ff=256, dropout=0.1):
        super().__init__()
        self.horizon, self.n_boroughs = horizon, n_boroughs
        self.project = nn.Linear(n_features, d_model)
        self.positions = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=ff, dropout=dropout,
            batch_first=True, norm_first=True,
        )
        # Nested tensors are a fast path for padded batches; every window here is
        # exactly 168 hours, so it would never apply and only warns if left on.
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers,
                                             enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, horizon * n_boroughs)

    def forward(self, x):
        encoded = self.encoder(self.positions(self.project(x)))
        # Mean over time rather than a final position: with no recurrence there
        # is nothing special about the last hour's slot.
        pooled = self.norm(encoded.mean(dim=1))
        return self.head(pooled).view(-1, self.horizon, self.n_boroughs)


MODELS = {"lstm": LSTMForecaster, "transformer": TransformerForecaster}


def build_model(name, n_features, horizon, n_boroughs=4):
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}, expected one of {sorted(MODELS)}")
    return MODELS[name](n_features, horizon, n_boroughs)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
