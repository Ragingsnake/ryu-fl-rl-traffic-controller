from __future__ import annotations

import torch
from torch import nn


class TrafficLSTM(nn.Module):
    def __init__(
        self,
        f_in: int,
        f_out: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()

        self.f_in = f_in
        self.f_out = f_out

        self.lstm = nn.LSTM(
            input_size=f_in,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.fc = nn.Linear(hidden_size, f_out)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_out = lstm_out[:, -1, :]
        prediction = self.fc(last_out)
        return prediction


def create_model(f_in: int, f_out: int):
    return TrafficLSTM(
        f_in=f_in,
        f_out=f_out,
        hidden_size=64,
        num_layers=2,
        dropout=0.2,
    )


def predict(model, history_buffer):
    model.eval()

    with torch.no_grad():
        if history_buffer.dim() == 2:
            history_buffer = history_buffer.unsqueeze(0)

        return model(history_buffer)