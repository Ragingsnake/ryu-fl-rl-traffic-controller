from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Any

import flwr as fl
import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset

from fl.data_utils import resolve_dataset_dir


class TrafficClient(fl.client.NumPyClient):

    def __init__(
        self,
        domain_id: int,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
    ):
        self.domain_id = domain_id
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = nn.MSELoss()

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.model.to(self.device)

    def get_parameters(self, config: dict[str, Any]):
        return [
            value.detach().cpu().numpy()
            for value in self.model.state_dict().values()
        ]

    def set_parameters(self, parameters):
        keys = self.model.state_dict().keys()

        state_dict = OrderedDict(
            (key, torch.as_tensor(value))
            for key, value in zip(keys, parameters, strict=True)
        )

        self.model.load_state_dict(state_dict, strict=True)

    def fit(self, parameters, config):

        self.set_parameters(parameters)

        epochs = int(config.get("local_epochs", 5))
        lr = float(config.get("lr", 1e-3))

        optimizer = optim.Adam(
            self.model.parameters(),
            lr=lr
        )

        self.model.train()

        for _ in range(epochs):

            for X_batch, Y_batch in self.train_loader:

                X_batch = X_batch.to(self.device)
                Y_batch = Y_batch.to(self.device)

                optimizer.zero_grad()

                outputs = self.model(X_batch)

                if outputs.shape != Y_batch.shape:
                    raise ValueError(
                        f"Output shape {outputs.shape} "
                        f"không khớp Y shape {Y_batch.shape}"
                    )

                loss = self.criterion(outputs, Y_batch)

                loss.backward()
                optimizer.step()

        return (
            self.get_parameters({}),
            len(self.train_loader.dataset),
            {}
        )

    def evaluate(self, parameters, config):

        self.set_parameters(parameters)

        self.model.eval()

        total_loss = 0.0

        with torch.no_grad():

            for X_batch, Y_batch in self.val_loader:

                X_batch = X_batch.to(self.device)
                Y_batch = Y_batch.to(self.device)

                outputs = self.model(X_batch)

                loss = self.criterion(outputs, Y_batch)

                total_loss += loss.item() * X_batch.size(0)

        count = len(self.val_loader.dataset)

        if count == 0:
            return 0.0, 0, {"val_loss": 0.0}

        avg_loss = total_loss / count

        return (
            float(avg_loss),
            count,
            {"val_loss": float(avg_loss)}
        )


def load_data(
    domain_id: int,
    dataset_name: str = "GEANT",
    data_dir: str = "data",
    batch_size: int = 32,
):

    project_root = Path(__file__).resolve().parent.parent

    data_root = Path(data_dir)

    if not data_root.is_absolute():
        data_root = project_root / data_root

    file_path = (
        resolve_dataset_dir(data_root, dataset_name)
        / f"client_{domain_id}.npz"
    )

    if not file_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy dữ liệu: {file_path}"
        )

    with np.load(file_path) as data:

        X_train = data["x_train"].astype(np.float32)
        Y_train = data["y_train"].astype(np.float32)

        X_val = data["x_val"].astype(np.float32)
        Y_val = data["y_val"].astype(np.float32)

    # Kiểm tra dữ liệu
    assert X_train.ndim == 3
    assert X_val.ndim == 3

    assert Y_train.ndim == 2
    assert Y_val.ndim == 2

    assert X_train.shape[0] == Y_train.shape[0]
    assert X_val.shape[0] == Y_val.shape[0]

    assert X_train.shape[-1] == X_val.shape[-1]
    assert Y_train.shape[-1] == Y_val.shape[-1]

    # Input và Output có thể khác số chiều
    F_in = X_train.shape[-1]
    F_out = Y_train.shape[-1]

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(Y_train, dtype=torch.float32)
    )

    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(Y_val, dtype=torch.float32)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    print(f"Dataset: {dataset_name}")
    print(f"Client: {domain_id}")
    print(f"Train X: {X_train.shape}")
    print(f"Train Y: {Y_train.shape}")
    print(f"Validation X: {X_val.shape}")
    print(f"Validation Y: {Y_val.shape}")
    print(f"F_in: {F_in}")
    print(f"F_out: {F_out}")

    return train_loader, val_loader, F_in, F_out