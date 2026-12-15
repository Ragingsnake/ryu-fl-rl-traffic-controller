
from __future__ import annotations

import os
from collections import OrderedDict
from pathlib import Path

import flwr as fl
import numpy as np
import torch

from fl.model import create_model
from dashboard.state_writer import record_fl_round


def get_initial_parameters(
    f_in: int,
    f_out: int
) -> fl.common.Parameters:
    """Create initial model parameters."""

    model = create_model(
        f_in=f_in,
        f_out=f_out
    )

    ndarrays = [
        tensor.detach().cpu().numpy()
        for tensor in model.state_dict().values()
    ]

    return fl.common.ndarrays_to_parameters(ndarrays)


class SaveModelStrategy(fl.server.strategy.FedAvg):
    """FedAvg strategy with global model checkpoint saving."""

    def __init__(
        self,
        model_save_path: str,
        f_in: int,
        f_out: int,
        *args,
        topology: str = "geant",
        num_rounds: int = 20,
        **kwargs
    ):
        super().__init__(*args, **kwargs)

        self.model_save_path = model_save_path
        self.f_in = f_in
        self.f_out = f_out
        self.topology = topology
        self.num_rounds = num_rounds

    def aggregate_fit(
        self,
        server_round: int,
        results,
        failures
    ):
        aggregated_parameters, aggregated_metrics = (
            super().aggregate_fit(
                server_round,
                results,
                failures
            )
        )

        if aggregated_parameters is not None:
            aggregated_ndarrays = (
                fl.common.parameters_to_ndarrays(
                    aggregated_parameters
                )
            )

            save_dir = os.path.dirname(
                self.model_save_path
            )

            if save_dir:
                os.makedirs(save_dir, exist_ok=True)

            model = create_model(
                f_in=self.f_in,
                f_out=self.f_out
            )

            params_dict = zip(
                model.state_dict().keys(),
                aggregated_ndarrays,
                strict=True
            )

            state_dict = OrderedDict({
                key: torch.as_tensor(value)
                for key, value in params_dict
            })

            model.load_state_dict(
                state_dict,
                strict=True
            )

            torch.save(
                model.state_dict(),
                self.model_save_path
            )

            print(
                f"Round {server_round}: "
                f"Global model saved to {self.model_save_path}"
            )

        return aggregated_parameters, aggregated_metrics

    def aggregate_evaluate(self, server_round: int, results, failures):
        loss_aggregated, metrics_aggregated = super().aggregate_evaluate(server_round, results, failures)
        if loss_aggregated is not None:
            client_losses = [float(eval_res.loss) for _, eval_res in results]
            record_fl_round(
                topology=self.topology,
                strategy="fedavg",
                current_round=server_round,
                total_rounds=self.num_rounds,
                mean_val_loss=float(loss_aggregated),
                client_losses=client_losses,
            )
        return loss_aggregated, metrics_aggregated


class SaveModelFedAdamStrategy(fl.server.strategy.FedAdam):
    """FedAdam strategy with global model checkpoint saving."""

    def __init__(
        self,
        model_save_path: str,
        f_in: int,
        f_out: int,
        *args,
        topology: str = "geant",
        num_rounds: int = 20,
        **kwargs
    ):
        super().__init__(*args, **kwargs)

        self.model_save_path = model_save_path
        self.f_in = f_in
        self.f_out = f_out
        self.topology = topology
        self.num_rounds = num_rounds

    def aggregate_fit(
        self,
        server_round: int,
        results,
        failures
    ):
        aggregated_parameters, aggregated_metrics = (
            super().aggregate_fit(
                server_round,
                results,
                failures
            )
        )

        if aggregated_parameters is not None:
            aggregated_ndarrays = (
                fl.common.parameters_to_ndarrays(
                    aggregated_parameters
                )
            )

            save_dir = os.path.dirname(
                self.model_save_path
            )

            if save_dir:
                os.makedirs(save_dir, exist_ok=True)

            model = create_model(
                f_in=self.f_in,
                f_out=self.f_out
            )

            params_dict = zip(
                model.state_dict().keys(),
                aggregated_ndarrays,
                strict=True
            )

            state_dict = OrderedDict({
                key: torch.as_tensor(value)
                for key, value in params_dict
            })

            model.load_state_dict(
                state_dict,
                strict=True
            )

            torch.save(
                model.state_dict(),
                self.model_save_path
            )

            print(
                f"Round {server_round}: "
                f"Global FedAdam model saved to {self.model_save_path}"
            )

        return aggregated_parameters, aggregated_metrics

    def aggregate_evaluate(self, server_round: int, results, failures):
        loss_aggregated, metrics_aggregated = super().aggregate_evaluate(server_round, results, failures)
        if loss_aggregated is not None:
            client_losses = [float(eval_res.loss) for _, eval_res in results]
            record_fl_round(
                topology=self.topology,
                strategy="fedadam",
                current_round=server_round,
                total_rounds=self.num_rounds,
                mean_val_loss=float(loss_aggregated),
                client_losses=client_losses,
            )
        return loss_aggregated, metrics_aggregated


def build_strategy(
    num_rounds: int,
    num_clients: int = 3,
    model_save_path: str = "models/fl_global_model.pt",
    f_in: int = 24,
    f_out: int = 24,
    strategy_type: str = "fedadam",
    topology: str = "geant",
) -> fl.server.strategy.Strategy:
    """Build FedAvg or FedAdam strategy."""

    def fit_config(server_round: int):
        return {
            "local_epochs": 5,
            "lr": 1e-3,
            "round": server_round
        }

    initial_parameters = get_initial_parameters(
        f_in=f_in,
        f_out=f_out
    )

    common_args = {
        "model_save_path": model_save_path,
        "f_in": f_in,
        "f_out": f_out,
        "topology": topology,
        "num_rounds": num_rounds,
        "fraction_fit": 1.0,
        "fraction_evaluate": 1.0,
        "min_fit_clients": num_clients,
        "min_evaluate_clients": num_clients,
        "min_available_clients": num_clients,
        "on_fit_config_fn": fit_config
    }

    if strategy_type.lower() == "fedadam":
        return SaveModelFedAdamStrategy(
            **common_args,
            initial_parameters=initial_parameters,
            eta=1e-3,
            eta_l=1e-3,
            beta_1=0.9,
            beta_2=0.99,
            tau=1e-5
        )

    return SaveModelStrategy(
        **common_args,
        initial_parameters=initial_parameters
    )
