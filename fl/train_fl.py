
from __future__ import annotations

import argparse
import sys
from collections import OrderedDict
from pathlib import Path

# Project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Add project root to Python path
sys.path.insert(0, str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import flwr as fl
import numpy as np
import torch

from fl.client import TrafficClient, load_data
from fl.model import create_model
from fl.server import build_strategy
from dashboard.state_writer import ensure_dashboard_running, record_fl_round, update_pipeline_status


def main():

    parser = argparse.ArgumentParser(
        description="Federated Learning for Traffic Prediction"
    )

    parser.add_argument(
        "--rounds",
        type=int,
        default=20,
        help="Number of FL rounds"
    )

    parser.add_argument(
        "--strategy",
        type=str,
        default="fedadam",
        choices=["fedavg", "fedadam"],
        help="Federated optimization strategy"
    )

    parser.add_argument(
        "--topology",
        type=str,
        default="geant",
        choices=["geant", "abilene", "nsfnet"],
        help="Target topology"
    )

    parser.add_argument(
        "--data_dir",
        type=str,
        default=None,
        help="Directory containing processed data"
    )

    parser.add_argument(
        "--model_save_path",
        type=str,
        default=None,
        help="Path to save global model"
    )

    parser.add_argument(
        "--dashboard_port",
        type=int,
        default=8050,
        help="Port for realtime network dashboard (default: 8050)"
    )

    parser.add_argument(
        "--no_dashboard",
        action="store_true",
        help="Disable auto-starting the realtime web dashboard"
    )

    parser.add_argument(
        "--no_browser",
        action="store_true",
        help="Do not auto-open browser window when starting dashboard"
    )

    args = parser.parse_args()

    # Number of FL clients
    NUM_CLIENTS = 3

    # Dataset directory
    if args.data_dir is not None:
        data_dir = Path(args.data_dir)
    else:
        data_dir = PROJECT_ROOT / "data"

    # Global model save path
    if args.model_save_path is not None:
        model_save_path = Path(args.model_save_path)
    else:
        model_save_path = (
            PROJECT_ROOT
            / "models"
            / f"fl_global_model_{args.topology}_{args.strategy}.pt"
        )

    model_save_path.parent.mkdir(parents=True, exist_ok=True)

    dataset_name = args.topology.upper()

    print("=" * 60)
    print("FEDERATED LEARNING - TRAFFIC PREDICTION")
    print("=" * 60)

    print(f"Topology: {dataset_name}")
    print(f"Strategy: {args.strategy.upper()}")
    print(f"Number of clients: {NUM_CLIENTS}")
    print(f"Number of rounds: {args.rounds}")
    print(f"Data directory: {data_dir}")
    print(f"Model save path: {model_save_path}")

    # Publish initial FL state and auto-launch Realtime Dashboard right at FL training start
    record_fl_round(
        topology=args.topology,
        strategy=args.strategy,
        current_round=0,
        total_rounds=args.rounds,
        reset_history=True,
    )
    if not args.no_dashboard:
        ensure_dashboard_running(
            port=args.dashboard_port,
            open_browser=not args.no_browser,
            topology=args.topology,
        )

    # Load Client 1 to determine feature dimension
    _, _, F_in, F_out = load_data(
        domain_id=1,
        dataset_name=dataset_name,
        data_dir=str(data_dir),
        batch_size=32
    )

    print(f"Input features: {F_in}")
    print(f"Output features: {F_out}")

    # Flower Client function
    def client_fn(cid: str) -> fl.client.Client:

        # Flower CID: 0, 1, 2
        # Dataset Client ID: 1, 2, 3
        domain_id = int(cid) + 1

        train_loader, val_loader, f_in, f_out = load_data(
            domain_id=domain_id,
            dataset_name=dataset_name,
            data_dir=str(data_dir),
            batch_size=32
        )

        if f_in != F_in or f_out != F_out:
            raise ValueError(
                f"Client {domain_id} has dimensions "
                f"F_in={f_in}, F_out={f_out}, "
                f"but global model expects "
                f"F_in={F_in}, F_out={F_out}"
            )

        model = create_model(
            f_in=f_in,
            f_out=f_out
        )

        client = TrafficClient(
            domain_id=domain_id,
            model=model,
            train_loader=train_loader,
            val_loader=val_loader
        )

        return client.to_client()

    # Build FL strategy
    strategy = build_strategy(
        num_rounds=args.rounds,
        num_clients=NUM_CLIENTS,
        model_save_path=str(model_save_path),
        f_in=F_in,
        f_out=F_out,
        strategy_type=args.strategy,
        topology=args.topology,
    )

    # Start Flower simulation
    try:

        import ray

        print("\nStarting Flower simulation...")

        fl.simulation.start_simulation(
            client_fn=client_fn,
            num_clients=NUM_CLIENTS,
            config=fl.server.ServerConfig(
                num_rounds=args.rounds
            ),
            strategy=strategy,
            client_resources={
                "num_cpus": 1,
                "num_gpus": 0
            }
        )

    except (ImportError, RuntimeError, OSError) as e:

        print(
            f"\nFlower simulation unavailable: {e}"
        )

        print("Using synchronous FL runner...")

        run_local_fl(
            rounds=args.rounds,
            num_clients=NUM_CLIENTS,
            data_dir=str(data_dir),
            dataset_name=dataset_name,
            model_save_path=str(model_save_path),
            f_in=F_in,
            f_out=F_out,
            strategy_type=args.strategy
        )

    print("\nFederated Learning completed!")


def run_local_fl(
    rounds: int,
    num_clients: int,
    data_dir: str,
    dataset_name: str,
    model_save_path: str,
    f_in: int,
    f_out: int,
    strategy_type: str = "fedadam"
) -> None:

    print(
        f"\nRunning {strategy_type.upper()} "
        f"for {rounds} rounds across {num_clients} clients..."
    )

    # Initialize global model
    global_model = create_model(f_in=f_in, f_out=f_out)

    global_params = [
        val.detach().cpu().numpy()
        for val in global_model.state_dict().values()
    ]

    # FedAdam hyperparameters
    eta = 1e-3
    beta_1 = 0.9
    beta_2 = 0.99
    tau = 1e-5

    # Server optimizer states
    m_moments = [
        np.zeros_like(p)
        for p in global_params
    ]

    v_moments = [
        np.zeros_like(p)
        for p in global_params
    ]

    # Initialize 3 FL clients
    clients = []

    for client_id in range(1, num_clients + 1):

        train_loader, val_loader, client_f_in, client_f_out = load_data(
            domain_id=client_id,
            dataset_name=dataset_name,
            data_dir=data_dir,
            batch_size=32
        )

        if client_f_in != f_in or client_f_out != f_out:
            raise ValueError(
                f"Client {client_id}: "
                f"Expected F_in={f_in}, F_out={f_out}, "
                f"got F_in={client_f_in}, F_out={client_f_out}"
            )

        model = create_model(f_in=client_f_in, f_out=client_f_out)

        client = TrafficClient(
            domain_id=client_id,
            model=model,
            train_loader=train_loader,
            val_loader=val_loader
        )

        clients.append(client)

        print(f"Client {client_id} initialized successfully.")

    # Evaluate Round 0 baseline loss immediately so Dashboard displays an initial point right away
    init_losses = []
    for client in clients:
        c_loss, _, _ = client.evaluate(global_params, {})
        init_losses.append(c_loss)
    init_avg_loss = float(np.mean(init_losses))
    record_fl_round(
        topology=dataset_name.lower(),
        strategy=strategy_type,
        current_round=0,
        total_rounds=rounds,
        mean_val_loss=init_avg_loss,
        client_losses=init_losses,
        message=f"[{dataset_name}] Round 0/{rounds} (Khởi tạo) | Initial Val Loss: {init_avg_loss:.6f}",
        reset_history=True,
    )

    # Federated training
    for r in range(1, rounds + 1):

        client_weights = []
        total_samples = 0

        # Local training
        for c_idx, client in enumerate(clients, start=1):
            update_pipeline_status(
                stage="FL_TRAINING",
                topology=dataset_name.lower(),
                message=(
                    f"[{dataset_name}] FL Round {r}/{rounds} ({strategy_type.upper()}): "
                    f"Client {c_idx}/{num_clients} đang train local..."
                ),
            )

            weights, num_samples, _ = client.fit(
                global_params,
                {
                    "local_epochs": 5,
                    "lr": 1e-3,
                    "round": r
                }
            )

            client_weights.append(
                (weights, num_samples)
            )

            total_samples += num_samples

        # Server aggregation
        if total_samples > 0:

            if strategy_type.lower() == "fedadam":

                # Calculate weighted model updates
                delta_params = []

                for idx in range(len(global_params)):

                    weighted_update = sum(
                        (weights[idx] - global_params[idx])
                        * (num_samples / total_samples)
                        for weights, num_samples in client_weights
                    )

                    delta_params.append(weighted_update)

                # FedAdam server update
                new_params = []

                for idx in range(len(global_params)):

                    delta = delta_params[idx]

                    m_moments[idx] = (
                        beta_1 * m_moments[idx]
                        + (1.0 - beta_1) * delta
                    )

                    v_moments[idx] = (
                        beta_2 * v_moments[idx]
                        + (1.0 - beta_2) * (delta ** 2)
                    )

                    step = (
                        eta * m_moments[idx]
                        / (np.sqrt(v_moments[idx]) + tau)
                    )

                    new_params.append(
                        global_params[idx] + step
                    )

                global_params = new_params

            else:

                # FedAvg aggregation
                new_params = []

                for idx in range(len(global_params)):

                    weighted_average = sum(
                        weights[idx] * (num_samples / total_samples)
                        for weights, num_samples in client_weights
                    )

                    new_params.append(weighted_average)

                global_params = new_params

        # Evaluate global model on client validation sets
        eval_losses = []

        for client in clients:

            loss, _, _ = client.evaluate(
                global_params,
                {}
            )

            eval_losses.append(loss)

        avg_loss = float(np.mean(eval_losses))

        record_fl_round(
            topology=dataset_name.lower(),
            strategy=strategy_type,
            current_round=r,
            total_rounds=rounds,
            mean_val_loss=avg_loss,
            client_losses=eval_losses,
        )

        print(
            f"Round {r}/{rounds} "
            f"[{strategy_type.upper()}] "
            f"- Mean Validation Loss: {avg_loss:.6f}",
            flush=True
        )

    # Save global model
    state_dict = OrderedDict(
        (
            key,
            torch.as_tensor(value)
        )
        for key, value in zip(
            global_model.state_dict().keys(),
            global_params,
            strict=True
        )
    )

    global_model.load_state_dict(state_dict)

    model_save_path = Path(model_save_path)
    model_save_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.save(
        global_model.state_dict(),
        model_save_path
    )

    print(
        f"\nGlobal model saved to: {model_save_path}",
        flush=True
    )


if __name__ == "__main__":
    main()
