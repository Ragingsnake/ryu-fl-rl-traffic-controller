
from __future__ import annotations

import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(
        encoding="utf-8",
        errors="replace"
    )

sys.path.insert(
    0,
    str(Path(__file__).resolve().parent.parent)
)

import numpy as np
import pandas as pd
import torch

from fl.data_utils import resolve_dataset_dir
from fl.model import create_model


def compute_metrics(y_true, y_pred):
    """Calculate MAE, RMSE, MAPE and R2."""

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"Shape mismatch: "
            f"y_true={y_true.shape}, "
            f"y_pred={y_pred.shape}"
        )

    y_true_flat = y_true.reshape(
        -1, y_true.shape[-1]
    )

    y_pred_flat = y_pred.reshape(
        -1, y_pred.shape[-1]
    )

    mae = np.mean(
        np.abs(y_true_flat - y_pred_flat),
        axis=0
    )

    rmse = np.sqrt(
        np.mean(
            (y_true_flat - y_pred_flat) ** 2,
            axis=0
        )
    )

    mape = np.mean(
        np.abs(y_true_flat - y_pred_flat)
        / (np.abs(y_true_flat) + 1e-6),
        axis=0
    ) * 100

    ss_res = np.sum(
        (y_true_flat - y_pred_flat) ** 2,
        axis=0
    )

    ss_tot = np.sum(
        (
            y_true_flat
            - np.mean(y_true_flat, axis=0)
        ) ** 2,
        axis=0
    )

    r2 = 1 - (
        ss_res / (ss_tot + 1e-10)
    )

    return mae, rmse, mape, r2


def evaluate_client(
    model,
    X_test,
    Y_test,
    batch_size=64
):
    """Run Global LSTM inference on test data."""

    model.eval()

    predictions = []

    with torch.no_grad():
        for i in range(0, len(X_test), batch_size):

            batch_x = torch.as_tensor(
                X_test[i:i + batch_size],
                dtype=torch.float32
            )

            batch_pred = model(batch_x)

            predictions.append(
                batch_pred.cpu().numpy()
            )

    Y_pred = np.concatenate(
        predictions,
        axis=0
    )

    metrics = compute_metrics(
        Y_test,
        Y_pred
    )

    return metrics, Y_pred


def save_predictions(
    Y_pred,
    topology,
    client_id,
    output_root
):
    """Save Global LSTM predictions into separate CSV files."""

    label_names = ["TM", "U", "B", "D", "L"]

    if Y_pred.shape[1] % len(label_names) != 0:
        raise ValueError(
            f"Output dimension {Y_pred.shape[1]} "
            f"cannot be divided into 5 label groups."
        )

    num_od = Y_pred.shape[1] // len(label_names)

    output_dir = (
        Path(output_root)
        / "predictions"
        / topology.upper()
        / f"client_{client_id}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    for i, label_name in enumerate(label_names):

        start = i * num_od
        end = (i + 1) * num_od

        predicted_values = Y_pred[:, start:end]

        columns = [
            f"{label_name}_{j + 1}"
            for j in range(num_od)
        ]

        df = pd.DataFrame(
            predicted_values,
            columns=columns
        )

        output_file = (
            output_dir
            / f"{label_name}_pred.csv"
        )

        df.to_csv(
            output_file,
            index=False
        )

        print(
            f"Saved {label_name} predictions: {output_file}"
        )


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Evaluate Federated Learning Model"
    )

    parser.add_argument(
        "--topology",
        type=str,
        default="GEANT",
        choices=["GEANT", "Abilene", "NSFNET"],
        help="Network topology"
    )

    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="Path to global model checkpoint"
    )

    parser.add_argument(
        "--results_csv",
        type=str,
        default=None,
        help="Output CSV path"
    )

    args = parser.parse_args()

    base_path = Path(__file__).resolve().parent.parent

    data_dir = resolve_dataset_dir(base_path / "data", args.topology)

    if args.model_path:
        model_path = Path(args.model_path)

        if not model_path.is_absolute():
            model_path = base_path / model_path
    else:
        model_path = (
            base_path
            / "models"
            / f"fl_global_model_{args.topology.lower()}_fedadam.pt"
        )

    results_dir = base_path / "results"

    results_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    if args.results_csv:
        out_csv = Path(args.results_csv)

        if not out_csv.is_absolute():
            out_csv = base_path / out_csv
    else:
        out_csv = (
            results_dir
            / f"fl_prediction_metrics_{args.topology.lower()}.csv"
        )

    print("=" * 60)
    print(
        f"FL MODEL EVALUATION: {args.topology.upper()}"
    )
    print("=" * 60)

    if not model_path.exists():
        print(
            f"Model checkpoint not found: {model_path}"
        )
        return

    # Load test data from client 1 to determine dimensions.
    first_client_path = data_dir / "client_1.npz"

    if not first_client_path.exists():
        print(
            f"Dataset not found: {first_client_path}"
        )
        return

    with np.load(first_client_path) as data:
        f_in = data["x_test"].shape[-1]
        f_out = data["y_test"].shape[-1]

    print(f"Input features : {f_in}")
    print(f"Output features: {f_out}")

    # Create Global LSTM with the same dimensions as training.
    model = create_model(
        f_in=f_in,
        f_out=f_out
    )

    state_dict = torch.load(
        model_path,
        map_location="cpu"
    )

    model.load_state_dict(
        state_dict,
        strict=True
    )

    model.eval()

    print(f"Loaded Global LSTM: {model_path}")

    results_list = []

    for client_id in range(1, 4):

        client_path = (
            data_dir
            / f"client_{client_id}.npz"
        )

        if not client_path.exists():
            print(
                f"Client {client_id} dataset not found. Skipping."
            )
            continue

        with np.load(client_path) as data:
            X_test = data["x_test"].astype(
                np.float32
            )

            Y_test = data["y_test"].astype(
                np.float32
            )

        if X_test.shape[-1] != f_in:
            raise ValueError(
                f"Client {client_id}: "
                f"Expected input dimension {f_in}, "
                f"got {X_test.shape[-1]}"
            )

        if Y_test.shape[-1] != f_out:
            raise ValueError(
                f"Client {client_id}: "
                f"Expected output dimension {f_out}, "
                f"got {Y_test.shape[-1]}"
            )

        # Get metrics and predictions from Global LSTM.
        (mae, rmse, mape, r2), Y_pred = evaluate_client(
            model,
            X_test,
            Y_test
        )

        print(
            f"\n--- Client {client_id} ---"
        )

        print(
            f"MAE : {np.mean(mae):.6f}"
        )

        print(
            f"RMSE: {np.mean(rmse):.6f}"
        )

        print(
            f"MAPE: {np.mean(mape):.4f}%"
        )

        print(
            f"R2  : {np.mean(r2):.6f}"
        )

        # Save separate prediction values from Global LSTM.
        save_predictions(
            Y_pred=Y_pred,
            topology=args.topology,
            client_id=client_id,
            output_root=results_dir
        )

        for feature_idx in range(f_out):

            results_list.append({
                "Topology": args.topology,
                "Client": client_id,
                "Feature_Idx": feature_idx,
                "MAE": mae[feature_idx],
                "RMSE": rmse[feature_idx],
                "MAPE": mape[feature_idx],
                "R2": r2[feature_idx]
            })

    if results_list:
        df = pd.DataFrame(results_list)

        out_csv.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        df.to_csv(
            out_csv,
            index=False
        )

        print("\n" + "=" * 60)
        print(f"Metrics saved to: {out_csv}")
        print("=" * 60)


if __name__ == "__main__":
    main()
