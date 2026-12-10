
# fl/inference.py

import argparse
from pathlib import Path

import numpy as np
import torch

from fl.model import create_model
from fl.export_prediction import export_prediction


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def run_inference(
    client_id,
    model_round,
    model_path,
    data_dir="data",
    dataset_name="GEANT",
    output_dir="output/predictions",
    prediction_time=None
):
    """
    Client nạp Global Model và thực hiện dự đoán.

    Dữ liệu kiểm tra hiện tại lấy từ mẫu cuối cùng của x_val.
    """

    # Đường dẫn dữ liệu của Client
    data_path = (
        Path(data_dir)
        / dataset_name.upper()
        / f"client_{client_id}.npz"
    )

    if not data_path.is_absolute():
        data_path = PROJECT_ROOT / data_path

    if not data_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy dữ liệu: {data_path}"
        )

    # Đọc dữ liệu đầu vào
    with np.load(data_path) as data:
        X_val = data["x_val"].astype(np.float32)
        Y_val = data["y_val"].astype(np.float32)

    if len(X_val) == 0:
        raise ValueError("X_val không có dữ liệu.")

    # Lấy một cửa sổ dữ liệu lịch sử
    input_window = X_val[-1]

    f_in = input_window.shape[-1]
    f_out = Y_val.shape[-1]

    # Khởi tạo đúng kiến trúc LSTM đã huấn luyện
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = create_model(
        f_in=f_in,
        f_out=f_out
    ).to(device)

    # Nạp Global Model từ FL Server
    model_path = Path(model_path)

    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path

    if not model_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy Global Model: {model_path}"
        )

    state_dict = torch.load(
        model_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(state_dict, strict=True)
    model.eval()

    # Thực hiện inference
    X = torch.tensor(
        input_window,
        dtype=torch.float32
    ).unsqueeze(0).to(device)

    with torch.no_grad():
        prediction = model(X)

    prediction = prediction.squeeze(0).cpu().numpy()

    print(f"Client ID: {client_id}")
    print(f"Input shape: {tuple(X.shape)}")
    print(f"Output shape: {prediction.shape}")

    # Xuất kết quả
    return export_prediction(
        prediction=prediction,
        client_id=client_id,
        model_round=model_round,
        output_dir=PROJECT_ROOT / output_dir,
        prediction_time=prediction_time
    )


def main():
    parser = argparse.ArgumentParser(
        description="Global LSTM Inference"
    )

    parser.add_argument(
        "--client_id",
        type=int,
        required=True
    )

    parser.add_argument(
        "--model_round",
        type=int,
        required=True
    )

    parser.add_argument(
        "--topology",
        type=str,
        default="geant",
        choices=["geant", "abilene"]
    )

    parser.add_argument(
        "--data_dir",
        type=str,
        default="data"
    )

    parser.add_argument(
        "--model_path",
        type=str,
        default=None
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="output/predictions"
    )

    parser.add_argument(
        "--prediction_time",
        type=str,
        default=None
    )

    args = parser.parse_args()

    if args.model_path is None:
        model_path = (
            PROJECT_ROOT
            / "models"
            / f"fl_global_model_{args.topology}_fedadam.pt"
        )
    else:
        model_path = Path(args.model_path)

    run_inference(
        client_id=args.client_id,
        model_round=args.model_round,
        model_path=model_path,
        data_dir=args.data_dir,
        dataset_name=args.topology,
        output_dir=args.output_dir,
        prediction_time=args.prediction_time
    )


if __name__ == "__main__":
    main()
