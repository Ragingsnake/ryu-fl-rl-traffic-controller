
# fl/export_prediction.py

import os
from pathlib import Path

import numpy as np
import pandas as pd


def export_prediction(
    prediction,
    client_id,
    model_round,
    output_dir="output/predictions",
    prediction_time=None
):
    """
    Xuất vector dự đoán của một FL Client thành CSV.

    prediction: vector có kích thước [f_out]
    prediction_time: thời điểm mà dự đoán hướng tới (nếu đã xác định)
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    prediction = np.asarray(prediction).reshape(-1)

    df = pd.DataFrame({
        "feature_index": np.arange(len(prediction)),
        "predicted_value": prediction
    })

    df.insert(0, "client_id", client_id)
    df.insert(1, "model_round", model_round)
    df.insert(2, "generated_at", pd.Timestamp.now())

    # Chỉ điền khi đã biết chính xác thời điểm dự đoán hướng tới
    df.insert(3, "prediction_time", prediction_time)

    output_file = (
        output_dir / f"predicted_client_{client_id}.csv"
    )

    # Ghi file tạm để tránh RL đọc phải file chưa ghi xong
    temp_file = output_file.with_suffix(".csv.tmp")

    df.to_csv(temp_file, index=False)
    os.replace(temp_file, output_file)

    print(f"[Inference] Client {client_id}: {output_file}")

    return str(output_file)
