import os
import json
import numpy as np

# =========================================================
# CONFIG
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

INPUT_DIRS = {
    "GEANT": os.path.join(BASE_DIR, "GEANT"),
    "Abilene": os.path.join(BASE_DIR, "Abilene"),
}

OUTPUT_ROOT = os.path.join(BASE_DIR, "processed_data_labeled")

NUM_CLIENTS = 3

# Các ngưỡng dưới đây áp dụng trên Traffic Matrix đã chuẩn hóa [0, 1].
# Đây là tham số mô phỏng, KHÔNG phải dung lượng link thực tế.
CAPACITY_NORM = 0.8

# Tham số mô hình ước lượng Delay và Packet Loss
BASE_DELAY_MS = 5.0
MAX_QUEUEING_DELAY_MS = 50.0
LOSS_THRESHOLD = 0.8
MAX_PACKET_LOSS = 0.05

EPSILON = 1e-8


# =========================================================
# GENERATE U, B, D, L LABELS
# =========================================================

def generate_network_labels(tm):
    """
    tm: Traffic Matrix đã chuẩn hóa, shape (samples, num_od)

    Trả về:
        U: Link/OD Utilization proxy
        B: Available Bandwidth proxy
        D: Estimated Delay (ms)
        L: Estimated Packet Loss Ratio
    """

    # Đảm bảo lưu lượng không âm
    traffic = np.maximum(tm, 0.0)

    # 1. Utilization
    utilization = traffic / CAPACITY_NORM
    utilization = np.clip(utilization, 0.0, 1.0)

    # 2. Available Bandwidth
    available_bandwidth = np.maximum(
        CAPACITY_NORM - traffic,
        0.0
    )

    # 3. Estimated Delay
    # Độ trễ tăng nhanh khi mức sử dụng tiến gần 100%
    queueing_delay = (
        MAX_QUEUEING_DELAY_MS
        * utilization
        / (1.0 - utilization + EPSILON)
    )

    delay = BASE_DELAY_MS + queueing_delay

    # Giới hạn độ trễ để tránh giá trị quá lớn
    delay = np.clip(
        delay,
        BASE_DELAY_MS,
        BASE_DELAY_MS + MAX_QUEUEING_DELAY_MS * 10
    )

    # 4. Estimated Packet Loss Ratio
    # Giả định mất gói bắt đầu tăng khi utilization vượt ngưỡng
    excess_utilization = np.maximum(
        utilization - LOSS_THRESHOLD,
        0.0
    )

    packet_loss = (
        excess_utilization
        / (1.0 - LOSS_THRESHOLD)
    ) * MAX_PACKET_LOSS

    packet_loss = np.clip(
        packet_loss,
        0.0,
        MAX_PACKET_LOSS
    )

    return (
        utilization.astype(np.float32),
        available_bandwidth.astype(np.float32),
        delay.astype(np.float32),
        packet_loss.astype(np.float32),
    )


# =========================================================
# ADD LABELS TO ONE CLIENT
# =========================================================

def process_client(input_path, output_path):
    print(f"\nProcessing: {input_path}")

    if not os.path.exists(input_path):
        print(f"[ERROR] File not found: {input_path}")
        return

    source = np.load(input_path, allow_pickle=True)

    # Giữ nguyên tất cả dữ liệu gốc
    output_data = {
        key: source[key]
        for key in source.files
    }

    label_info = {}

    # Xử lý các tập train, val, test
    for split in ["train", "val", "test"]:

        y_key = f"y_{split}"

        if y_key not in source.files:
            print(f"[WARNING] Missing {y_key}, skipped.")
            continue

        y_tm = source[y_key].astype(np.float32)

        # Đảm bảo y có dạng (samples, features)
        if y_tm.ndim != 2:
            raise ValueError(
                f"{y_key} must be 2D, got shape {y_tm.shape}"
            )

        # Tạo nhãn U, B, D, L
        U, B, D, L = generate_network_labels(y_tm)

        # Ghép nhãn theo thứ tự:
        # [TM, U, B, D, L]
        y_new = np.concatenate(
            [y_tm, U, B, D, L],
            axis=1
        )

        # Lưu Y mới, X giữ nguyên
        output_data[y_key] = y_new

        num_od = y_tm.shape[1]

        label_info[split] = {
            "num_samples": int(y_tm.shape[0]),
            "num_od": int(num_od),
            "output_features": int(y_new.shape[1]),
            "feature_order": ["TM", "U", "B", "D", "L"],
        }

        print(
            f"{split}: "
            f"TM={y_tm.shape}, "
            f"Y_new={y_new.shape}"
        )

    # Tạo thư mục đầu ra
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Lưu NPZ mới
    np.savez_compressed(
        output_path,
        **output_data
    )

    # Lưu metadata riêng cho client
    metadata_path = output_path.replace(".npz", "_labels.json")

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(
            label_info,
            f,
            indent=4,
            ensure_ascii=False
        )

    print(f"[OK] Saved: {output_path}")


# =========================================================
# PROCESS ALL 3 CLIENTS
# =========================================================

def process_dataset(dataset_name, input_dir):

    print("\n" + "=" * 60)
    print(f"DATASET: {dataset_name}")
    print("=" * 60)

    output_dir = os.path.join(
        OUTPUT_ROOT,
        dataset_name
    )

    for client_id in range(1, NUM_CLIENTS + 1):

        input_path = os.path.join(
            input_dir,
            f"client_{client_id}.npz"
        )

        output_path = os.path.join(
            output_dir,
            f"client_{client_id}.npz"
        )

        process_client(
            input_path,
            output_path
        )


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    for dataset_name, input_dir in INPUT_DIRS.items():

        process_dataset(
            dataset_name,
            input_dir
        )

    print("\nCompleted labeling all clients!")