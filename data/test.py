import numpy as np

path = "processed_data_labeled/GEANT/client_1.npz"

with np.load(path) as data:
    y = data["y_train"]

num_od = y.shape[-1] // 5

names = ["TM", "U", "B", "D", "L"]

for i, name in enumerate(names):
    values = y[:, i*num_od:(i+1)*num_od]

    print(f"\n{name}")
    print("Min :", values.min())
    print("Max :", values.max())
    print("Mean:", values.mean())
    print("Std :", values.std())