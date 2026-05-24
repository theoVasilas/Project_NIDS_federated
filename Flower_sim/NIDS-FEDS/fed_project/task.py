import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

from pathlib import Path
PROJECT_ROOT = Path("C:/Users/Alligator/Documents/Projects/Project_Net_intrusion_Detect/Flower_sim/NIDS-FEDS")
import os
import json
from datetime import datetime
from flwr.common.typing import UserConfig

class MLP(nn.Module):
    def __init__(self, input_dim=32, num_classes=2):
        super().__init__()

        self.model = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.3),

            nn.Linear(64, 32),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.2),

            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        return self.model(x)


CLIENT_DATASETS = {
    0: {
        "train": PROJECT_ROOT / "datasets/AE_laten/cse_cic_ids_train_autoencoded.npz",
        "test": PROJECT_ROOT / "datasets/AE_laten/cse_cic_ids_test_autoencoded.npz",
    },
    1: {
        "train":  PROJECT_ROOT / "datasets/AE_laten/unsw_nb15_train_autoencoded.npz",
        "test":  PROJECT_ROOT / "datasets/AE_laten/unsw_nb15_test_autoencoded.npz",
    }
}

# CLIENT_DATASETS = {
#     0: {
#         "train": PROJECT_ROOT / "datasets/PCA_laten/cse_cic_ids_train_pca.npz",
#         "test": PROJECT_ROOT / "datasets/PCA_laten/cse_cic_ids_test_pca.npz",
#     },
#     1: {
#         "train":  PROJECT_ROOT / "datasets/PCA_laten/unsw_nb15_train_pca.npz",
#         "test":  PROJECT_ROOT / "datasets/PCA_laten/unsw_nb15_test_pca.npz",
#     }
# }


def load_data(partition_id, batch_size):
    
    print("loading data for partition:", partition_id)
    paths = CLIENT_DATASETS[partition_id]

    train_data = np.load(str(paths["train"]))
    test_data = np.load(str(paths["test"]))

    X_train_np = train_data["X"]
    y_train_np = train_data["y"]

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train_np,
        y_train_np,
        test_size=0.2,
        random_state=42,
        stratify=y_train_np
    )

    X_train = torch.tensor(X_tr, dtype=torch.float32)
    y_train = torch.tensor(y_tr, dtype=torch.long)

    X_val = torch.tensor(X_val, dtype=torch.float32)
    y_val = torch.tensor(y_val, dtype=torch.long)

    trainloader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=batch_size,
        shuffle=True
    )

    valloader = DataLoader(
        TensorDataset(X_val, y_val),
        batch_size=batch_size,
        shuffle=False
    )

    return trainloader, valloader


def load_centralized_dataset(batch_size):
    X_list = []
    y_list = []

    for client_id in CLIENT_DATASETS:
        test_data = np.load(CLIENT_DATASETS[client_id]["test"])
        X = test_data["X"]
        y = test_data["y"]

        X_list.append(X)
        y_list.append(y)

    min_size = min(len(x) for x in X_list)

    X_balanced = []
    y_balanced = []

    for X, y in zip(X_list, y_list):
        idx = np.random.choice(len(X), min_size, replace=False)

        X_balanced.append(X[idx])
        y_balanced.append(y[idx])

    X_test = np.concatenate(X_balanced, axis=0)
    y_test = np.concatenate(y_balanced, axis=0)

    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_test = torch.tensor(y_test, dtype=torch.long)

    testloader = DataLoader(
        TensorDataset(X_test, y_test),
        batch_size=batch_size,
        shuffle=False
    )

    return testloader


def train(net, trainloader, epochs, lr, device):
    net.to(device)

    criterion = torch.nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)

    net.train()
    running_loss = 0.0

    for _ in range(epochs):
        for X, y in trainloader:
            # print("batchsize:", X.shape[0])
            X = X.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            y = y.view(-1).long()
            loss = criterion(net(X), y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

    avg_trainloss = running_loss / (epochs * len(trainloader))
    return avg_trainloss


def evaluate(net, loader, device):
    net.to(device)

    criterion = torch.nn.CrossEntropyLoss()
    net.eval()

    correct, loss = 0, 0.0
    y_true_all = []
    y_pred_all = []

    with torch.no_grad():
        for X, y in loader:
            X = X.to(device)
            y = y.to(device)

            outputs = net(X)
            y = y.view(-1)
            loss += criterion(outputs, y).item()

            preds = torch.max(outputs, 1)[1]
            correct += (preds == y).sum().item()
            y_true_all.extend(y.cpu().numpy())
            y_pred_all.extend(preds.cpu().numpy())

    accuracy = correct / len(loader.dataset)
    loss = loss / len(loader)

    cm = confusion_matrix(y_true_all, y_pred_all)
    cl_report = classification_report(y_true_all, y_pred_all, output_dict=True)

    return loss, accuracy, cm, cl_report

def create_run_dir(config: UserConfig) -> tuple[Path, str]:
    """Create a directory where to save results from this run."""
    # Create output directory given current timestamp
    current_time = datetime.now()
    run_dir = current_time.strftime("%Y-%m-%d/%H-%M-%S")
    # Save path is based on the current directory
    save_path = Path.cwd() / f"outputs/{run_dir}"
    save_path.mkdir(parents=True, exist_ok=False)

    # Save run config as json
    with open(f"{save_path}/run_config.json", "w", encoding="utf-8") as fp:
        json.dump(config, fp)

    return save_path, run_dir