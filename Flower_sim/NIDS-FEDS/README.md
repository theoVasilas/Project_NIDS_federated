# NIDS-FEDS Flower Simulation

This directory contains the Flower federated learning application for training a
binary Network Intrusion Detection System (NIDS) classifier with PyTorch. The
simulation uses two clients, each representing a different intrusion-detection
dataset, and trains one shared global MLP model without exchanging raw data.

## What This App Does

- Trains a federated PyTorch MLP with Flower `ClientApp` and `ServerApp`.
- Uses two client partitions:
  - client `0`: CSE-CIC-IDS2018 latent/PCA features
  - client `1`: UNSW-NB15 latent/PCA features
- Aggregates model updates with a custom FedAvg strategy.
- Evaluates the global model on a centralized balanced test set.
- Saves metrics, checkpoints, W&B logs, and the final global model.

## Project Files

```text
NIDS-FEDS/
|-- fed_project/
|   |-- client_app.py   # Flower client training and validation logic
|   |-- server_app.py   # Flower server entry point and global evaluation
|   |-- strategy.py     # Custom FedAvg strategy with logging/checkpointing
|   `-- task.py         # MLP model, dataset loading, train/evaluate helpers
|-- datasets/           # Expected local dataset files, not committed
|-- outputs/            # Per-run metrics, configs, and best checkpoints
|-- results/            # Appended global classification reports
|-- wandb/              # Local Weights & Biases run data
|-- final_model.pt      # Final global model state dict
|-- pyproject.toml      # Flower app configuration and dependencies
`-- README.md
```

## Main Components

### `fed_project/task.py`

Defines the machine-learning pieces used by both server and clients:

- `MLP`: a feed-forward neural network for binary classification.
- `CLIENT_DATASETS`: maps Flower client IDs to local `.npz` dataset files.
- `load_data`: loads one client dataset and creates train/validation loaders.
- `load_centralized_dataset`: combines balanced test samples from both clients.
- `train`: trains the model locally with Adam and cross-entropy loss.
- `evaluate`: returns loss, accuracy, confusion matrix, and classification report.
- `create_run_dir`: creates timestamped output folders and saves run config.

The current model expects `input_dim=31`, so the `.npz` files must contain
feature arrays with 31 columns.

### `fed_project/client_app.py`

Defines the Flower `ClientApp` behavior:

- Receives global model weights from the server.
- Loads the local dataset based on `partition-id`.
- Trains locally for `local-epochs`.
- Returns updated model weights plus local training metrics.
- Evaluates the received model on the local validation split.

### `fed_project/server_app.py`

Defines the Flower `ServerApp` behavior:

- Reads Flower run configuration from `pyproject.toml`.
- Initializes the global MLP model.
- Starts the custom federated averaging strategy.
- Runs centralized evaluation after each round.
- Writes classification reports to `results/metrics.json`.
- Saves the final global model to `final_model.pt`.

### `fed_project/strategy.py`

Extends Flower's `FedAvg` strategy with project-specific functionality:

- Logs metrics to Weights & Biases under the `FLOWER-NIDS` project.
- Saves round metrics to `outputs/<date>/<time>/results.json`.
- Saves `run_config.json` for reproducibility.
- Tracks the best global accuracy.
- Saves a checkpoint when a new best global model is found.
- Reduces learning rate by half at round 5.

## Dataset Format

By default, `task.py` expects PCA latent-feature files in:

```text
datasets/PCA_laten/
|-- cse_cic_ids_train_pca.npz
|-- cse_cic_ids_test_pca.npz
|-- unsw_nb15_train_pca.npz
`-- unsw_nb15_test_pca.npz
```

Each `.npz` file must contain:

- `X`: feature matrix, currently expected shape `(n_samples, 31)`
- `y`: binary labels, expected values `0` and `1`

There is also an Autoencoder dataset mapping commented out in `task.py`. To use
those files instead, switch `CLIENT_DATASETS` to the `datasets/AE_laten/` paths
and make sure the model input dimension matches the feature count.

## Installation

From this directory:

```bash
cd Flower_sim/NIDS-FEDS
pip install -e .
```

The main dependencies are configured in `pyproject.toml`:

- `flwr[simulation]`
- `torch`
- `torchvision`
- `wandb`

## Running the Simulation

Run the Flower simulation from inside `Flower_sim/NIDS-FEDS`:

```bash
# Check the current federation configuration
flwr federation list --federation="@none/default"

# Set the number of virtual supernodes to 2 (if not already configured)
flwr federation simulation-config --num-supernodes=2

# Run the simulation
flwr run .
```

The default run configuration is in `pyproject.toml`:

```toml
num-server-rounds = 2
fraction-evaluate = 1.0
local-epochs = 1
learning-rate = 0.0001
batch-size = 1024
```

You can change these values in `pyproject.toml` before running.

## Outputs

After a run, the app can create or update:

- `final_model.pt`: final global model weights from the last round.
- `outputs/<date>/<time>/run_config.json`: configuration used for the run.
- `outputs/<date>/<time>/results.json`: train/evaluation metrics per round.
- `outputs/<date>/<time>/model_state_acc_*_round_*.pth`: best-model checkpoints.
- `results/metrics.json`: appended centralized classification reports.
- `wandb/`: local Weights & Biases logs.

## Notes

- The code uses CUDA automatically when available, otherwise CPU.
- `PROJECT_ROOT` in `task.py` is currently an absolute local path. If the project
  is moved to another machine, update it or replace it with a relative path.
- W&B logging starts automatically in `CustomFedAvg.start`. If you do not want to
  log online, run W&B in offline mode before starting the simulation:

```bash
wandb offline
```
