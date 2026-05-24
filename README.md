# Federated Learning for Network Intrusion Detection

This repository details a project on applying Federated Learning (FL) for Network Intrusion Detection (NIDS). The system leverages the Flower framework to train a global model across two distinct cyber-security datasets, CSE-CIC-IDS2018 and UNSW-NB15, without sharing the raw data. This approach addresses the challenge of data heterogeneity and privacy in building robust intrusion detection systems.

The project explores various stages, from data preprocessing and baseline model evaluation (RandomForest, SVM) to implementing a federated Multi-Layer Perceptron (MLP) model enhanced with an Autoencoder for feature extraction.

# RERPORT
[Cross-Dataset Feature Learning for
Network Intrusion Detection Systems]( https://drive.google.com/file/d/1jG_KZ5GE6fC4gSJPDW09_xDMKVvnzilY/view?usp=sharing )



## Key Features

*   **Data Preprocessing:** Jupyter notebooks for cleaning, feature engineering, and preparing the CSE-CIC-IDS2018 and UNSW-NB15 datasets.
*   **Baseline Modeling:** Exploratory notebooks demonstrating baseline performance using traditional ML models like RandomForest and SVM.
*   **Dimensionality Reduction:** Techniques including PCA and Autoencoders to create a reduced, effective feature space.
*   **Cross-Dataset Analysis:** Investigation into the performance degradation when a model trained on one dataset is tested on another, highlighting the need for advanced techniques like federated learning.
*   **Federated Learning with Flower:** A complete client-server federated learning simulation. Two clients are simulated, each holding one of the NIDS datasets, to collaboratively train a central MLP model.

## Repository Structure

```
.
├── Flower_sim/
│   └── NIDS-FEDS/          # Root directory for the Flower federated learning application.
│       ├── fed_project/    # Source code for the FL app.
│       │   ├── client_app.py # Defines the client logic (training/evaluation on local data).
│       │   ├── server_app.py # Defines the server logic (aggregation and global model evaluation).
│       │   └── task.py       # Defines the MLP model, data loaders for each dataset, and train/eval functions.
│       ├── final_model.pt  # The saved final global model after federated training.
│       └── pyproject.toml  # Project dependencies and configuration for the Flower app.
│
├── Requirements/             # Conda environment files for reproducibility.
│   └── 2026-05-20_environment.yaml
│
└── notebooks/                # Jupyter notebooks for data analysis and experimentation.
    ├── Preprosesing_CSE-CIC-IDS.ipynb # Data cleaning and preparation for the CSE-CIC-IDS2018 dataset.
    ├── baseline_CSE-CIC-IDS.ipynb     # Baseline model training (RF, SVM) and Autoencoder on CSE-CIC-IDS2018.
    ├── baseline_UNSW_NB15.ipynb       # Baseline model training and Autoencoder on UNSW-NB15.
    └── cross_dataset.ipynb            # Experiments on cross-dataset training and testing.
```
## Setup and Installation

**Create the Conda Environment:**
    Use the provided environment file to set up the necessary dependencies for running the Jupyter notebooks.
    ```bash
    conda env create -f Requirements/###-##-##_environment.yaml
    conda activate flwr-env
    ```
    *Note: The datasets must be downloaded and placed in a `datasets/` directory at the root of the project for the notebook paths to work correctly.*

**Install Flower Application Dependencies:**
    Navigate to the Flower simulation directory and install the required packages.
    ```bash
    cd Flower_sim/NIDS-FEDS/
    pip install -e .
    ```
