"""pytorchexample: A Flower / PyTorch app."""

import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg

from fed_project.task import MLP, load_centralized_dataset, evaluate, create_run_dir
from fed_project.strategy import CustomFedAvg

import json
import os

# Create ServerApp
app = ServerApp()


@app.main()
def main(grid: Grid, context: Context) -> None:
    """Main entry point for the ServerApp."""

    # Read run config
    fraction_evaluate: float = context.run_config["fraction-evaluate"]
    num_rounds: int = context.run_config["num-server-rounds"]
    lr: float = context.run_config["learning-rate"]

    # Load global model
    global_model = MLP(input_dim=32, num_classes=2)     # model = MLP(input_dim=32, num_classes=2)
    arrays = ArrayRecord(global_model.state_dict())

    # Initialize FedAvg strategy
    ## strategy = FedAvg(fraction_evaluate=fraction_evaluate)
    strategy = CustomFedAvg( fraction_evaluate=fraction_evaluate) ## Use custom strategy with extra functionality

    save_path, run_dir = create_run_dir(config=context.run_config)
    strategy.set_save_path_and_run_dir(save_path, run_dir)

    # Start strategy, run FedAvg for `num_rounds`
    result = strategy.start(
        grid=grid,
        initial_arrays=arrays,
        train_config=ConfigRecord({"lr": lr}),
        num_rounds=num_rounds,
        evaluate_fn=global_evaluate,
    )

    # Save final model to disk
    print("\nSaving final model to disk...")
    state_dict = result.arrays.to_torch_state_dict()
    torch.save(state_dict, "final_model.pt")





def global_evaluate(server_round: int, arrays: ArrayRecord) -> MetricRecord:
    """Evaluate model on central data."""

    # Load the model and initialize it with the received weights
    model = MLP(input_dim=32, num_classes=2)
    model.load_state_dict(arrays.to_torch_state_dict())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # Load entire test set
    test_dataloader = load_centralized_dataset(batch_size=2048)

    # Evaluate the global model on the test set
    test_loss, test_acc, cm, cl_report = evaluate(model, test_dataloader, device)

    # Return the evaluation metrics
    dict_metrics = {
        "accuracy": test_acc,
        "loss": test_loss,
        "precision": cl_report["macro avg"]["precision"],
        "recall": cl_report["macro avg"]["recall"],
        "f1_score": cl_report["macro avg"]["f1-score"],
    }
    print("\nClassification Report:")
    print(cl_report)

    print("\nConfusion Matrix:")
    print(cm)

    os.makedirs("results", exist_ok=True)
    with open("results/metrics.json", "a") as f:
        json.dump(cl_report, f)
        f.write("\n")

    return MetricRecord(dict_metrics)