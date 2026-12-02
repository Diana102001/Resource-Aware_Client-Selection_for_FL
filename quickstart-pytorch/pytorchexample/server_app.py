"""EuroSAT RGB: Flower server with random FedAvg experiment logging."""

import csv
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import flwr
import torch

from flwr.app import (
    ArrayRecord,
    ConfigRecord,
    Context,
    Message,
    MessageType,
    MetricRecord,
    RecordDict,
)
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg

from pytorchexample.task import (
    BASE_SEED,
    DATASET_NAME,
    NUM_CLASSES,
    NUM_PARTITIONS,
    DIRICHLET_ALPHA,
    MIN_PARTITION_SIZE,
    LOCAL_VALIDATION_SIZE,
    MODEL_NAME,
    MODEL_WEIGHTS,
    IMAGE_SIZE,
    NORMALIZE_MEAN,
    NORMALIZE_STD,
    OPTIMIZER_NAME,
    MOMENTUM,
    WEIGHT_DECAY,
    LOSS_FUNCTION,
    SCHEDULER_NAME,
    FRACTION_TRAIN,
    MIN_TRAIN_NODES,
    MIN_AVAILABLE_NODES,
    AGGREGATION_STRATEGY,
    AGGREGATION_WEIGHTED_BY,
    CENTRALIZED_VALIDATION,
    CLIENT_SIDE_EVALUATION,
    FINAL_TEST_EVALUATION,
    MobileNetV2,
    load_centralized_dataset,
    load_test_dataset,
    set_seed,
    test,
)


# ---------------------------------------------------------------------
# Experiment configuration and result storage
# ---------------------------------------------------------------------

EXPERIMENT_NAME = "fastest_first"

RESULTS_ROOT = Path("results")

RESULTS_DIR = None
MODELS_DIR = None

CURRENT_BATCH_SIZE = 32


def initialize_result_directory():
    """Create a unique directory for this experiment run."""

    global RESULTS_DIR
    global MODELS_DIR

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    RESULTS_DIR = (
        RESULTS_ROOT
        / EXPERIMENT_NAME
        / f"run_{timestamp}"
    )

    MODELS_DIR = RESULTS_DIR / "models"

    RESULTS_DIR.mkdir(parents=True, exist_ok=False)
    MODELS_DIR.mkdir(parents=True, exist_ok=False)

    return RESULTS_DIR


# ---------------------------------------------------------------------
# Experiment histories
# ---------------------------------------------------------------------

validation_history = []
training_history = []
client_training_details = []
round_timing_history = []

best_validation_accuracy = -1.0
best_validation_round = None
best_model_state = None


def reset_experiment_histories():
    """Clear all in-memory histories before a new experiment."""

    global best_validation_accuracy
    global best_validation_round
    global best_model_state

    validation_history.clear()
    training_history.clear()
    client_training_details.clear()
    round_timing_history.clear()

    best_validation_accuracy = -1.0
    best_validation_round = None
    best_model_state = None


# ---------------------------------------------------------------------
# Experiment configuration metadata
# ---------------------------------------------------------------------

def build_experiment_config(context):
    """Build a complete configuration record for this experiment."""

    num_rounds = context.run_config["num-server-rounds"]
    local_epochs = context.run_config["local-epochs"]
    batch_size = context.run_config["batch-size"]
    learning_rate = context.run_config["learning-rate"]
    fraction_evaluate = context.run_config["fraction-evaluate"]

    expected_clients = max(
        MIN_TRAIN_NODES,
        int(FRACTION_TRAIN * NUM_PARTITIONS),
    )

    return {
        # Experiment identification
        "experiment_name": EXPERIMENT_NAME,
        "selection_strategy": "fastest_first",
        "selection_policy": (
            "Round 1: random selection; subsequent rounds prioritize "
            "clients without timing history; once all clients are measured, "
            "select the clients with the lowest average historical "
            "training time"
        ),
        "selection_metric": "mean_actual_training_time_seconds",
        "start_time_utc": datetime.now(timezone.utc).isoformat(),

        # Dataset
        "dataset": DATASET_NAME,
        "num_classes": NUM_CLASSES,
        "image_size": IMAGE_SIZE,
        "normalization_mean": NORMALIZE_MEAN,
        "normalization_std": NORMALIZE_STD,

        # Federated data partitioning
        "num_clients": NUM_PARTITIONS,
        "partitioning_method": "Dirichlet",
        "dirichlet_alpha": DIRICHLET_ALPHA,
        "min_partition_size": MIN_PARTITION_SIZE,
        "local_validation_size": LOCAL_VALIDATION_SIZE,
        "partition_seed": BASE_SEED,

        # Model
        "model": MODEL_NAME,
        "pretrained_weights": MODEL_WEIGHTS,

        # Local training
        "num_rounds": num_rounds,
        "local_epochs": local_epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "optimizer": OPTIMIZER_NAME,
        "momentum": MOMENTUM,
        "weight_decay": WEIGHT_DECAY,
        "loss_function": LOSS_FUNCTION,
        "learning_rate_scheduler": SCHEDULER_NAME,

        # Client selection
        "fraction_train": FRACTION_TRAIN,
        "expected_clients_selected_per_round": expected_clients,
        "min_train_nodes": MIN_TRAIN_NODES,
        "min_available_nodes": MIN_AVAILABLE_NODES,
        "fraction_evaluate": fraction_evaluate,

        # Aggregation
        "aggregation_strategy": AGGREGATION_STRATEGY,
        "aggregation_weighted_by": AGGREGATION_WEIGHTED_BY,

        # Evaluation
        "centralized_validation": CENTRALIZED_VALIDATION,
        "client_side_evaluation": CLIENT_SIDE_EVALUATION,
        "final_test_evaluation": FINAL_TEST_EVALUATION,

        # Reproducibility
        "seed": BASE_SEED,

        # Runtime environment
        "python_version": sys.version,
        "platform": platform.platform(),
        "pytorch_version": str(torch.__version__),
        "flower_version": flwr.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else None
        ),
        "torch_num_threads": torch.get_num_threads(),
    }


# ---------------------------------------------------------------------
# CSV and JSON utilities
# ---------------------------------------------------------------------

def save_csv(rows, filepath, fieldnames):
    """Save a list of dictionaries to a CSV file."""

    with open(filepath, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(rows)


def save_json(data, filepath):
    """Save a dictionary as formatted JSON."""

    with open(filepath, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)


# ---------------------------------------------------------------------
# Client participation statistics
# ---------------------------------------------------------------------

def save_client_participation():
    """
    Save successful participation statistics for every client.

    This counts clients that successfully returned training results.
    It does not count selected clients that failed to respond.
    """

    participation = {
        client_id: {
            "client_id": client_id,
            "successful_participations": 0,
            "total_training_time_seconds": 0.0,
            "total_samples_processed": 0,
        }
        for client_id in range(NUM_PARTITIONS)
    }

    for row in client_training_details:

        client_id = int(row["partition_id"])

        stats = participation[client_id]

        stats["successful_participations"] += 1

        stats["total_training_time_seconds"] += float(
            row["actual_training_time_seconds"]
        )

        stats["total_samples_processed"] += int(
            row["num_examples"]
        )

    total_rounds = len(round_timing_history)

    rows = []

    for client_id, stats in participation.items():

        successful = stats["successful_participations"]
        total_time = stats["total_training_time_seconds"]

        rows.append({
            "client_id": client_id,
            "successful_participations": successful,
            "participation_percentage": (
                successful / total_rounds * 100
                if total_rounds > 0 else 0.0
            ),
            "total_training_time_seconds": total_time,
            "average_training_time_seconds": (
                total_time / successful
                if successful > 0 else 0.0
            ),
            "total_samples_processed": stats["total_samples_processed"],
            "average_samples_per_participation": (
                stats["total_samples_processed"] / successful
                if successful > 0 else 0.0
            ),
        })

    save_csv(
        rows,
        RESULTS_DIR / "client_participation.csv",
        [
            "client_id",
            "successful_participations",
            "participation_percentage",
            "total_training_time_seconds",
            "average_training_time_seconds",
            "total_samples_processed",
            "average_samples_per_participation",
        ],
    )


# ---------------------------------------------------------------------
# Save experiment histories
# ---------------------------------------------------------------------

def save_training_results():
    """Save training, client and round histories."""

    save_csv(
        training_history,
        RESULTS_DIR / "training_history.csv",
        [
            "round",
            "train_loss_weighted",
            "weighted_avg_client_training_time_seconds",
            "num_successful_clients",
        ],
    )

    save_csv(
        client_training_details,
        RESULTS_DIR / "client_training_details.csv",
        [
            "round",
            "partition_id",
            "node_id",
            "train_loss",
            "num_examples",
            "num_batches",
            "actual_training_time_seconds",
            "time_per_sample_ms",
            "time_per_batch_ms",
        ],
    )

    save_csv(
        round_timing_history,
        RESULTS_DIR / "round_timing.csv",
        [
            "round",
            "selection_stage",
            "selected_node_ids",
            "successful_partition_ids",
            "num_successful_clients",
            "mean_client_training_time_seconds",
            "max_client_training_time_seconds",
            "min_client_training_time_seconds",
            "pre_aggregation_elapsed_seconds",
            "aggregation_seconds",
            "round_duration_seconds",
        ],
    )

    save_client_participation()


def save_validation_results():
    """Save centralized validation history."""

    save_csv(
        validation_history,
        RESULTS_DIR / "validation_history.csv",
        [
            "round",
            "validation_loss",
            "validation_accuracy",
        ],
    )


# ---------------------------------------------------------------------
# Custom FedAvg strategy for experiment logging
# ---------------------------------------------------------------------

class FastestFirstFedAvg(FedAvg):
    """
    FedAvg with fastest-first client selection and experiment logging.

    Selection policy:
      Round 1: Randomly select the configured number of clients.
      Later rounds: Prioritize clients without a successful timing
                    measurement, while filling remaining slots with the
                    fastest measured clients.
      Once every client has a measurement: Select the clients with the
                    lowest average historical training time.

    Client identity for selection is the Flower node_id. Dataset
    partition_id is retained separately for reporting.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.round_start_times = {}
        self.selected_node_ids = {}
        self.selection_stages = {}

        # Historical local training-loop times, keyed by Flower node ID.
        self.client_time_history = {}

    def get_average_training_time(self, node_id: int) -> float:
        """Return the mean of all successful timing measurements."""

        times = self.client_time_history[node_id]
        return sum(times) / len(times)

    def configure_train(
        self,
        server_round: int,
        arrays: ArrayRecord,
        config: ConfigRecord,
        grid: Grid,
    ) -> Iterable[Message]:
        """Select clients using random exploration then fastest-first."""

        start_time = time.perf_counter()

        # Respect FedAvg's behavior when training is disabled.
        if self.fraction_train == 0.0:
            self.round_start_times[server_round] = start_time
            self.selected_node_ids[server_round] = []
            self.selection_stages[server_round] = "training_disabled"
            return []

        # ---------------------------------------------------------
        # ROUND 1: Random selection (same sampling as FedAvg)
        # ---------------------------------------------------------
        if server_round == 1:
            messages = list(
                super().configure_train(
                    server_round,
                    arrays,
                    config,
                    grid,
                )
            )
            selection_stage = "random_exploration"

        else:
            all_node_ids = sorted(list(grid.get_node_ids()))

            # Match FedAvg's configured number of selected clients.
            num_nodes = int(len(all_node_ids) * self.fraction_train)
            target_size = max(num_nodes, self.min_train_nodes)
            target_size = min(target_size, len(all_node_ids))

            # A client is considered measured only after a successful
            # training reply containing its actual training time.
            unmeasured_clients = [
                node_id
                for node_id in all_node_ids
                if node_id not in self.client_time_history
            ]

            # -----------------------------------------------------
            # EXPLORATION: Cover clients not measured yet.
            # -----------------------------------------------------
            if unmeasured_clients:
                selected_ids = unmeasured_clients[:target_size]
                remaining_slots = target_size - len(selected_ids)

                known_clients = sorted(
                    self.client_time_history.keys(),
                    key=lambda node_id: (
                        self.get_average_training_time(node_id),
                        node_id,
                    ),
                )

                if remaining_slots > 0:
                    selected_ids.extend(known_clients[:remaining_slots])

                selection_stage = "coverage_exploration"

            # -----------------------------------------------------
            # EXPLOITATION: Select the fastest measured clients.
            # -----------------------------------------------------
            else:
                ranked_clients = sorted(
                    all_node_ids,
                    key=lambda node_id: (
                        self.get_average_training_time(node_id),
                        node_id,
                    ),
                )

                selected_ids = ranked_clients[:target_size]
                selection_stage = "fastest_first"

            # Construct the same message payload as standard FedAvg.
            config["server-round"] = server_round

            record = RecordDict(
                {
                    self.arrayrecord_key: arrays,
                    self.configrecord_key: config,
                }
            )

            messages = list(
                self._construct_messages(
                    record,
                    selected_ids,
                    MessageType.TRAIN,
                )
            )

        self.round_start_times[server_round] = start_time

        selected_ids = [
            msg.metadata.dst_node_id
            for msg in messages
        ]

        self.selected_node_ids[server_round] = selected_ids
        self.selection_stages[server_round] = selection_stage

        print(
            f"\n[ROUND {server_round}] "
            f"Selection stage: {selection_stage}",
            flush=True,
        )
        print(
            f"[ROUND {server_round}] "
            f"Selected server node IDs: {selected_ids}",
            flush=True,
        )

        if self.client_time_history:
            ranking = sorted(
                self.client_time_history.keys(),
                key=lambda node_id: (
                    self.get_average_training_time(node_id),
                    node_id,
                ),
            )

            print("[TIMING HISTORY: FASTEST TO SLOWEST]", flush=True)

            for rank, node_id in enumerate(ranking, start=1):
                avg_time = self.get_average_training_time(node_id)
                num_measurements = len(self.client_time_history[node_id])

                print(
                    f"  {rank}. Node {node_id}: {avg_time:.3f}s "
                    f"({num_measurements} measurements)",
                    flush=True,
                )

        return messages

    def aggregate_train(
        self,
        server_round: int,
        replies: Iterable[Message],
    ) -> tuple[ArrayRecord | None, MetricRecord | None]:
        """Record client metrics and timings, then perform standard FedAvg."""

        replies = list(replies)

        round_client_times = []
        successful_partition_ids = []

        for reply in replies:
            if reply.has_error():
                continue

            metrics = reply.content["metrics"]

            partition_id = int(metrics["partition_id"])
            node_id = reply.metadata.src_node_id

            train_loss = float(metrics["train_loss"])
            num_examples = int(metrics["num-examples"])
            num_batches = int(metrics["num-batches"])
            actual_training_time = float(metrics["actual_training_time"])

            # Update this Flower node's timing history.
            self.client_time_history.setdefault(node_id, []).append(
                actual_training_time
            )

            time_per_sample_ms = (
                actual_training_time / num_examples * 1000
                if num_examples > 0 else 0.0
            )

            time_per_batch_ms = (
                actual_training_time / num_batches * 1000
                if num_batches > 0 else 0.0
            )

            client_training_details.append({
                "round": server_round,
                "partition_id": partition_id,
                "node_id": node_id,
                "train_loss": train_loss,
                "num_examples": num_examples,
                "num_batches": num_batches,
                "actual_training_time_seconds": actual_training_time,
                "time_per_sample_ms": time_per_sample_ms,
                "time_per_batch_ms": time_per_batch_ms,
            })

            round_client_times.append(actual_training_time)
            successful_partition_ids.append(partition_id)

            print(
                f"[ROUND {server_round}] "
                f"Client {partition_id} (node {node_id}): "
                f"{actual_training_time:.3f}s | "
                f"{num_examples} samples | "
                f"{num_batches} batches",
                flush=True,
            )

        # Standard Flower FedAvg aggregation remains unchanged.
        aggregation_start = time.perf_counter()

        aggregated_arrays, aggregated_metrics = super().aggregate_train(
            server_round,
            replies,
        )

        aggregation_seconds = time.perf_counter() - aggregation_start

        # Calculate elapsed time from selection until aggregation ends.
        round_start = self.round_start_times.get(server_round)

        if round_start is not None:
            round_duration = time.perf_counter() - round_start
        else:
            round_duration = aggregation_seconds

        pre_aggregation_seconds = max(
            0.0,
            round_duration - aggregation_seconds,
        )

        # Record aggregated metrics.
        if aggregated_metrics is not None:
            training_history.append({
                "round": server_round,
                "train_loss_weighted": aggregated_metrics.get(
                    "train_loss", ""
                ),
                "weighted_avg_client_training_time_seconds":
                    aggregated_metrics.get(
                        "actual_training_time", ""
                    ),
                "num_successful_clients": len(round_client_times),
            })

        # Record round timing and the selection stage.
        round_timing_history.append({
            "round": server_round,
            "selection_stage": self.selection_stages.get(
                server_round, ""
            ),
            "selected_node_ids": ";".join(
                str(x)
                for x in self.selected_node_ids.get(server_round, [])
            ),
            "successful_partition_ids": ";".join(
                str(x)
                for x in successful_partition_ids
            ),
            "num_successful_clients": len(round_client_times),
            "mean_client_training_time_seconds": (
                sum(round_client_times) / len(round_client_times)
                if round_client_times else ""
            ),
            "max_client_training_time_seconds": (
                max(round_client_times)
                if round_client_times else ""
            ),
            "min_client_training_time_seconds": (
                min(round_client_times)
                if round_client_times else ""
            ),
            "pre_aggregation_elapsed_seconds": pre_aggregation_seconds,
            "aggregation_seconds": aggregation_seconds,
            "round_duration_seconds": round_duration,
        })

        # Save after every completed training round.
        save_training_results()

        print(
            f"[ROUND {server_round}] "
            f"Round duration: {round_duration:.3f}s | "
            f"Aggregation: {aggregation_seconds:.3f}s",
            flush=True,
        )

        return aggregated_arrays, aggregated_metrics


# ---------------------------------------------------------------------
# Flower ServerApp
# ---------------------------------------------------------------------

app = ServerApp()


@app.main()
def main(grid: Grid, context: Context) -> None:
    """Run fastest-first federated learning and save its results."""

    global CURRENT_BATCH_SIZE

    # -------------------------------------------------------------
    # Initialize experiment
    # -------------------------------------------------------------

    initialize_result_directory()
    reset_experiment_histories()

    print(
        f"\nResults directory: {RESULTS_DIR.resolve()}",
        flush=True,
    )

    # Read runtime configuration from Flower.
    fraction_evaluate = context.run_config["fraction-evaluate"]
    num_rounds = context.run_config["num-server-rounds"]
    lr = context.run_config["learning-rate"]
    batch_size = context.run_config["batch-size"]

    CURRENT_BATCH_SIZE = batch_size

    # -------------------------------------------------------------
    # Reproducibility
    # -------------------------------------------------------------

    set_seed(BASE_SEED)

    # -------------------------------------------------------------
    # Initialize global model
    # -------------------------------------------------------------

    global_model = MobileNetV2()

    # Save exact initial model weights.
    torch.save(
        global_model.state_dict(),
        MODELS_DIR / "initial_model.pt",
    )

    arrays = ArrayRecord(global_model.state_dict())

    # -------------------------------------------------------------
    # Save experiment configuration
    # -------------------------------------------------------------

    experiment_config = build_experiment_config(context)

    save_json(
        experiment_config,
        RESULTS_DIR / "experiment_config.json",
    )

    # -------------------------------------------------------------
    # Initialize FedAvg
    # -------------------------------------------------------------

    strategy = FastestFirstFedAvg(
        fraction_train=FRACTION_TRAIN,
        fraction_evaluate=fraction_evaluate,
        min_train_nodes=MIN_TRAIN_NODES,
        min_available_nodes=MIN_AVAILABLE_NODES,
    )

    print(
        "\nStarting fastest-first selection experiment...",
        flush=True,
    )

    experiment_start = time.perf_counter()

    # -------------------------------------------------------------
    # Federated training
    # -------------------------------------------------------------

    result = strategy.start(
        grid=grid,
        initial_arrays=arrays,
        train_config=ConfigRecord({"lr": lr}),
        num_rounds=num_rounds,
        evaluate_fn=(
            global_evaluate
            if CENTRALIZED_VALIDATION
            else None
        ),
    )

    training_runtime = time.perf_counter() - experiment_start

    # -------------------------------------------------------------
    # Save final model
    # -------------------------------------------------------------

    final_state_dict = result.arrays.to_torch_state_dict()

    torch.save(
        final_state_dict,
        MODELS_DIR / "final_model.pt",
    )

    # Save best validation model.
    if best_model_state is not None:

        torch.save(
            best_model_state,
            MODELS_DIR / "best_model.pt",
        )

    # -------------------------------------------------------------
    # Final test evaluation
    # -------------------------------------------------------------

    test_runtime = 0.0
    test_loss = None
    test_accuracy = None

    if FINAL_TEST_EVALUATION:

        print(
            "\nEvaluating final model on the test dataset...",
            flush=True,
        )

        final_model = MobileNetV2()
        final_model.load_state_dict(final_state_dict)

        device = torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )

        final_model.to(device)

        test_dataloader = load_test_dataset(
            batch_size=batch_size
        )

        test_start = time.perf_counter()

        test_loss, test_accuracy = test(
            final_model,
            test_dataloader,
            device,
        )

        test_runtime = time.perf_counter() - test_start

        test_results = {
            "model_evaluated": "final_model",
            "test_loss": test_loss,
            "test_accuracy": test_accuracy,
            "test_accuracy_percentage": test_accuracy * 100,
            "num_test_samples": len(test_dataloader.dataset),
            "test_evaluation_time_seconds": test_runtime,
            "best_validation_accuracy": (
                best_validation_accuracy
                if best_validation_accuracy >= 0 else None
            ),
            "best_validation_round": best_validation_round,
        }

        save_json(
            test_results,
            RESULTS_DIR / "test_results.json",
        )

    # -------------------------------------------------------------
    # Final experiment summary
    # -------------------------------------------------------------

    final_validation_accuracy = (
        validation_history[-1]["validation_accuracy"]
        if validation_history else None
    )

    final_validation_loss = (
        validation_history[-1]["validation_loss"]
        if validation_history else None
    )

    summary = {
        "experiment_name": EXPERIMENT_NAME,
        "training_runtime_seconds": training_runtime,
        "training_runtime_minutes": training_runtime / 60,
        "test_evaluation_time_seconds": test_runtime,

        "final_validation_accuracy": final_validation_accuracy,
        "final_validation_loss": final_validation_loss,

        "best_validation_accuracy": (
            best_validation_accuracy
            if best_validation_accuracy >= 0 else None
        ),
        "best_validation_round": best_validation_round,

        "final_test_accuracy": test_accuracy,
        "final_test_loss": test_loss,

        "completed_rounds": len(round_timing_history),

        "experiment_end_time_utc": datetime.now(
            timezone.utc
        ).isoformat(),
    }

    save_json(
        summary,
        RESULTS_DIR / "experiment_summary.json",
    )

    # Ensure final participation and history files are up to date.
    save_training_results()
    save_validation_results()

    # -------------------------------------------------------------
    # Display final results
    # -------------------------------------------------------------

    print("\n" + "=" * 55)
    print("FASTEST-FIRST EXPERIMENT COMPLETED")
    print("=" * 55)

    print(
        f"Training time: {training_runtime / 60:.2f} minutes"
    )

    print(
        f"Final validation accuracy: "
        f"{final_validation_accuracy}"
    )

    print(
        f"Best validation accuracy: "
        f"{summary['best_validation_accuracy']}"
    )

    print(
        f"Best validation round: {best_validation_round}"
    )

    if test_accuracy is not None:

        print(
            f"Final test accuracy: {test_accuracy:.4f}"
        )

        print(
            f"Final test loss: {test_loss:.4f}"
        )

    else:
        print("Final test evaluation was disabled.")

    print(
        f"Completed rounds: {summary['completed_rounds']}"
    )

    print(
        f"Results saved in: {RESULTS_DIR.resolve()}"
    )


# ---------------------------------------------------------------------
# Centralized validation
# ---------------------------------------------------------------------

def global_evaluate(
    server_round: int,
    arrays: ArrayRecord,
) -> MetricRecord:
    """
    Evaluate the aggregated global model on centralized validation data.
    """

    global best_validation_accuracy
    global best_validation_round
    global best_model_state

    model = MobileNetV2()

    model.load_state_dict(
        arrays.to_torch_state_dict()
    )

    device = torch.device(
        "cuda:0" if torch.cuda.is_available() else "cpu"
    )

    model.to(device)

    validation_dataloader = load_centralized_dataset(
        batch_size=CURRENT_BATCH_SIZE
    )

    val_loss, val_acc = test(
        model,
        validation_dataloader,
        device,
    )

    print(
        f"\n[VALIDATION] Round {server_round} | "
        f"Loss: {val_loss:.4f} | "
        f"Accuracy: {val_acc:.4f}",
        flush=True,
    )

    validation_history.append({
        "round": server_round,
        "validation_loss": val_loss,
        "validation_accuracy": val_acc,
    })

    # Save the model with the highest validation accuracy.
    if val_acc > best_validation_accuracy:

        best_validation_accuracy = val_acc
        best_validation_round = server_round

        best_model_state = {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }

        torch.save(
            best_model_state,
            MODELS_DIR / "best_model.pt",
        )

    save_validation_results()

    return MetricRecord({
        "accuracy": val_acc,
        "loss": val_loss,
    })
