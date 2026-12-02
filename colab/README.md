# Colab version of the client-selection experiments

`FL_Client_Selection_Colab.ipynb` runs the random, fastest-k and hybrid (2 fastest + 1 random) experiments on Google Colab with Flower 1.36 simulation. It is self-contained: it writes its own small Flower app (`flcolab`) into the Colab VM and does not use or change the local code in `quickstart-pytorch/`.

**Open it:** in Colab, *File > Open notebook > GitHub*, paste this repository's URL and pick the notebook (or upload the file). Choose a GPU runtime, then *Runtime > Run all*.

## What is the same as the local runs

EuroSAT RGB 64x64, MobileNetV2 from scratch, 5 clients with Dirichlet α = 0.1 (partition seed 42), 30 rounds, 3 clients per round, 1 local epoch, SGD lr 0.01 momentum 0.9, batch 32, FedAvg weighted by examples, centralized validation each round, final test on the test split. The output files have the same names and columns as the local runs (plus hardware-tier columns).

## What is new

* **Real hardware heterogeneity.** Each client is assigned a tier: `gpu` (trains on the Colab GPU), `cpu_2t` (CPU, 2 threads) or `cpu_1t` (CPU, 1 thread). There are no artificial delays; all times are measured. Clients run one at a time so they don't compete for the same vCPUs.
* **Multiple seeds** (default 42, 43, 44) per strategy. The seed changes model initialisation, batch order and selection randomness only. Client datasets are always built with the local seed 42, and the notebook checks that every client has the same number of samples as locally (2275, 6814, 1629, 792, 1448).
* **Resume after disconnect.** Results are written to Google Drive every round, and finished strategy/seed runs are skipped on re-run.
* **Extra outputs.** Test accuracy of the best-validation model, slowest-client time per round (parallel-deployment latency), a tier speed benchmark, and mean ± std tables and plots across seeds.

## Limitations to mention in the paper

* Tiers are real compute limits on one shared VM, not separate devices (no network or memory heterogeneity).
* On Colab, `cpu_2t` vs `cpu_1t` is a small gap; GPU vs CPU is the large one. The notebook measures both.
* Colab hardware is not guaranteed and can differ between sessions. Each run records the CPU and GPU model in `experiment_config.json`.
* Flower prints a deprecation warning for `run_simulation`; it works in the pinned Flower 1.36.0.
