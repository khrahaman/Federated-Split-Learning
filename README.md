# Federated Split Learning (FSL)

**Distributed local training for low-compute clients: Split Learning built into Federated Learning.**

[![Paper](https://img.shields.io/badge/IEEE-Published%20Paper-00629B)](https://ieeexplore.ieee.org/document/11498179)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/khrahaman/Federated-Split-Learning/blob/main/Federated_Split_Learning_(FSL)_Simulation.ipynb)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)

This repository holds the reference implementation for the IEEE conference paper
**"Federated Split Learning: Distributed Local Training for Low Computational Unit Clients"**
([IEEE Xplore](https://ieeexplore.ieee.org/document/11498179)).

FSL lets low-end devices take part in Federated Learning (FL) when they cannot train the full model themselves. A weak client runs only the first few layers, sends the cut-layer activations to a stronger edge gateway, and the two sides train the model together. The FL server then aggregates everyone's weights as usual.

### Headline results (from the paper)

| | LeNet | AlexNet | ResNet-i | ResNet-ii |
|---|---|---|---|---|
| **Local training time cut** | 22.1% | 63.2% | 64.4% | 64.9% |
| **Client CPU load cut** | 30.4% | 50.7% | 58.0% | 52.0% |
| **Accuracy: FL to FSL-50%** | 60.25% to 56.3% | 93.07% to 92.92% | 99.49% to 99.44% | 99.49% to 99.58% |

On the deeper models, offloading the heavy layers more than halved both local training time and CPU load on low-end clients, and accuracy stayed about the same as plain FL.

---

## Table of contents
- [My contributions](#my-contributions)
- [The problem](#the-problem)
- [How FSL works](#how-fsl-works)
- [Engineering and implementation](#engineering-and-implementation)
- [Repository structure](#repository-structure)
- [Running the simulation](#running-the-simulation)
- [Experimental setup](#experimental-setup)
- [Results](#results)
- [Limitations and future work](#limitations-and-future-work)
- [Related work](#related-work)
- [Citation](#citation)

---

## My contributions

I built this framework from scratch. Every commit in this repository is mine. My work covered:

**Framework design**
- Designed the hybrid FSL architecture. SL's workload offloading is applied *only* to low-compute clients, while high-compute clients train fully on their own device. This is the main difference from SplitFed, which runs SL on every client.
- Designed the client-side algorithm (Algorithm 1) and the edge-gateway algorithm (Algorithm 2), including the **two-tier aggregation**: the gateway pre-aggregates low-end clients' models before the global FedAvg.
- Proposed a **task-based computational-capacity (CC) metric**, `CC = data points / seconds`, which is used to set the threshold `CC_th` that decides which clients use SL.

**Engineering**
- Wrote the whole TensorFlow/Keras simulation: data partitioning, split models, the cross-device training loop, weighted FedAvg and global evaluation.
- Implemented **split versions of three architectures** (LeNet-5, a compact AlexNet and a 17-layer ResNet) with set cut layers, plus two ResNet cut-layer variants to study where to split.
- Built the **cross-device training step**: one `tf.GradientTape` covers the CPU-side (client) and GPU-side (gateway) sub-models, so a single backward pass updates both halves.
- Added a **mixed-client control** (`high_end_client`) so any mix of high-end and low-end clients can be simulated (Normal FL, FSL-30%, FSL-50%, ...).
- Added per-client **timing instrumentation** and hardware-usage profiling to measure execution-time and CPU-load savings.
- Built the **data-augmentation pipeline** that scales the training set so each client still gets enough data as the client count grows.

**Evaluation**
- Ran every experiment on heterogeneous hardware (Intel Xeon CPU, NVIDIA Tesla T4, NVIDIA Tesla P100): convergence over 50 global epochs, accuracy trade-off, execution time and hardware usage. Wrote up the analysis presented in the paper.

---

## The problem

FL works best when many clients take part, but real networks are **device-heterogeneous**. Some clients train quickly. Others are too weak and stall or fail during local training. When low-end clients drop out:

- fewer clients contribute to the global model;
- each remaining client's FedAvg weight `p_k = n_k / n` gets larger, so one bad local update has more effect;
- upgrading every edge device is not realistic.

**Question:** How can low-end clients join computationally heavy FL tasks without new hardware, without hurting accuracy, and without loading the whole network with communication?

## How FSL works

![FSL Workflow](images/workflow.png)

**System model.** Clients are split into two groups by computational capacity:

| Group | Local training | Talks to |
|---|---|---|
| **High-CC clients** (`CC_k >= CC_th`) | Full model on their own device | Global server, through the base station |
| **Low-CC clients** (`CC_k < CC_th`) | Split Learning with an edge gateway | Edge gateway only |

**Low-end client training loop (Split Learning):**
1. The client gets the global model and runs a batch forward through the **light, early layers** up to the **cut layer**.
2. The cut-layer activations ("smashed data") are sent to the **edge gateway**. Raw data never leaves the device.
3. The gateway finishes the forward pass through the **heavy, deeper layers** and computes the loss.
4. Gradients flow back across the cut, and **both halves update in one backward pass**.

**Two-tier aggregation:**
1. At the end of a global epoch, the edge gateway pre-aggregates all low-end client models:
   `w_SL = Σ n_k · w_k / n_SL`, and sends `(w_SL, n_SL)` to the global server.
2. High-end clients send `(w_k, n_k)` straight to the global server.
3. The global server runs FedAvg, `w^{t+1} = (1/n) Σ n_k · w_k^{t+1}`, and sends the new global model to everyone.

Pre-aggregating at the gateway means one upload instead of one per low-end client. It also removes direct traffic between low-end devices and the global server. Because it is a weighted average over the same `n_k`, the result is the same as flat FedAvg.

**Why only low-end clients?** Running SL for every client, as SplitFed does, adds more network traffic and more gateway compute than needed. FSL uses SL only where it is required.

**Classifying clients (CC threshold).** One profiling epoch is run in which every client tries full local training. Each client's capacity is measured as `CC = |data points| / training time (s)`, and clients that fail or have the lowest CC become low-CC clients. The metric depends on the task, so `CC_th` reflects the model actually being trained.

---

## Engineering and implementation

### Simulating a heterogeneous network on real hardware
Each role is mapped to a real device:

| Role | Device | Why |
|---|---|---|
| Low-CC client | Intel Xeon CPU (4 cores) | Weakest unit |
| High-CC client | NVIDIA Tesla T4 GPU | Mid-range |
| Edge gateway | NVIDIA Tesla P100 GPU | Strongest unit; runs the deep layers |

Each architecture is split into **two Keras sub-models**, and each one is pinned to its device:

```python
with tf.device('/cpu:0'):          # low-CC client: layers up to the cut layer
    inputs_client = Input(shape=input_shape)
    ...
    client_model = Model(inputs_client, client_output)

with tf.device('/gpu:0'):          # edge gateway: remaining layers
    input_gateway = Input(shape=client_model.output.shape[1:])
    ...
    gateway_model = Model(input_gateway, outputs)
```

The gateway's input shape comes from the client model's output shape, so **moving the cut layer only means moving layers between the two blocks**. Nothing else has to change.

### Joint training across the split
A single gradient tape records both halves, so backpropagation crosses the cut on its own and one optimizer step updates the client and gateway weights together:

```python
with tf.GradientTape() as tape:
    with tf.device('/CPU:0'):
        x_intermediate = cpu_model(x_batch, training=True)   # client -> smashed data
    with tf.device('/GPU:0'):
        logits = gpu_model(x_intermediate, training=True)    # gateway -> prediction
        loss = loss_fn(y_batch, logits)

grads = tape.gradient(loss, cpu_model.trainable_variables + gpu_model.trainable_variables)
optimizers[client_id].apply_gradients(
    zip(grads, cpu_model.trainable_variables + gpu_model.trainable_variables))
```

### Federated aggregation
- **Weighted FedAvg** over trainable weights, run *separately* on the client-side and gateway-side sub-models, then written back to every client with `var.assign(...)`.
- **Per-client Adam optimizers** with an `ExponentialDecay` learning-rate schedule (initial 1e-3, decay 0.9 every 1000 steps).
- **Global evaluation** after each round in batches of 512, sent through both halves of the aggregated model.

### Mixed client populations
`high_end_client` is a list of client indices. Clients in the list keep the whole model on the strong device, and all others train in SL mode. Changing the list switches between **Normal FL**, **FSL-30%**, **FSL-50%** or any other mix, with no other code changes.

### Instrumentation
Wall-clock time is recorded per client per epoch (`client_time`), and training accuracy per step (`client_accuracies`). CPU utilisation was recorded during runs (100% = one fully used core) and gives the hardware-usage numbers in the results.

### Model adaptations
The architectures were reduced to fit 28×28 / 32×32 inputs while keeping their original structure:

| Architecture | Dataset | Params | Learnable layers | Kernels | Cut layer |
|---|---|---|---|---|---|
| LeNet-5 | CIFAR-10 | ~60K | 5 | 5×5, 2×2 | After S2 (AvgPool, 2nd layer) |
| AlexNet (compact) | Fashion-MNIST | ~2M | 8 | 5×5, 3×3 | After Pool2 (MaxPool, 3rd layer) |
| ResNet-i | MNIST | ~0.6M | 17 (3 residual stages) | 3×3 | Before the first residual block |
| ResNet-ii | MNIST | ~0.6M | 17 (3 residual stages) | 3×3 | After the first residual block |

The two ResNet variants test **where to cut**. ResNet-ii gives the client more layers. A third cut, after the second block, was left out because it would put most of the work back on the client and defeat the purpose of offloading.

### Data pipeline
`ImageDataGenerator` augmentation (rotation ±10°, shift 10%, shear 5) adds synthetic samples, and the data is then split evenly across clients. This keeps per-client data large enough when the simulation grows to 10 clients.

---

## Repository structure

```
Federated-Split-Learning/
├── Federated_Split_Learning_(FSL)_Simulation.ipynb  # End-to-end simulation (data → split models → FSL training → FedAvg → eval)
├── LeNet_for_FSL.py        # Split LeNet-5 for CIFAR-10 (cut after layer 2)
├── AlexNet_for_FSL.py      # Split compact AlexNet for Fashion-MNIST (cut after layer 3)
├── ResNet_for_FSL.py       # ResNet-i: cut before the first residual block (MNIST)
├── ResNet-ii_for_FSL       # ResNet-ii: cut after the first residual block (MNIST)
├── data_augmentation       # Augmentation used for AlexNet / ResNet runs
└── images/
    └── workflow.png        # FSL workflow diagram
```

The model files are drop-in versions of the `build_split_model()` cells in the notebook. They expect `tensorflow as tf` and `tensorflow.keras.models` to be imported already, as the notebook's first cell does.

## Running the simulation

The simplest way is Colab with a GPU runtime. You need a GPU because the edge gateway runs on `/gpu:0`.

1. Open the notebook: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/khrahaman/Federated-Split-Learning/blob/main/Federated_Split_Learning_(FSL)_Simulation.ipynb)
2. **Pick a dataset** in the data-loading cell (uncomment one): CIFAR-10 for LeNet, Fashion-MNIST for AlexNet, MNIST for ResNet. Set `input_shape` to match.
3. *(AlexNet / ResNet)* Run the **augmentation** cell. It also sets `num_clients = 10`.
4. **Run one `build_split_model` cell** for the chosen architecture: LeNet, AlexNet, ResNet-i or ResNet-ii.
5. **Choose the client mix** in the training cell:
   ```python
   high_end_client = []                 # every client uses SL (low-end)
   high_end_client = [0, 1, 2, 3, 4]    # FSL-50% with 10 clients
   ```
6. Set `epochs` (the paper uses 50 global epochs, batch size 64) and run training. Each round prints per-client loss, accuracy and time, then the global test accuracy.

To run locally, install TensorFlow 2.x with GPU support (`pip install tensorflow numpy`). The notebook needs at least one visible GPU.

---

## Experimental setup

| | |
|---|---|
| Clients | 5 (profiling / timing), 10 (convergence) |
| Data per client | 10,000 samples (profiling) |
| Batch size | 64 |
| Global epochs | 50 |
| Optimizer | Adam, exponential LR decay |
| Aggregation | Weighted FedAvg |
| Augmentation | 1× (AlexNet), 2× (ResNet) |

**Measured computational capacity (task-based CC):**

| Device | Role | Model | Time (s) | CC (samples/s) |
|---|---|---|---|---|
| Intel Xeon | Low-CC client | LeNet | 14.92 | 577 |
| | | AlexNet | 57.34 | 123 |
| | | ResNet | 159.41 | 39 |
| NVIDIA Tesla T4 | High-CC client | LeNet | 10.00 | 1000 |
| | | AlexNet | 20.69 | 483 |
| | | ResNet | 96.36 | 103 |

## Results

**Accuracy: FSL matches FL** (10 clients, 50 epochs)

| Dataset | Model | Normal FL | FSL-30% | FSL-50% |
|---|---|---|---|---|
| CIFAR-10 | LeNet | 60.25% | 55.44% | 56.30% |
| FMNIST | AlexNet | 93.07% | 92.30% | 92.92% |
| MNIST | ResNet-i | 99.49% | 99.08% | 99.44% |
| MNIST | ResNet-ii | 99.49% | 99.48% | 99.58% |

**Efficiency on low-end clients** (5 clients, 10,000 samples each; 100% = one CPU core fully used)

| Model | Time, FL (s) | Time, FSL (s) | Time saved | CPU, FL | CPU, FSL | CPU load saved |
|---|---|---|---|---|---|---|
| LeNet | 14.92 | 11.63 | 22.05% | 171% | 119% | 30.41% |
| AlexNet | 57.34 | 21.09 | 63.22% | 280% | 138% | 50.71% |
| ResNet-i | 159.41 | 56.76 | 64.39% | 250% | 105% | 58.00% |
| ResNet-ii | 159.41 | 55.88 | 64.94% | 250% | 120% | 52.00% |

**Takeaways**
- **No real accuracy trade-off.** Normal FL, FSL-30% and FSL-50% end up close to each other, and both ResNet variants reach about 99% within 5 epochs.
- **Deeper models gain the most.** AlexNet and ResNet saved over 60% of local training time, compared with 22% for LeNet.
- **Cut position changes cost, not accuracy.** ResNet-i and ResNet-ii converge to the same accuracy. ResNet-ii does more work on the client, which shows up as higher CPU load (120% vs 105%).
- **Scalable and modular.** Adding clients, models or cut layers only means editing a config list or one `build_split_model()` block.

## Limitations and future work
- The aggregation is FedAvg, so non-IID data is not handled. Next steps are **FedProx** and **FedDyn**.
- The cut layer is set per model. An **adaptive per-client cut layer** chosen from measured CC would use mid-range devices better.
- The simulation runs on one host with device pinning. A networked deployment (for example gRPC between client, gateway and server) would measure real communication cost.
- `CC_th` comes from a profiling round. Online re-estimation would handle changing device conditions.

## Related work
- Federated Learning basics, a companion repo by the same author: <https://github.com/khrahaman/Federated_Learning>
- McMahan et al., *Communication-Efficient Learning of Deep Networks from Decentralized Data* (FedAvg), 2017
- Vepakomma et al., *Split Learning for Health*, 2018
- Thapa et al., *SplitFed: When Federated Learning Meets Split Learning*, AAAI 2022

## Citation

If you use this code, please cite the paper:

> *Federated Split Learning: Distributed Local Training for Low Computational Unit Clients.* IEEE. <https://ieeexplore.ieee.org/document/11498179>
