# FedAdam-Q: Quantized Federated Adam for Edge Devices

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange)](https://pytorch.org/)
[![Flower](https://img.shields.io/badge/Flower-1.x-green)](https://flower.dev/)
[![License: MIT](https://img.shields.io/badge/License-MIT-brightgreen)](LICENSE)

A federated learning framework that combines **FedAdam server-side optimization** with **client-side INT8 block quantization** of model weights during transmission. Trained on CIFAR-10 with ResNet-18, this system reduces communication overhead while maintaining competitive accuracy across heterogeneous clients simulated via Flower + Ray.

---

## Overview

Standard federated learning transmits full FP32 model weights every round, creating bandwidth and memory pressure on edge devices. **FedAdam-Q** addresses this by:

1. Training locally with Adam (`lr=2e-4`) for 2 epochs per round
2. **Quantizing model weights to INT8** with adaptive block-size selection before transmission
3. Server dequantizes received models, performs weighted aggregation, and applies a **FedAdam update** to the global model
4. Distributing the updated FP32 global model back to clients

---

## Architecture
Clients (×10)
└── Local Train (Adam, 2 epochs, CIFAR-10 IID)
└── INT8 Block Quantization (adaptive block size: 32–512)
└── Serialize & Send to Server

Server (FedAdamStrategy)
└── Dequantize received models
└── Weighted average aggregation
└── FedAdam update (server lr=2e-4)
└── Broadcast updated global model

text

---

## Key Components

### `QuantizationManager`
Selects the optimal block size (from `[32, 64, 128, 256, 512]`) per tensor by minimizing intra-block variance. Applies symmetric INT8 quantization:
quantized = round(tensor / absmax × 127)

text

Absmax values are stored per-block for dequantization. The quantization overhead is `~1/32` of the original tensor size (one FP32 absmax per block of 32 INT8 values).

### `QuantizedFedAdam` (Custom Optimizer)
A faithful PyTorch reimplementation of Adam with FP32 momentum/variance states maintained server-side:
m_t = β₁ · m_{t-1} + (1 − β₁) · g_t
v_t = β₂ · v_{t-1} + (1 − β₂) · g_t²
θt = θ{t-1} − α · m̂_t / (√v̂_t + ε)

text

### `FedAdamStrategy`
Extends `FedAvg` with:
- Custom `aggregate_fit` that dequantizes client INT8 payloads
- Pseudo-gradient computation: `g = θ_old − θ_aggregated`
- FedAdam step applied to server model using pseudo-gradients

### `CifarClient`
Standard Flower `NumPyClient` with:
- Label-smoothed cross-entropy (`smoothing=0.1`)
- Quantized model serialized via `pickle` + `np.frombuffer` for Flower compatibility

### `BaselineCifarClient`
FP32 baseline using SGD with momentum for comparison benchmarking.

---

## Installation

```bash
pip install flwr[simulation] torch torchvision ray hyperopt
```

Tested with: Python 3.11, PyTorch 2.x, Flower 1.x, CUDA 12.x

---

## Usage

```bash
python fedadam_q.py
```

Key hyperparameters (edit in `__main__`):

| Parameter | Value | Description |
|---|---|---|
| `NUM_CLIENTS` | 10 | Total federated clients |
| `NUM_ROUNDS` | 50 | Communication rounds |
| `CLIENT_LR` | 2e-4 | Local Adam learning rate |
| `SERVER_LR` | 2e-4 | Server FedAdam learning rate |
| `BATCH_SIZE` | 64 | Local training batch size |
| `fraction_fit` | 0.5 | Fraction of clients per round |
| `local_epochs` | 2 | Local epochs per round |

---

## Dataset & Partitioning

- **Dataset:** CIFAR-10 (50,000 train / 10,000 test)
- **Partition:** Balanced IID — each client receives equal samples from all 10 classes (~5,000 samples/client for 10 clients)
- **Model:** ResNet-18 (ImageNet pretrained, modified for CIFAR-10: `conv1` kernel 3×3, stride 1, `maxpool` replaced by `Identity`)

---

## Results

| Method | Peak Accuracy | Final Accuracy (Round 50) |
|---|---|---|
| Baseline (SGD, FP32) | 58.27% | 50.75% |
| **FedAdam-Q (INT8)** | *measured* | *measured* |

Results and training curves are saved to `final_quantized_results.png` after each run.

---

## Project Structure
.
├── fedadam_q.py # Main script (all cells combined)
├── quantization.py # quantize_tensor, dequantize_tensor, QuantizationManager
├── optimizer.py # QuantizedFedAdam (custom PyTorch optimizer)
├── client.py # CifarClient, BaselineCifarClient
├── strategy.py # FedAdamStrategy, LoggingFedAdamStrategy
├── data.py # load_data_partitions, get_model
├── final_quantized_results.png # Auto-generated training curves
└── README.md

text

---

## Notes

- **GPU allocation:** Each client uses `num_gpus=0.2`, allowing 5 clients per GPU. Adjust `CLIENT_RESOURCES` based on your hardware.
- **Ray:** Initialized automatically via `fl.simulation.start_simulation`. Shutdown is handled in the `finally` block.
- **Reproducibility:** Data partitioning uses `np.random.shuffle` without a fixed seed; set `np.random.seed(42)` in `load_data_partitions` for reproducible splits.
- **Communication cost:** INT8 quantization reduces per-client upload size by ~4× vs FP32.

---

## Citation

```bibtex
@misc{vedant2026fedadamq,
  author = {Vedant},
  title  = {FedAdam-Q: Quantized Federated Adam for Edge Devices},
  year   = {2026},
  url    = {https://github.com/<ved2201>/Communication-Efficient-Federated-Learning-via-Variance-Based-Adaptive-Quantization}
}
```

---

## License

MIT License. See [LICENSE](LICENSE) for details.
