# Adversarial Attacks and Defenses on Document Classification

This repository provides a clean, modular, from-scratch PyTorch implementation of gradient-based adversarial attacks and defense mechanisms applied to **Multi-Class Document Classification** on the **AG News** dataset. All attack and defense algorithms are implemented directly from their mathematical formulations without relying on external adversarial libraries (external libraries are used solely for benchmarking).

---

## Repository Structure

```text
├── model.py            # Neural DocumentClassifier architecture (Embedding + Mean Pooling + MLP)
├── attacks.py          # From-scratch implementations of PGD, DeepFool, and DDN
├── defenses.py         # From-scratch implementations of PGD-AT, TRADES, and Input Quantization
├── main.py             # End-to-end pipeline: data loading, training, evaluation, and benchmark
├── plot_results.py     # Generates publication-ready bar charts from experimental results
├── requirements.txt    # Python dependencies
├── .gitignore          # Git ignore rules
└── README.md           # Project documentation and experimental findings