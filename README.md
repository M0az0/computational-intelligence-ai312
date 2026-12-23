# Computational Intelligence (AI312): Fuzzy Logic, Metaheuristics & Neural Networks

Projects for **AI312 – Computational Intelligence**, Fall 2026–2027.

**Team:** Moaz Mohamed · Youssef Hany  
**Instructor:** Assoc. Prof. Mohamed Salah Selmy

![Python](https://img.shields.io/badge/Python-3-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-MLP-orange) ![scikit-fuzzy](https://img.shields.io/badge/scikit--fuzzy-Mamdani-green)

## Projects

| # | Project | Techniques | Report |
|---|---------|------------|--------|
| 1 | [Fuzzy CPU Scheduler](task1-fuzzy-cpu-scheduler/) | Mamdani fuzzy inference, defuzzification | [PDF](task1-fuzzy-cpu-scheduler/report.pdf) |
| 2 | [Metaheuristic Parameter Optimization](task2-metaheuristic-optimization/) | GA, PSO, continuous ACO (ACOR) | [PDF](task2-metaheuristic-optimization/report.pdf) |
| 3 | [House Price Prediction](task3-ann-house-price/) | Multi-Layer Perceptron regression | [PDF](task3-ann-house-price/report.pdf) |

## Task 1: Fuzzy CPU Scheduler

Chooses a CPU time quantum (0–50 ms) from two inputs: burst time (0–100 ms) and process priority (0–10). It uses five IF–THEN rules, MIN implication and MAX aggregation.

Example, burst = 25 ms and priority = 8:

| COG | FOM | MOM | LOM |
|-----|-----|-----|-----|
| 40.40 | 43 | 46.5 | 50 |

<p align="center"><img src="assets/defuzzification.png" width="600" alt="Aggregated output set and COG value"></p>

## Task 2: Metaheuristic Optimization

Tunes the five output membership-function centers. The objective is the MSE to the target centers [5, 15, 25, 35, 45] plus a penalty for wrong ordering. Each algorithm gets 20 candidates × 30 iterations, over 30 seeds.

| Algorithm | Mean fitness | Std. dev. |
|-----------|--------------|-----------|
| GA | 0.001360 | 0.001307 |
| PSO | 0.001644 | 0.001288 |
| **ACOR** | **0.000305** | **0.000328** |

ACOR was the most accurate and PSO the fastest. The objective measures distance to known targets, not scheduling performance such as waiting time.

<p align="center"><img src="assets/convergence_plot.png" width="600" alt="Convergence of GA, PSO and ACOR"></p>

## Task 3: ANN House Price Prediction

Predicts median house value per census block group (California, 1990) with an 80/20 split (seed 42).

| Model | MAE | RMSE | R² |
|-------|-----|------|----|
| Linear regression (baseline) | 0.540 | 0.751 | 0.587 |
| MLP (64, 32) | 0.363 | 0.538 | 0.788 |
| **MLP (128, 64, 32)** | **0.351** | **0.521** | **0.802** |

Errors are in units of $100,000. Across five seeds the two MLPs perform very similarly.

<p align="center"><img src="assets/fig4_actual_vs_predicted.png" width="600" alt="Actual vs predicted house prices"></p>

## Repository Structure

```
├── task1-fuzzy-cpu-scheduler/        # code + report
├── task2-metaheuristic-optimization/ # code + report
├── task3-ann-house-price/            # script, notebook, report, data
├── assets/                           # README figures
└── requirements.txt
```

## Getting Started

```bash
git clone https://github.com/M0az0/computational-intelligence-ai312.git
cd computational-intelligence-ai312
pip install -r requirements.txt

python task1-fuzzy-cpu-scheduler/fuzzy_scheduler.py
python task2-metaheuristic-optimization/optimize_scheduler.py
python task3-ann-house-price/AI312_Task3_ANN_House_Price.py
```

## Data

`task3-ann-house-price/data/housing.csv` is the California Housing data (Pace & Barry, 1997), as distributed in [ageron/handson-ml2](https://github.com/ageron/handson-ml2). The script tries scikit-learn's downloader first and falls back to this file. The results above come from this file.
