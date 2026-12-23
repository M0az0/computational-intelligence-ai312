# %% [markdown]
# # AI312 — Computational Intelligence | Task 3
# ## ANN-Based House Price Prediction Using Multi-Layer Perceptron Regression
# **Students:** Youssef Hany (25030532) & Moaz Mohamed (24030257)
# **Instructor:** Assoc. Prof. Mohamed Salah Selmy
# **Academic year:** 2026-2027
#
# This script trains a Multi-Layer Perceptron (`sklearn.neural_network.MLPRegressor`) on the
# California Housing data to predict the median house value of a census block group.
# Every number and figure in the report is produced by running this file (seed = 42).

# %%
import json
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

IN_NOTEBOOK = "get_ipython" in globals()
if not IN_NOTEBOOK:
    matplotlib.use("Agg")  # no GUI windows when run as a script
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

SEED = 42
np.random.seed(SEED)
sns.set_theme(style="whitegrid", context="notebook")

BASE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
FIG_DIR = BASE / "figures"
FIG_DIR.mkdir(exist_ok=True)
RESULTS = {}  # everything reported in the PDF is collected here and saved as results.json


def save_fig(name):
    """Save a figure to figures/ and (in a notebook only) display it."""
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"{name}.png", dpi=200, bbox_inches="tight")
    if IN_NOTEBOOK:
        plt.show()
    plt.close()


# %% [markdown]
# ## 1. Data loading
# Preferred source: `sklearn.datasets.fetch_california_housing` (Pace & Barry, 1997; 1990 U.S. census).
# If that download is unavailable (e.g. offline sandbox), the same census data is read from a public CSV
# mirror (`data/housing.csv`, from the *Hands-On Machine Learning* repository) and converted to the
# same eight sklearn features. The data source actually used is printed and stored in the results.

# %%
CSV_URL = "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv"


def load_data():
    try:
        from sklearn.datasets import fetch_california_housing

        frame = fetch_california_housing(as_frame=True).frame.copy()
        return frame, "sklearn.datasets.fetch_california_housing"
    except Exception:
        local = BASE / "data" / "housing.csv"
        raw = pd.read_csv(local if local.exists() else CSV_URL)
        frame = pd.DataFrame({
            "MedInc": raw["median_income"],
            "HouseAge": raw["housing_median_age"],
            "AveRooms": raw["total_rooms"] / raw["households"],
            "AveBedrms": raw["total_bedrooms"] / raw["households"],
            "Population": raw["population"],
            "AveOccup": raw["population"] / raw["households"],
            "Latitude": raw["latitude"],
            "Longitude": raw["longitude"],
            "MedHouseVal": raw["median_house_value"] / 100000.0,  # units of $100,000
        })
        return frame, "public CSV mirror of the 1990 California census data (sklearn-style features derived)"


df, DATA_SOURCE = load_data()
print("Data source:", DATA_SOURCE)

TARGET = "MedHouseVal"
FEATURES = [c for c in df.columns if c != TARGET]

# %% [markdown]
# ## 2. Dataset description and quality checks

# %%
print("Shape (rows, columns):", df.shape)
print("\nColumn information:")
df.info()

missing_before = df.isna().sum()
print("\nMissing values per column:\n", missing_before)
print("Duplicate rows:", int(df.duplicated().sum()))

RESULTS["data_source"] = DATA_SOURCE
RESULTS["shape_raw"] = list(df.shape)
RESULTS["missing_raw"] = {k: int(v) for k, v in missing_before.items()}
RESULTS["duplicates_raw"] = int(df.duplicated().sum())

# Rows with a missing value cannot be fed to the network; they are removed (and counted).
df = df.dropna().reset_index(drop=True)
RESULTS["rows_dropped_missing"] = RESULTS["shape_raw"][0] - len(df)
RESULTS["shape_clean"] = list(df.shape)
print("Rows removed because of missing values:", RESULTS["rows_dropped_missing"])
print("Shape after cleaning:", df.shape)

# %% [markdown]
# ## 3. Exploratory data analysis (EDA)

# %%
desc = df.describe().T
print(desc.round(3).to_string())
RESULTS["describe"] = desc.round(4).to_dict(orient="index")

cap = float(df[TARGET].max())
RESULTS["target_stats"] = {
    "mean": float(df[TARGET].mean()), "median": float(df[TARGET].median()),
    "std": float(df[TARGET].std()), "min": float(df[TARGET].min()), "max": cap,
    "skew": float(df[TARGET].skew()),
    "n_at_max": int((df[TARGET] == cap).sum()),
    "pct_at_max": float(100 * (df[TARGET] == cap).mean()),
}
print("\nTarget statistics:", RESULTS["target_stats"])

# %%
# Figure 1 - target price distribution
fig, ax = plt.subplots(figsize=(7, 4.2))
sns.histplot(df[TARGET], bins=50, kde=True, color="#2f5d50", ax=ax)
ax.axvline(df[TARGET].mean(), color="crimson", ls="--", label=f"Mean = {df[TARGET].mean():.2f}")
ax.axvline(df[TARGET].median(), color="navy", ls=":", label=f"Median = {df[TARGET].median():.2f}")
ax.set_title("Distribution of Median House Value (Target)")
ax.set_xlabel("Median house value (units of $100,000)")
ax.set_ylabel("Number of census block groups")
ax.legend()
save_fig("fig1_target_distribution")

# %%
# Figure 2 - feature correlation heatmap
corr = df.corr()
RESULTS["corr_with_target"] = corr[TARGET].drop(TARGET).round(4).to_dict()
fig, ax = plt.subplots(figsize=(8, 6.4))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True,
            linewidths=0.5, cbar_kws={"label": "Pearson correlation"}, ax=ax)
ax.set_title("Feature Correlation Heatmap (including target)")
save_fig("fig2_correlation_heatmap")
print(corr[TARGET].drop(TARGET).sort_values(ascending=False).round(3))

# %%
# Figure 3 - geographic view of prices (extra EDA)
fig, ax = plt.subplots(figsize=(6.4, 5.4))
sc = ax.scatter(df["Longitude"], df["Latitude"], c=df[TARGET], s=3, cmap="viridis", alpha=0.6)
plt.colorbar(sc, ax=ax, label="Median house value ($100,000)")
ax.set_title("Median House Value by Location")
ax.set_xlabel("Longitude (degrees)")
ax.set_ylabel("Latitude (degrees)")
save_fig("fig3_geographic_prices")

# %% [markdown]
# ## 4. Feature selection, train/test split and standardisation
# All eight features are used (each is a documented block-group attribute and none is an identifier).
# The data are split 80 % / 20 % with a fixed seed. `StandardScaler` is **fitted on the training set only**
# and then applied to the test set, so no test information leaks into training.

# %%
X = df[FEATURES].values
y = df[TARGET].values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=SEED)

scaler = StandardScaler().fit(X_train)
X_train_s = scaler.transform(X_train)
X_test_s = scaler.transform(X_test)

RESULTS["split"] = {"train": int(len(X_train)), "test": int(len(X_test)), "test_size": 0.20, "seed": SEED}
print("Train:", X_train_s.shape, "| Test:", X_test_s.shape)
print("Scaled train mean (approx 0):", X_train_s.mean(axis=0).round(3))
print("Scaled train std  (approx 1):", X_train_s.std(axis=0).round(3))

# %% [markdown]
# ## 5. MLP architecture and training
# * **Input layer:** 8 neurons (one per feature).
# * **Hidden layers:** fully connected, **ReLU** activation `f(h) = max(0, h)`.
# * **Output layer:** 1 neuron with **linear** activation (regression output).
# * **Weights / biases:** learned by back-propagation with the **Adam** optimiser, minimising the squared error
#   (scikit-learn reports `loss = MSE / 2` + L2 penalty `alpha`).
# * **Overfitting control:** early stopping on a 10 % internal validation split (patience 15 epochs) and a small L2 penalty.


# %%
def build_mlp(hidden, seed):
    return MLPRegressor(
        hidden_layer_sizes=hidden, activation="relu", solver="adam",
        learning_rate_init=0.001, alpha=1e-4, batch_size=200, max_iter=500,
        early_stopping=True, validation_fraction=0.1, n_iter_no_change=15, tol=1e-4,
        random_state=seed,
    )


def metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {"MAE": float(mean_absolute_error(y_true, y_pred)), "MSE": float(mse),
            "RMSE": float(np.sqrt(mse)), "R2": float(r2_score(y_true, y_pred))}


CONFIGS = {"Model A (64, 32)": (64, 32), "Model B (128, 64, 32)": (128, 64, 32)}
models, comparison = {}, {}

for name, hidden in CONFIGS.items():
    t0 = time.time()
    mlp = build_mlp(hidden, SEED).fit(X_train_s, y_train)
    elapsed = time.time() - t0
    n_params = int(sum(w.size for w in mlp.coefs_) + sum(b.size for b in mlp.intercepts_))
    models[name] = mlp
    comparison[name] = {
        "hidden_layers": list(hidden), "n_parameters": n_params,
        "epochs_run": int(mlp.n_iter_), "best_val_R2": float(mlp.best_validation_score_),
        "hit_max_iter": bool(mlp.n_iter_ >= mlp.max_iter), "train_seconds": round(elapsed, 2),
        "train": metrics(y_train, mlp.predict(X_train_s)),
        "test": metrics(y_test, mlp.predict(X_test_s)),
    }
    print(f"{name}: params={n_params}, epochs={mlp.n_iter_}, test={comparison[name]['test']}")

# Linear-regression baseline (a network with no hidden layer / no non-linearity)
lin = LinearRegression().fit(X_train_s, y_train)
comparison["Linear regression (baseline)"] = {
    "train": metrics(y_train, lin.predict(X_train_s)), "test": metrics(y_test, lin.predict(X_test_s)),
}
print("Linear baseline test:", comparison["Linear regression (baseline)"]["test"])
RESULTS["comparison"] = comparison

# %% [markdown]
# ## 6. Robustness check over several random initialisations
# Initial weights are random, so one run can be lucky. Each MLP is retrained with 5 different
# initialisation seeds on the **same** split; the mean and standard deviation of the test metrics are reported.

# %%
SEEDS = [0, 1, 2, 3, 4]
multi = {}
for name, hidden in CONFIGS.items():
    runs = []
    for s in SEEDS:
        m = build_mlp(hidden, s).fit(X_train_s, y_train)
        runs.append({**metrics(y_test, m.predict(X_test_s)), "epochs": int(m.n_iter_)})
    multi[name] = {
        "seeds": SEEDS, "runs": runs,
        **{f"{k}_mean": float(np.mean([r[k] for r in runs])) for k in ["MAE", "MSE", "RMSE", "R2", "epochs"]},
        **{f"{k}_std": float(np.std([r[k] for r in runs])) for k in ["MAE", "MSE", "RMSE", "R2"]},
    }
    print(name, {k: round(v, 4) for k, v in multi[name].items() if k.endswith(("mean", "std"))})
RESULTS["multi_seed"] = multi

# %% [markdown]
# ## 7. Final model, diagnostics and figures
# The final model is the configuration with the higher **internal validation R²** (not the test score),
# so the test set stays untouched for model choice.

# %%
final_name = max(CONFIGS, key=lambda n: comparison[n]["best_val_R2"])
final = models[final_name]
y_pred = final.predict(X_test_s)
residuals = y_test - y_pred
RESULTS["final_model"] = final_name
RESULTS["final_test_metrics"] = comparison[final_name]["test"]
RESULTS["residual_stats"] = {"mean": float(residuals.mean()), "std": float(residuals.std()),
                             "within_0.5": float(100 * np.mean(np.abs(residuals) <= 0.5))}
RESULTS["architecture"] = {
    "layer_sizes": [len(FEATURES)] + list(final.hidden_layer_sizes) + [1],
    "weight_shapes": [list(w.shape) for w in final.coefs_],
    "bias_shapes": [list(b.shape) for b in final.intercepts_],
    "hidden_activation": final.activation, "output_activation": final.out_activation_,
    "solver": final.solver, "learning_rate_init": final.learning_rate_init,
}
print("Final model:", final_name)
print("Layer sizes:", RESULTS["architecture"]["layer_sizes"])
print("Weight matrix shapes:", RESULTS["architecture"]["weight_shapes"])
print("Output activation:", final.out_activation_)
print("Test metrics:", RESULTS["final_test_metrics"])
print("Residuals:", RESULTS["residual_stats"])

# %%
# Figure 4 - actual vs predicted
fig, ax = plt.subplots(figsize=(6.2, 5.6))
ax.scatter(y_test, y_pred, s=6, alpha=0.35, color="#2f5d50", label="Test samples")
lim = [0, max(y_test.max(), y_pred.max()) + 0.2]
ax.plot(lim, lim, "r--", lw=1.5, label="Perfect prediction (y = x)")
ax.set_xlim(lim)
ax.set_ylim(lim)
ax.set_title(f"Actual vs. Predicted House Prices - {final_name}")
ax.set_xlabel("Actual median house value ($100,000)")
ax.set_ylabel("Predicted median house value ($100,000)")
ax.text(0.04, 0.93, f"R$^2$ = {RESULTS['final_test_metrics']['R2']:.3f}\nRMSE = {RESULTS['final_test_metrics']['RMSE']:.3f}",
        transform=ax.transAxes, va="top", bbox=dict(boxstyle="round", fc="white", ec="gray"))
ax.legend(loc="lower right")
save_fig("fig4_actual_vs_predicted")

# %%
# Figure 5 - residual distribution
fig, ax = plt.subplots(figsize=(7, 4.2))
sns.histplot(residuals, bins=60, kde=True, color="#8c5a2b", ax=ax)
ax.axvline(0, color="black", ls="--", label="Zero error")
ax.axvline(residuals.mean(), color="crimson", ls=":", label=f"Mean residual = {residuals.mean():.3f}")
ax.set_title(f"Prediction Residual Distribution - {final_name}")
ax.set_xlabel("Residual = actual - predicted ($100,000)")
ax.set_ylabel("Number of test samples")
ax.legend()
save_fig("fig5_residual_distribution")

# %%
# Figure 6 - training loss curves (both configurations)
fig, ax = plt.subplots(figsize=(7, 4.2))
for (name, mlp), colour in zip(models.items(), ["#1f77b4", "#d62728"]):
    ax.plot(range(1, len(mlp.loss_curve_) + 1), mlp.loss_curve_, color=colour, lw=2, label=f"{name} - training loss")
    best_ep = int(np.argmax(mlp.validation_scores_))  # epoch whose weights early stopping keeps
    ax.plot(best_ep + 1, mlp.loss_curve_[best_ep], "o", color=colour, ms=7)
ax.set_yscale("log")
ax.set_title("Training Loss Curve (Adam, ReLU)")
ax.set_xlabel("Epoch")
ax.set_ylabel("Training loss, MSE/2 + L2 term (log scale)")
ax.plot([], [], "ko", label="Best validation epoch (weights kept)")
ax.legend()
save_fig("fig6_training_loss_curve")

# %%
# Figure 7 - validation R2 during training (early-stopping signal)
fig, ax = plt.subplots(figsize=(7, 4.2))
for (name, mlp), colour in zip(models.items(), ["#1f77b4", "#d62728"]):
    ax.plot(range(1, len(mlp.validation_scores_) + 1), mlp.validation_scores_, color=colour, lw=2, label=name)
ax.set_ylim(0.5, 0.9)
ax.set_title("Internal Validation R$^2$ per Epoch (Early Stopping)")
ax.set_xlabel("Epoch")
ax.set_ylabel("Validation R$^2$")
ax.legend(loc="lower right")
save_fig("fig7_validation_curve")

# %% [markdown]
# ## 8. Results summary

# %%
rows = []
for name, r in comparison.items():
    rows.append({"Model": name, "MAE": r["test"]["MAE"], "MSE": r["test"]["MSE"],
                 "RMSE": r["test"]["RMSE"], "R2": r["test"]["R2"],
                 "Params": r.get("n_parameters", "-"), "Epochs": r.get("epochs_run", "-")})
summary = pd.DataFrame(rows).round(4)
print(summary.to_string(index=False))

with open(BASE / "results.json", "w") as fh:
    json.dump(RESULTS, fh, indent=2)
print("\nSaved results.json and figures to", FIG_DIR)
