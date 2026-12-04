#The script implements an end-to-end, reproducible PyTorch pipeline for sequential transaction risk modeling, 
#designed to demonstrate out-of-time robustness, imbalanced-class optimization, and model explainability on a 
# standard laptop.Sequential Event Simulation with Temporal Drift (generate_transaction_sequences): 
# Generates 6,000 multivariate customer transaction sequences (12 time steps each, 5 features per step: amount, 
# inter-transaction time gap, balance utilization ratio, cross-border flag, and channel risk) with a 5% positive fraud rate. 
# Positive cases embed a two-step behavioral pattern—a rapid, low-dollar card-testing probe followed by a large, 
# balance-draining transfer—while a gradual drift factor shifts baseline behavior over time.
# Leakage-Free Chronological Splitting (chronological_split_and_scale): Sorts all sequences strictly by timestamp into Train (70%),
#  Validation (15%), and future out-of-time Test (15%) splits. Feature standardization (mean and std) is computed solely 
# on the training split to prevent data leakage and evaluate how well the model generalizes to future distribution shift.
# Lightweight Sequence Transformer (TransactionRiskTransformer): Projects each transaction step into a 32-dimensional embedding space,
#  adds learnable positional embeddings to preserve event order, and passes the sequence through a 2-layer Pre-LayerNorm Transformer 
# encoder with mean pooling to capture cross-step behavioral patterns.Controlled Loss-Function Ablation (BinaryFocalLoss vs. 
# BCEWithLogitsLoss): Trains two identical Transformer models from the same random seed to compare standard Class-Weighted Binary 
# Cross-Entropy against Focal Loss ($\alpha=0.75, \gamma=2.0$). Models are evaluated on out-of-time PR-AUC (minority-class ranking),
#  ROC-AUC, and Brier Score (probability calibration, where heavy positive class weighting in BCE often inflates predicted probabilities).Step- and Feature-Level Explainability (integrated_gradients_attribution): Takes the highest-risk customer sequence in the test set and computes Integrated Gradients from an all-zero baseline to the observed sequence, decomposing the predicted risk score into individual feature attributions and pinpointing the exact transaction step (t = peak_step) that triggered the alert.


# Import standard library math utilities for numerical calculations
import math
# Import Python's built-in random module to control deterministic seeding
import random
# Import copy so we can save the best model weights in memory during validation
import copy

# Import NumPy for array manipulation and data preprocessing
import numpy as np
# Import core PyTorch library for tensor operations and automatic differentiation
import torch
# Import PyTorch neural network building blocks (Linear, LayerNorm, Transformer, etc.)
import torch.nn as nn
# Import stateless PyTorch functional operations (sigmoid, binary_cross_entropy_with_logits)
import torch.nn.functional as F
# Import Dataset and DataLoader utilities for mini-batch iteration
from torch.utils.data import TensorDataset, DataLoader

# Import standard imbalanced-classification and probability-calibration metrics from scikit-learn
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss


def set_seed(seed: int = 42) -> None:
    """Fix all random seeds so experiments are strictly reproducible."""
    # Seed Python's built-in random number generator
    random.seed(seed)
    # Seed NumPy's random number generator
    np.random.seed(seed)
    # Seed PyTorch's CPU random number generator
    torch.manual_seed(seed)
    # Seed PyTorch's CUDA random number generators (if an NVIDIA GPU is present)
    torch.cuda.manual_seed_all(seed)


def generate_transaction_sequences(
    num_sequences: int = 6000,
    seq_len: int = 12,
    fraud_rate: float = 0.05,
):
    """
    Generate realistic multivariate customer transaction sequences with temporal drift.
    Note: To use a real CSV (e.g., PaySim or IEEE-CIS), replace this function with a pandas
    groupby('account_id') window builder returning (X, y, end_timestamps, feature_names).
    """
    # Define human-readable names for the 5 features recorded at each transaction step
    feature_names = [
        "log_amount",        # Log-scaled dollar value of the transaction
        "log_time_delta",    # Log-scaled seconds elapsed since the prior transaction
        "balance_ratio",     # Fraction of available account balance spent in this transaction
        "is_international",  # Binary flag (1.0 = cross-border transaction, 0.0 = domestic)
        "channel_risk",      # Continuous risk score [0, 1] of the merchant/device channel
    ]
    # Store the total number of features per transaction step (F = 5)
    num_features = len(feature_names)

    # Create monotonically increasing end-timestamps (in hours) to simulate chronological arrival
    end_timestamps = np.sort(np.random.uniform(0.0, 720.0, size=num_sequences))

    # Allocate a 3D float32 array of shape (num_sequences, seq_len, num_features)
    X = np.zeros((num_sequences, seq_len, num_features), dtype=np.float32)
    # Allocate a 1D binary label array of shape (num_sequences,) where 1 = high-risk sequence
    y = np.zeros(num_sequences, dtype=np.int64)

    # Loop over every simulated customer sequence
    for i in range(num_sequences):
        # Compute a gradual temporal drift factor (0.0 at start -> 0.4 at end of month)
        # This tests whether our model stays robust under out-of-time distribution shift
        drift = 0.4 * (end_timestamps[i] / 720.0)

        # Sample baseline normal transaction amounts (log-normal distribution)
        X[i, :, 0] = np.random.normal(loc=3.5 + drift, scale=0.8, size=seq_len)
        # Sample normal time gaps between transactions (roughly minutes to hours in log-seconds)
        X[i, :, 1] = np.random.normal(loc=8.5, scale=1.2, size=seq_len)
        # Sample low baseline balance utilization ratios using a Beta distribution
        X[i, :, 2] = np.random.beta(a=1.5, b=12.0, size=seq_len)
        # Sample occasional international transactions (8% baseline probability)
        X[i, :, 3] = np.random.binomial(n=1, p=0.08, size=seq_len)
        # Sample low baseline merchant/channel risk scores
        X[i, :, 4] = np.random.beta(a=2.0, b=8.0, size=seq_len)

        # Decide randomly whether this sequence represents a high-risk / fraudulent event chain
        if np.random.rand() < fraud_rate:
            # Mark sequence label as positive (1)
            y[i] = 1
            # Pick a random index near the end of the sequence where the attack escalates
            spike_idx = np.random.randint(seq_len - 4, seq_len)
            # Step 1 of pattern: rapid small "card-testing" probe right before the main transfer
            X[i, spike_idx - 1, 0] = np.random.normal(loc=1.2, scale=0.3)
            # Very short time gap (rapid automated burst) between probe and main transaction
            X[i, spike_idx - 1, 1] = np.random.normal(loc=2.0, scale=0.5)
            # Step 2 of pattern: large anomalous withdrawal/transfer amount
            X[i, spike_idx, 0] = np.random.normal(loc=6.8 + drift, scale=0.5)
            # Rapid follow-up timing
            X[i, spike_idx, 1] = np.random.normal(loc=2.5, scale=0.6)
            # High fraction of account balance drained in a single event
            X[i, spike_idx, 2] = np.random.uniform(0.75, 0.99)
            # Elevated likelihood of cross-border routing
            X[i, spike_idx, 3] = 1.0
            # Elevated channel risk score
            X[i, spike_idx, 4] = np.random.uniform(0.65, 0.98)

    # Return the sequence tensor, labels, timestamps, and feature names
    return X, y, end_timestamps, feature_names


def chronological_split_and_scale(X: np.ndarray, y: np.ndarray, timestamps: np.ndarray):
    """
    Split sequences strictly by time (Train -> Val -> Test) to prevent target leakage,
    and fit feature standardization statistics ONLY on the training set.
    """
    # Sort indices in ascending chronological order by sequence end timestamp
    order = np.argsort(timestamps)
    # Reorder feature sequences chronologically
    X = X[order]
    # Reorder binary labels chronologically
    y = y[order]

    # Compute the total number of sequences
    n = len(X)
    # Use the earliest 70% of sequences for training
    train_end = int(0.70 * n)
    # Use the next 15% (70% to 85%) for validation and checkpoint selection
    val_end = int(0.85 * n)

    # Slice training, validation, and future out-of-time test splits
    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]

    # Compute per-feature mean across all training sequences and time steps (shape: (1, 1, F))
    mean = X_train.mean(axis=(0, 1), keepdims=True)
    # Compute per-feature standard deviation on training data only, adding 1e-6 for safety
    std = X_train.std(axis=(0, 1), keepdims=True) + 1e-6

    # Standardize train, validation, and test sets using ONLY training statistics
    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std
    X_test = (X_test - mean) / std

    # Return scaled splits as a dictionary for clean downstream access
    return {
        "X_train": X_train, "y_train": y_train,
        "X_val": X_val, "y_val": y_val,
        "X_test": X_test, "y_test": y_test,
    }


class TransactionRiskTransformer(nn.Module):
    """Lightweight Transformer Encoder for multivariate transaction sequence classification."""

    def __init__(
        self,
        num_features: int,
        seq_len: int,
        d_model: int = 32,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        # Initialize the parent nn.Module class
        super().__init__()
        # Linear projection mapping raw transaction features (F) into hidden dimension (d_model)
        self.input_proj = nn.Linear(num_features, d_model)
        # Learnable positional embeddings so the Transformer knows transaction order (step 0..L-1)
        self.pos_emb = nn.Parameter(torch.zeros(1, seq_len, d_model))
        # Initialize positional embeddings with small normal values
        nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)

        # Define a single Pre-LayerNorm Transformer encoder block with batch_first=True
        # Input/output tensor shape is (batch_size, seq_len, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        # Stack `num_layers` Transformer encoder layers
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        # Final LayerNorm before pooling and classification
        self.norm = nn.LayerNorm(d_model)
        # Linear classification head producing a single risk logit per sequence
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Project input shape (B, L, F) -> (B, L, d_model) and add positional embeddings
        h = self.input_proj(x) + self.pos_emb
        # Apply multi-head self-attention across all transaction steps in the sequence
        h = self.encoder(h)
        # Normalize hidden representations across the feature dimension
        h = self.norm(h)
        # Average-pool across the time dimension (dim=1) to get sequence embedding (B, d_model)
        pooled = h.mean(dim=1)
        # Project to a scalar logit per sequence and squeeze trailing dimension -> shape (B,)
        logits = self.head(pooled).squeeze(-1)
        # Return raw unnormalized logits (compatible with BCEWithLogitsLoss and FocalLoss)
        return logits


class BinaryFocalLoss(nn.Module):
    """
    Focal Loss for imbalanced binary classification:
    Down-weights easy negative sequences so training focuses on hard borderline cases.
    """

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0):
        # Initialize parent nn.Module
        super().__init__()
        # Weighting factor for the positive (minority) class
        self.alpha = alpha
        # Focusing parameter gamma (gamma=0 reduces to weighted BCE; gamma=2 focuses on hard cases)
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Compute standard per-example binary cross-entropy loss from raw logits
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        # Convert logits into predicted probabilities in [0, 1]
        probs = torch.sigmoid(logits)
        # Compute p_t: probability assigned to the true class (p if y=1 else 1-p)
        p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
        # Compute class-balancing weight alpha_t
        alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
        # Apply focal modulation factor (1 - p_t)^gamma and return batch mean
        focal_loss = alpha_t * ((1.0 - p_t) ** self.gamma) * bce
        return focal_loss.mean()


def evaluate_model(model: nn.Module, loader: DataLoader, device: torch.device):
    """Run inference without gradient tracking and compute PR-AUC, ROC-AUC, and Brier Score."""
    # Switch model to evaluation mode (disables dropout)
    model.eval()
    # Lists to collect predicted probabilities and ground-truth labels across batches
    all_probs, all_targets = [], []

    # Disable autograd to save memory and speed up evaluation
    with torch.no_grad():
        # Iterate over batches in the evaluation DataLoader
        for batch_x, batch_y in loader:
            # Move inputs to the active compute device (CPU or GPU)
            batch_x = batch_x.to(device)
            # Compute raw logits from the Transformer
            logits = model(batch_x)
            # Convert logits to probabilities via sigmoid and move back to CPU NumPy array
            probs = torch.sigmoid(logits).cpu().numpy()
            # Append batch predictions and ground-truth labels
            all_probs.append(probs)
            all_targets.append(batch_y.numpy())

    # Concatenate all batches into 1D NumPy arrays
    y_prob = np.concatenate(all_probs)
    y_true = np.concatenate(all_targets)

    # Compute Precision-Recall AUC (primary metric for severely imbalanced fraud/risk data)
    pr_auc = average_precision_score(y_true, y_prob)
    # Compute ROC-AUC for ranking comparison
    roc_auc = roc_auc_score(y_true, y_prob)
    # Compute Brier Score (mean squared probability error; lower = better probability calibration)
    brier = brier_score_loss(y_true, y_prob)

    # Return metrics and predicted probabilities
    return {"pr_auc": pr_auc, "roc_auc": roc_auc, "brier": brier, "probs": y_prob}


def train_experiment(
    splits: dict,
    loss_name: str,
    criterion: nn.Module,
    device: torch.device,
    epochs: int = 12,
    batch_size: int = 128,
    lr: float = 2e-3,
):
    """Train a TransactionRiskTransformer with a given loss objective and evaluate on Test."""
    # Reset seed before each experiment so both loss functions start from identical weights
    set_seed(42)

    # Wrap training NumPy arrays into PyTorch TensorDatasets (float32 features, float32 targets)
    train_ds = TensorDataset(
        torch.tensor(splits["X_train"], dtype=torch.float32),
        torch.tensor(splits["y_train"], dtype=torch.float32),
    )
    # Wrap validation NumPy arrays into a TensorDataset
    val_ds = TensorDataset(
        torch.tensor(splits["X_val"], dtype=torch.float32),
        torch.tensor(splits["y_val"], dtype=torch.float32),
    )
    # Wrap test NumPy arrays into a TensorDataset
    test_ds = TensorDataset(
        torch.tensor(splits["X_test"], dtype=torch.float32),
        torch.tensor(splits["y_test"], dtype=torch.float32),
    )

    # Create DataLoaders (shuffle training batches; keep validation and test deterministic)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    # Extract sequence length (L) and feature count (F) from training tensor shape
    _, seq_len, num_features = splits["X_train"].shape
    # Instantiate the lightweight Transformer model and move it to CPU/GPU
    model = TransactionRiskTransformer(num_features=num_features, seq_len=seq_len).to(device)
    # Use AdamW optimizer with weight decay for regularized training
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)

    # Track best validation PR-AUC and corresponding model weights
    best_val_pr = -1.0
    best_weights = None

    # Print header for the current ablation run
    print(f"\n--- Training with {loss_name} ---")
    # Loop over training epochs
    for epoch in range(1, epochs + 1):
        # Set model to training mode (enables dropout)
        model.train()
        # Accumulate epoch training loss
        running_loss = 0.0

        # Iterate over mini-batches
        for batch_x, batch_y in train_loader:
            # Move inputs and targets to compute device
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            # Clear gradients from the previous optimization step
            optimizer.zero_grad()
            # Forward pass: compute predicted logits
            logits = model(batch_x)
            # Compute loss (either Weighted BCE or Focal Loss)
            loss = criterion(logits, batch_y)
            # Backward pass: compute gradients of loss w.r.t. model parameters
            loss.backward()
            # Clip gradient norms to prevent occasional gradient spikes
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            # Update model weights
            optimizer.step()
            # Accumulate weighted batch loss
            running_loss += loss.item() * len(batch_x)

        # Compute average training loss for the epoch
        train_loss = running_loss / len(train_ds)
        # Evaluate current checkpoint on the validation set
        val_metrics = evaluate_model(model, val_loader, device)

        # Save model weights if validation PR-AUC improved
        if val_metrics["pr_auc"] > best_val_pr:
            best_val_pr = val_metrics["pr_auc"]
            best_weights = copy.deepcopy(model.state_dict())

        # Log progress every 3 epochs
        if epoch % 3 == 0 or epoch == epochs:
            print(
                f"Epoch {epoch:02d}/{epochs:02d} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val PR-AUC: {val_metrics['pr_auc']:.4f} | "
                f"Val Brier: {val_metrics['brier']:.4f}"
            )

    # Load the best validation checkpoint before running final out-of-time test evaluation
    model.load_state_dict(best_weights)
    # Evaluate on the held-out future test split
    test_metrics = evaluate_model(model, test_loader, device)
    # Return both the trained model and its test metrics
    return model, test_metrics


def integrated_gradients_attribution(
    model: nn.Module,
    sample: torch.Tensor,
    device: torch.device,
    steps: int = 30,
) -> np.ndarray:
    """
    Compute Integrated Gradients attribution for a single transaction sequence (shape: 1, L, F).
    Returns a (L, F) matrix showing how much each step and feature contributed to the risk score.
    """
    # Put model in evaluation mode so dropout is deterministic
    model.eval()
    # Move single input sequence to device (shape: (1, seq_len, num_features))
    sample = sample.to(device)
    # Define an all-zeros reference baseline (represents average standardized behavior)
    baseline = torch.zeros_like(sample)

    # Create interpolation scalars alpha in [0, 1] of shape (steps, 1, 1)
    alphas = torch.linspace(0.0, 1.0, steps, device=device).view(steps, 1, 1)
    # Generate `steps` interpolated sequences along the straight line from baseline to sample
    interpolated = baseline + alphas * (sample - baseline)
    # Enable gradient tracking with respect to the interpolated input tensor
    interpolated.requires_grad_(True)

    # Forward pass on all interpolated sequences simultaneously -> shape (steps,)
    logits = model(interpolated)
    # Convert logits to predicted probabilities
    probs = torch.sigmoid(logits)
    # Sum probabilities across steps and backpropagate to get input gradients
    probs.sum().backward()

    # Average the gradients across all `steps` interpolation points -> shape (1, L, F)
    avg_grads = interpolated.grad.mean(dim=0, keepdim=True)
    # Multiply average gradients by (input - baseline) per the Integrated Gradients formula
    attributions = (sample - baseline) * avg_grads
    # Squeeze batch dimension and return as a (seq_len, num_features) NumPy array
    return attributions.squeeze(0).detach().cpu().numpy()


def main():
    """Run the end-to-end sequential risk modeling, loss ablation, and explainability pipeline."""
    # Set global random seeds for reproducibility
    set_seed(42)
    # Automatically use GPU if available, otherwise run smoothly on laptop CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Print active hardware device
    print(f"Running on device: {device}")

    # Step 1: Generate chronological multivariate transaction sequences
    X, y, timestamps, feature_names = generate_transaction_sequences(
        num_sequences=6000, seq_len=12, fraud_rate=0.05
    )
    # Step 2: Apply strict chronological split and leakage-free feature scaling
    splits = chronological_split_and_scale(X, y, timestamps)
    # Print dataset split sizes and positive class prevalence
    print(
        f"Splits -> Train: {len(splits['y_train'])} | "
        f"Val: {len(splits['y_val'])} | "
        f"Test: {len(splits['y_test'])} (Positive rate: {splits['y_test'].mean():.2%})"
    )

    # Compute positive class weight (negatives / positives) for standard Weighted BCE
    num_pos = splits["y_train"].sum()
    num_neg = len(splits["y_train"]) - num_pos
    pos_weight = torch.tensor([num_neg / num_pos], dtype=torch.float32, device=device)

    # Step 3A: Train baseline Transformer with Class-Weighted Binary Cross-Entropy
    bce_criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    _, bce_test = train_experiment(
        splits, "Class-Weighted BCE", bce_criterion, device
    )

    # Step 3B: Train Transformer with Focal Loss (alpha=0.75, gamma=2.0)
    focal_criterion = BinaryFocalLoss(alpha=0.75, gamma=2.0)
    focal_model, focal_test = train_experiment(
        splits, "Focal Loss (gamma=2.0)", focal_criterion, device
    )

    # Step 4: Print side-by-side Out-of-Time Test comparison table
    print("\n=== Out-of-Time Test Set Comparison ===")
    print(f"{'Objective':<24} | {'PR-AUC':<8} | {'ROC-AUC':<8} | {'Brier (Calib.)':<14}")
    print("-" * 64)
    print(
        f"{'Class-Weighted BCE':<24} | "
        f"{bce_test['pr_auc']:<8.4f} | "
        f"{bce_test['roc_auc']:<8.4f} | "
        f"{bce_test['brier']:<14.4f}"
    )
    print(
        f"{'Focal Loss (gamma=2.0)':<24} | "
        f"{focal_test['pr_auc']:<8.4f} | "
        f"{focal_test['roc_auc']:<8.4f} | "
        f"{focal_test['brier']:<14.4f}"
    )

    # Step 5: Explainability — Inspect the highest-risk sequence in the test set
    top_idx = int(np.argmax(focal_test["probs"]))
    # Extract that single sequence as a tensor of shape (1, seq_len, num_features)
    top_sample = torch.tensor(splits["X_test"][top_idx : top_idx + 1], dtype=torch.float32)
    # Compute Integrated Gradients attribution matrix of shape (seq_len, num_features)
    attr_matrix = integrated_gradients_attribution(focal_model, top_sample, device)

    # Print risk probability and feature-level attribution summary for the flagged customer
    print(
        f"\n=== Explainability (Integrated Gradients) for Top Flagged Test Sequence #{top_idx} ==="
    )
    print(
        f"True Label: {splits['y_test'][top_idx]} | "
        f"Predicted Risk Probability: {focal_test['probs'][top_idx]:.4f}"
    )
    # Sum attributions across time steps to see overall feature importance for this customer
    total_feature_attr = attr_matrix.sum(axis=0)
    for name, score in zip(feature_names, total_feature_attr):
        print(f"  {name:<18}: {score:+.4f}")

    # Find which specific transaction step (0 to seq_len-1) contributed most to the risk alert
    step_scores = attr_matrix.sum(axis=1)
    peak_step = int(np.argmax(step_scores))
    print(
        f"Peak Risk Trigger Step: Transaction t={peak_step} "
        f"(Step Attribution: {step_scores[peak_step]:+.4f})"
    )



# Standard Python entry-point guard so functions can also be imported cleanly in tests
if __name__ == "__main__":
    main()