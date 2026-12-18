import math  # Standard library module for mathematical constants like pi
import torch  # Core PyTorch library for tensors, autograd, and compute devices
import torch.nn as nn  # Neural network layers, activations, and loss functions
from torch.utils.data import DataLoader, TensorDataset  # Mini-batching helpers

torch.manual_seed(42)  # Fix RNG seed so data, splits, and init are reproducible

if torch.cuda.is_available():  # Check if an NVIDIA CUDA GPU is available
    device = torch.device("cuda")  # Use NVIDIA GPU if present
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():  # Check Apple Silicon Metal GPU
    device = torch.device("mps")  # Use M-series Mac GPU if present
else:  # Default fallback for standard laptops without a supported GPU
    device = torch.device("cpu")  # Use laptop CPU (plenty fast for a small MLP)
print(f"Using device: {device}")  # Print the selected device for confirmation


def make_spiral_data(num_classes=3, samples_per_class=300):  # Build a non-linear 2D toy dataset
    total_samples = num_classes * samples_per_class  # Total rows across all classes (900 here)
    X = torch.zeros(total_samples, 2)  # Placeholder for 2D input features (shape: N x 2)
    y = torch.zeros(total_samples, dtype=torch.long)  # Class indices must be int64 for CrossEntropyLoss

    for c in range(num_classes):  # Generate one curved spiral arm per class
        start = c * samples_per_class  # Starting row index for class c
        end = start + samples_per_class  # Ending row index (exclusive) for class c
        base_angle = c * (2.0 * math.pi / num_classes)  # Evenly space arms by 120 degrees (2*pi/3)
        radius = torch.linspace(0.1, 1.0, samples_per_class)  # Distance from origin grows smoothly
        noise = torch.randn(samples_per_class) * 0.25  # Gaussian angular noise so classes aren't trivial
        angle = base_angle + radius * 4.0 + noise  # Twist angle increases linearly with radius
        X[start:end, 0] = radius * torch.cos(angle)  # Convert polar (r, angle) to x-coordinate
        X[start:end, 1] = radius * torch.sin(angle)  # Convert polar (r, angle) to y-coordinate
        y[start:end] = c  # Assign integer label c to every point in this arm

    return X, y  # Return feature tensor (900, 2) and label tensor (900,)


X, y = make_spiral_data(num_classes=3, samples_per_class=300)  # Create 900 synthetic 2D spiral points
perm = torch.randperm(X.size(0))  # Random permutation of indices to shuffle classes before splitting
X, y = X[perm], y[perm]  # Reorder inputs and labels identically so pairs stay aligned

split_idx = int(0.8 * X.size(0))  # Reserve 80% (720) for training and 20% (180) for validation
X_train, y_train = X[:split_idx], y[:split_idx]  # Slice out the training split
X_val, y_val = X[split_idx:], y[split_idx:]  # Slice out the held-out validation split

train_mean = X_train.mean(dim=0, keepdim=True)  # Feature-wise mean from training data only (shape: 1 x 2)
train_std = X_train.std(dim=0, keepdim=True).clamp_min(1e-8)  # Safe std avoiding division by zero
X_train = (X_train - train_mean) / train_std  # Standardize train features (approx. mean 0, std 1)
X_val = (X_val - train_mean) / train_std  # Reuse train stats on val to prevent data leakage

train_ds = TensorDataset(X_train, y_train)  # Wrap train tensors so DataLoader can index (x, y) pairs
val_ds = TensorDataset(X_val, y_val)  # Wrap validation tensors into a PyTorch Dataset
train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)  # Shuffle mini-batches each epoch
val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)  # Order doesn't matter during evaluation


class MLP(nn.Module):  # Multi-Layer Perceptron inheriting PyTorch's base module class
    def __init__(self, in_dim, hidden_dims, out_dim, dropout=0.1):  # Configure input, hidden, and output sizes
        super().__init__()  # Initialize nn.Module internals before attaching any layers
        layers = []  # Python list collecting layers in forward order
        prev_dim = in_dim  # Tracks the input width expected by the next Linear layer

        for hidden_dim in hidden_dims:  # Repeat one block for each hidden layer size
            layers.append(nn.Linear(prev_dim, hidden_dim))  # Dense transform: y = x @ W.T + b
            layers.append(nn.LayerNorm(hidden_dim))  # Normalize each sample's hidden activations
            layers.append(nn.GELU())  # Smooth non-linearity (classic alternative: nn.ReLU())
            layers.append(nn.Dropout(p=dropout))  # Randomly zero p fraction of units during training only
            prev_dim = hidden_dim  # Update width for the following layer

        layers.append(nn.Linear(prev_dim, out_dim))  # Output head emits raw unnormalized logits
        self.network = nn.Sequential(*layers)  # Chain all layers into a single callable module

    def forward(self, x):  # Defines computation for input tensor x of shape (batch_size, in_dim)
        return self.network(x)  # Output raw logits of shape (batch_size, out_dim)


model = MLP(in_dim=2, hidden_dims=[64, 64], out_dim=3, dropout=0.1).to(device)  # Build model on device
num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)  # Count trainable weights/biases
print(f"Trainable parameters: {num_params}")  # Verify model size (4,803 params for this config)

criterion = nn.CrossEntropyLoss()  # Combines LogSoftmax + NLLLoss; takes raw logits + class indices
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-4)  # Adaptive optimizer + L2 decay
epochs = 150  # Total full passes through the training dataset

for epoch in range(1, epochs + 1):  # Run training + validation for each epoch
    model.train()  # Enable training behavior (Dropout active)
    train_loss_sum = 0.0  # Accumulate loss weighted by batch size for exact averaging
    train_correct = 0  # Accumulate number of correct training predictions

    for xb, yb in train_loader:  # Iterate over shuffled training mini-batches
        xb = xb.to(device)  # Move feature batch to selected device
        yb = yb.to(device)  # Move label batch to selected device

        optimizer.zero_grad()  # Clear stale gradients accumulated from the previous step
        logits = model(xb)  # Forward pass: compute raw class scores of shape (batch_size, 3)
        loss = criterion(logits, yb)  # Compute scalar mean cross-entropy loss over the batch
        loss.backward()  # Backpropagate to compute d(loss)/d(param) for all trainable params
        optimizer.step()  # Update model weights using AdamW's step rule

        train_loss_sum += loss.item() * xb.size(0)  # Scale batch mean loss by actual batch size
        preds = logits.argmax(dim=1)  # Choose class index with largest logit per sample
        train_correct += (preds == yb).sum().item()  # Add count of exact label matches

    train_loss = train_loss_sum / len(train_loader.dataset)  # Exact mean training loss per sample
    train_acc = train_correct / len(train_loader.dataset)  # Training classification accuracy in [0, 1]

    model.eval()  # Switch to evaluation mode (Dropout disabled for deterministic outputs)
    val_loss_sum = 0.0  # Accumulate batch-size-weighted validation loss
    val_correct = 0  # Accumulate correct validation predictions

    with torch.no_grad():  # Disable autograd graph tracking to save memory and speed up eval
        for xb, yb in val_loader:  # Iterate over held-out validation mini-batches
            xb = xb.to(device)  # Move validation features to selected device
            yb = yb.to(device)  # Move validation labels to selected device
            logits = model(xb)  # Forward pass without storing activations for backprop
            loss = criterion(logits, yb)  # Compute validation cross-entropy loss
            val_loss_sum += loss.item() * xb.size(0)  # Accumulate exact sample-weighted loss
            preds = logits.argmax(dim=1)  # Pick highest-scoring class index per sample
            val_correct += (preds == yb).sum().item()  # Count correct validation predictions

    val_loss = val_loss_sum / len(val_loader.dataset)  # Exact mean validation loss per sample
    val_acc = val_correct / len(val_loader.dataset)  # Validation classification accuracy in [0, 1]

    if epoch == 1 or epoch % 30 == 0:  # Log initial progress and then every 30 epochs
        print(  # Print training and validation metrics side by side
            f"Epoch {epoch:3d}/{epochs} | "  # Zero-padded epoch counter
            f"train loss {train_loss:.4f} acc {train_acc:.3f} | "  # Train stats
            f"val loss {val_loss:.4f} acc {val_acc:.3f}"  # Val stats
        )  # End print call

sample_x = X_val[:1].to(device)  # Grab one validation example while keeping batch dim: shape (1, 2)
with torch.no_grad():  # Run inference without tracking gradients
    sample_logits = model(sample_x)  # Compute raw output logits of shape (1, 3)
    sample_probs = torch.softmax(sample_logits, dim=1)  # Convert logits into probabilities summing to 1
    pred_class = sample_probs.argmax(dim=1).item()  # Extract predicted class label as a Python int

probs_rounded = [round(p, 3) for p in sample_probs[0].cpu().tolist()]  # Format probs cleanly on CPU
print(f"Sample true class: {y_val[0].item()} | predicted: {pred_class} | probs: {probs_rounded}")  # Show check