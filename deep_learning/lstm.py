import math  # Standard library module for mathematical constants like pi
import torch  # Core PyTorch library for tensors, autograd, and compute devices
import torch.nn as nn  # Neural network layers and loss functions
from torch.utils.data import DataLoader, TensorDataset  # Mini-batching helpers

torch.manual_seed(42)  # Fix RNG seed so data noise, shuffling, and init are reproducible

if torch.cuda.is_available():  # Check if an NVIDIA CUDA GPU is available
    device = torch.device("cuda")  # Use NVIDIA GPU if present
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():  # Check Apple Silicon GPU
    device = torch.device("mps")  # Use M-series Mac GPU if present
else:  # Default fallback for standard laptops without a supported GPU
    device = torch.device("cpu")  # Use laptop CPU (plenty fast for a small LSTM)
print(f"Using device: {device}")  # Print the selected device for confirmation

num_points = 1000  # Total time steps in our synthetic time series
t = torch.linspace(0.0, 40.0 * math.pi, num_points)  # Time grid spanning 20 full sine cycles
series = torch.sin(t) + 0.05 * torch.randn(num_points)  # Noisy sine wave (shape: 1000,)

raw_split = int(0.8 * num_points)  # First 80% (800 steps) for train, last 20% (200) for val
train_raw = series[:raw_split]  # Chronological training segment (no future leakage)
val_raw = series[raw_split:]  # Held-out future validation segment

train_mean = train_raw.mean()  # Mean computed from training segment only
train_std = train_raw.std().clamp_min(1e-8)  # Safe std avoiding division by zero
train_scaled = (train_raw - train_mean) / train_std  # Standardize train values (mean 0, std 1)
val_scaled = (val_raw - train_mean) / train_std  # Reuse train stats on val to prevent leakage


def make_windows(data, seq_len=20):  # Slice a 1D series into (input sequence, next value) pairs
    xs, ys = [], []  # Lists to collect input windows and scalar targets
    for i in range(len(data) - seq_len):  # Stop early so target index i + seq_len stays in bounds
        xs.append(data[i : i + seq_len])  # Past seq_len steps as the input sequence
        ys.append(data[i + seq_len])  # Immediately following step as the regression target
    X = torch.stack(xs).unsqueeze(-1)  # Shape: (N, seq_len, 1) -> last dim is feature count
    y = torch.stack(ys).unsqueeze(-1)  # Shape: (N, 1) -> matches linear head output shape
    return X, y  # Return windowed sequence tensors


seq_len = 20  # Number of past time steps the LSTM sees per prediction
X_train, y_train = make_windows(train_scaled, seq_len=seq_len)  # Shapes: (780, 20, 1) and (780, 1)
X_val, y_val = make_windows(val_scaled, seq_len=seq_len)  # Shapes: (180, 20, 1) and (180, 1)

train_ds = TensorDataset(X_train, y_train)  # Wrap train tensors into a PyTorch Dataset
val_ds = TensorDataset(X_val, y_val)  # Wrap validation tensors into a PyTorch Dataset
train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)  # Shuffle train windows each epoch
val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)  # Keep validation order fixed


class SimpleLSTM(nn.Module):  # Many-to-one LSTM for next-step continuous regression
    def __init__(self, input_size, hidden_size, output_size, num_layers=1, dropout=0.0):  # Config
        super().__init__()  # Initialize nn.Module internals before attaching layers
        self.hidden_size = hidden_size  # Store hidden/cell width so forward() can build h0 and c0
        self.num_layers = num_layers  # Store stacked LSTM layer count so forward() can build states
        self.lstm = nn.LSTM(  # Gates: input (i), forget (f), cell candidate (g), output (o)
            input_size=input_size,  # Number of features at each time step (1 for univariate wave)
            hidden_size=hidden_size,  # Size of both hidden state h_t and cell state c_t
            num_layers=num_layers,  # Number of stacked recurrent layers
            batch_first=True,  # Expect input/output shape (batch_size, seq_len, features)
            dropout=dropout if num_layers > 1 else 0.0,  # Dropout only applies between stacked layers
        )  # End nn.LSTM definition
        self.head = nn.Linear(hidden_size, output_size)  # Map final hidden state to predicted value

    def forward(self, x):  # Forward pass for input tensor x of shape (batch_size, seq_len, input_size)
        h0 = torch.zeros(  # Initialize short-term hidden state h_0 to zeros
            self.num_layers,  # First dim is always num_layers (even when batch_first=True)
            x.size(0),  # Second dim is current batch size
            self.hidden_size,  # Third dim is hidden state width
            device=x.device,  # Keep h0 on the same device as input x
            dtype=x.dtype,  # Match input floating-point precision
        )  # End h0 creation
        c0 = torch.zeros(  # Initialize long-term cell state c_0 to zeros (same shape as h0)
            self.num_layers,  # First dim is num_layers (for unidirectional LSTM)
            x.size(0),  # Second dim is current batch size
            self.hidden_size,  # Third dim is cell state width
            device=x.device,  # Keep c0 on the same device as input x
            dtype=x.dtype,  # Match input floating-point precision
        )  # End c0 creation
        out, (h_n, c_n) = self.lstm(x, (h0, c0))  # out: (batch, seq, hidden); states: (layers, batch, hidden)
        last_hidden = out[:, -1, :]  # Final time-step hidden state (matches h_n[-1], not c_n[-1])
        return self.head(last_hidden)  # Return next-step prediction of shape (batch_size, output_size)


model = SimpleLSTM(input_size=1, hidden_size=32, output_size=1, num_layers=1).to(device)  # Move to device
num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)  # Count trainable params
print(f"Trainable parameters: {num_params}")  # Prints 4513 (4480 LSTM + 33 Linear head)

criterion = nn.MSELoss()  # Mean squared error loss for continuous regression
optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)  # Adaptive optimizer for smooth updates

baseline_mse = criterion(X_val[:, -1, :], y_val).item()  # Sanity check: predict last seen value as-is
print(f"Persistence baseline val MSE (scaled): {baseline_mse:.4f}")  # LSTM should beat this error

epochs = 50  # Total full passes through the training windows
for epoch in range(1, epochs + 1):  # Run training and validation each epoch
    model.train()  # Switch model into training mode (activates inter-layer dropout if num_layers > 1)
    train_loss_sum = 0.0  # Accumulate sample-weighted training loss for exact averaging

    for xb, yb in train_loader:  # Iterate over shuffled training mini-batches
        xb = xb.to(device)  # Move input sequence batch to selected device
        yb = yb.to(device)  # Move target batch to selected device

        optimizer.zero_grad()  # Clear stale gradients from the previous batch
        preds = model(xb)  # Forward pass across all 20 time steps -> shape (batch_size, 1)
        loss = criterion(preds, yb)  # Compute scalar mean squared error over the batch
        loss.backward()  # Backpropagate through time (BPTT) across sequence and gates
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # Guard against gradient spikes
        optimizer.step()  # Update LSTM gate weights, biases, and linear head

        train_loss_sum += loss.item() * xb.size(0)  # Weight batch mean MSE by actual batch size

    train_mse = train_loss_sum / len(train_loader.dataset)  # Exact mean training MSE per window

    model.eval()  # Switch model into evaluation mode (disables dropout during validation)
    val_loss_sum = 0.0  # Accumulate sample-weighted validation loss

    with torch.no_grad():  # Disable autograd graph tracking to save memory and speed up eval
        for xb, yb in val_loader:  # Iterate over held-out future validation windows
            xb = xb.to(device)  # Move validation sequence batch to selected device
            yb = yb.to(device)  # Move validation target batch to selected device
            preds = model(xb)  # Forward pass without storing BPTT graph
            loss = criterion(preds, yb)  # Compute validation MSE
            val_loss_sum += loss.item() * xb.size(0)  # Accumulate sample-weighted validation loss

    val_mse = val_loss_sum / len(val_loader.dataset)  # Exact mean validation MSE per window

    if epoch == 1 or epoch % 10 == 0:  # Log epoch 1 and then every 10th epoch
        print(f"Epoch {epoch:2d}/{epochs} | train MSE {train_mse:.4f} | val MSE {val_mse:.4f}")  # Log

sample_x = X_val[:1].to(device)  # Grab one validation window keeping batch dim: (1, 20, 1)
with torch.no_grad():  # Run single-sample inference without gradient tracking
    pred_scaled = model(sample_x).item()  # Predicted next value in standardized units

pred_orig = pred_scaled * train_std.item() + train_mean.item()  # Convert prediction back to raw scale
true_orig = y_val[0, 0].item() * train_std.item() + train_mean.item()  # Convert target back to raw scale
print(f"Sample true next value: {true_orig:.4f} | predicted: {pred_orig:.4f}")  # Show one forecast check