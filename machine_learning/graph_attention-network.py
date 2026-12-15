import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)


# ==============================================================================
# 1. Synthetic Engineering Dependency Dataset (Inductive Multi-Graph Setup)
# ==============================================================================
def generate_system_graph(num_nodes: int = 12, edge_prob: float = 0.22):
    """
    Simulates an engineering subsystem as a directed dependency graph G = (V, E):
      - Nodes: hardware/sensor modules with 4 telemetry features:
               [temperature, voltage_ripple, latency, load]
      - Directed edge (j -> i): module j feeds power/data into module i
      - Binary label y_i in {0, 1}: 1 if module i is faulty due to either
        local hardware stress OR an upstream voltage spike propagating along (j -> i).
    """
    # Sample random directed dependencies (adj[i, j] = 1 means j -> i)
    adj = (torch.rand(num_nodes, num_nodes) < edge_prob).float()
    adj.fill_diagonal_(0.0)  # Self-loops are added explicitly inside the GAT layer

    # Standard normalized telemetry features
    x = torch.randn(num_nodes, 4)

    # Causal fault rule:
    # 1) Local fault: high temperature (col 0) or high local voltage ripple (col 1)
    local_fault = (x[:, 0] > 1.3) | (x[:, 1] > 1.4)

    # 2) Propagated fault: any upstream neighbor j has a severe voltage spike (col 1 > 1.5)
    upstream_spikes = (x[:, 1] > 1.5).float()
    propagated_fault = (adj @ upstream_spikes) > 0

    y = (local_fault | propagated_fault).long()
    return x, adj, y


# Build separate train and test graph sets to evaluate inductive generalization
train_graphs = [generate_system_graph(num_nodes=12) for _ in range(120)]
test_graphs = [generate_system_graph(num_nodes=15) for _ in range(30)]  # Larger unseen topologies


# ==============================================================================
# 2. From-Scratch Graph Attention Layer (Velickovic et al., 2018)
# ==============================================================================
class GraphAttentionLayer(nn.Module):
    def __init__(self, in_features: int, out_features: int, negative_slope: float = 0.2):
        super().__init__()
        self.W = nn.Linear(in_features, out_features, bias=False)
        # Additive attention parameters for target (receiver i) and source (sender j)
        self.a_dst = nn.Parameter(torch.empty(out_features, 1))
        self.a_src = nn.Parameter(torch.empty(out_features, 1))
        self.negative_slope = negative_slope

        nn.init.xavier_uniform_(self.W.weight)
        nn.init.xavier_uniform_(self.a_dst)
        nn.init.xavier_uniform_(self.a_src)

    def forward(self, x: torch.Tensor, adj: torch.Tensor):
        """
        Args:
            x:   Node feature matrix of shape (N, in_features)
            adj: Directed adjacency matrix of shape (N, N), where adj[i, j] = 1 for j -> i
        Returns:
            out:   Updated node embeddings of shape (N, out_features)
            alpha: Normalized edge attention weights of shape (N, N)
        """
        # Add self-loops so each node attends to its own telemetry alongside neighbors
        adj_self = adj.clone()
        adj_self.fill_diagonal_(1.0)

        # 1) Project node features: (N, out_features)
        h = self.W(x)

        # 2) Compute pairwise unnormalized attention logits e_ij: (N, N)
        #    score_dst[i] + score_src[j] broadcasts (N, 1) + (1, N) -> (N, N)
        score_dst = h @ self.a_dst
        score_src = h @ self.a_src
        e = F.leaky_relu(score_dst + score_src.T, negative_slope=self.negative_slope)

        # 3) Mask non-existent edges so softmax assigns zero weight outside neighborhood
        e_masked = e.masked_fill(adj_self == 0, float("-inf"))

        # 4) Normalize attention weights across incoming neighbors j for each node i
        alpha = F.softmax(e_masked, dim=-1)

        # 5) Aggregate neighbor representations weighted by learned attention
        out = alpha @ h
        return out, alpha


# ==============================================================================
# 3. 2-Layer Interpretable GAT vs. Graph-Agnostic MLP Baseline
# ==============================================================================
class InterpretableFaultGAT(nn.Module):
    def __init__(self, in_features: int = 4, hidden_dim: int = 16, num_classes: int = 2):
        super().__init__()
        self.gat1 = GraphAttentionLayer(in_features, hidden_dim)
        self.gat2 = GraphAttentionLayer(hidden_dim, hidden_dim)
        # Residual projection preserves local node features and mitigates over-smoothing
        self.skip = nn.Linear(in_features, hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor, adj: torch.Tensor):
        h1, alpha1 = self.gat1(x, adj)
        h1 = F.elu(h1)
        h2, alpha2 = self.gat2(h1, adj)
        h_out = F.elu(h2 + self.skip(x))
        logits = self.classifier(h_out)
        return logits, (alpha1, alpha2)


class NodeOnlyMLP(nn.Module):
    """Baseline that ignores graph edges and predicts solely from local node features."""
    def __init__(self, in_features: int = 4, hidden_dim: int = 16, num_classes: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor, adj: torch.Tensor):
        return self.net(x), None


# ==============================================================================
# 4. Training, Evaluation & Root-Cause Attention Inspection
# ==============================================================================
def train_and_eval(model: nn.Module, epochs: int = 60, lr: float = 0.01):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    for _ in range(epochs):
        model.train()
        for x, adj, y in train_graphs:
            optimizer.zero_grad()
            logits, _ = model(x, adj)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()

    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, adj, y in test_graphs:
            logits, _ = model(x, adj)
            preds = logits.argmax(dim=-1)
            correct += (preds == y).sum().item()
            total += y.numel()
    return correct / total


def explain_node_prediction(model: InterpretableFaultGAT, x: torch.Tensor, adj: torch.Tensor, y: torch.Tensor):
    """Prints edge-level attention attributions for a faulty node in an unseen test graph."""
    model.eval()
    with torch.no_grad():
        logits, (alpha1, _) = model(x, adj)
        probs = F.softmax(logits, dim=-1)[:, 1]

    # Pick the first genuinely faulty node that has at least one incoming neighbor
    faulty_candidates = [
        i for i in range(x.size(0)) if y[i].item() == 1 and adj[i].sum().item() > 0
    ]
    target = faulty_candidates[0]
    incoming_neighbors = torch.nonzero(adj[target], as_tuple=True)[0].tolist()

    print(f"\n--- Attention-Based Root-Cause Explanation (Unseen Test Graph) ---")
    print(f"Target Node {target} | True Label: {y[target].item()} | Predicted Fault Prob: {probs[target]:.3f}")
    print(f"  Self-attention weight (Node {target} -> {target}): {alpha1[target, target]:.3f} "
          f"(local temp={x[target, 0]:.2f}, local ripple={x[target, 1]:.2f})")

    # Rank incoming upstream neighbors by learned attention weight
    ranked_neighbors = sorted(
        incoming_neighbors, key=lambda j: alpha1[target, j].item(), reverse=True
    )
    for j in ranked_neighbors:
        print(f"  Upstream Edge (Node {j} -> {target}): attention={alpha1[target, j]:.3f} | "
              f"upstream voltage_ripple={x[j, 1]:.2f}")


if __name__ == "__main__":
    mlp_baseline = NodeOnlyMLP()
    gat_model = InterpretableFaultGAT()

    mlp_acc = train_and_eval(mlp_baseline)
    gat_acc = train_and_eval(gat_model)

    print(f"Unseen Test Graph Accuracy (Node-Only MLP Baseline): {mlp_acc:.2%}")
    print(f"Unseen Test Graph Accuracy (2-Layer Fault GAT):    {gat_acc:.2%}")

    # Inspect attention weights on a held-out test graph
    sample_x, sample_adj, sample_y = test_graphs[0]
    explain_node_prediction(gat_model, sample_x, sample_adj, sample_y)