# main.py
# Unified Model with Training + Subplots

import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

# =========================
# ENCODERS
# =========================
class SportsEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)

    def forward(self, x):
        _, (h_n, _) = self.lstm(x)
        return h_n[-1]


class MovieEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

    def forward(self, x):
        return self.fc(x)


class SocialEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.fc = nn.Linear(input_dim, hidden_dim)

    def forward(self, x):
        return F.relu(self.fc(x))


# =========================
# ATTENTION
# =========================
class AttentionFusion(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)

    def forward(self, h_s, h_m, h_x):
        H = torch.stack([h_s, h_m, h_x], dim=1)

        Q = self.query(H)
        K = self.key(H)
        V = self.value(H)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / (H.size(-1) ** 0.5)
        weights = torch.softmax(scores, dim=-1)

        fused = torch.matmul(weights, V)
        return fused.mean(dim=1)


# =========================
# GNN
# =========================
class SimpleGNNLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x, adj):
        agg = torch.matmul(adj, x)
        return F.relu(self.linear(agg))


class GNNModule(nn.Module):
    def __init__(self, in_dim, hidden_dim):
        super().__init__()
        self.gnn1 = SimpleGNNLayer(in_dim, hidden_dim)
        self.gnn2 = SimpleGNNLayer(hidden_dim, hidden_dim)

    def forward(self, x, adj):
        x = self.gnn1(x, adj)
        x = self.gnn2(x, adj)
        return x.mean(dim=0)


# =========================
# FINAL MODEL
# =========================
class UnifiedModel(nn.Module):
    def __init__(self, sport_dim, movie_dim, social_dim, hidden_dim, gnn_dim):
        super().__init__()

        self.sports = SportsEncoder(sport_dim, hidden_dim)
        self.movies = MovieEncoder(movie_dim, hidden_dim)
        self.social = SocialEncoder(social_dim, hidden_dim)

        self.fusion = AttentionFusion(hidden_dim)
        self.gnn = GNNModule(gnn_dim, hidden_dim)

        self.fc_out = nn.Linear(hidden_dim * 2, 1)

    def forward(self, sport_x, movie_x, social_x, graph_x, adj):
        h_s = self.sports(sport_x)
        h_m = self.movies(movie_x)
        h_x = self.social(social_x)

        fused = self.fusion(h_s, h_m, h_x)

        gnn_embed = self.gnn(graph_x, adj)
        gnn_embed = gnn_embed.unsqueeze(0).repeat(fused.size(0), 1)

        combined = torch.cat([fused, gnn_embed], dim=1)

        return self.fc_out(combined)


# =========================
# TRAINING + PLOT
# =========================
if __name__ == "__main__":
    torch.manual_seed(42)

    batch_size = 32
    seq_len = 10
    epochs = 100

    # Dummy data
    sport_x = torch.randn(batch_size, seq_len, 16)
    movie_x = torch.randn(batch_size, 12)
    social_x = torch.randn(batch_size, 8)

    graph_x = torch.randn(20, 16)
    adj = torch.eye(20)

    y_true = torch.randn(batch_size, 1)

    model = UnifiedModel(16, 12, 8, 32, 16)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.MSELoss()

    losses = []
    preds_history = []

    # Training loop
    for epoch in range(epochs):
        optimizer.zero_grad()

        y_pred = model(sport_x, movie_x, social_x, graph_x, adj)
        loss = loss_fn(y_pred, y_true)

        loss.backward()
        optimizer.step()

        losses.append(loss.item())
        preds_history.append(y_pred.detach().mean().item())

        if epoch % 20 == 0:
            print(f"Epoch {epoch}, Loss: {loss.item():.4f}")

    # =========================
    # PLOTTING (SUBPLOTS)
    # =========================
    plt.figure()

    # Subplot 1: Loss
    plt.subplot(1, 2, 1)
    plt.plot(losses)
    plt.title("Training Loss")

    # Subplot 2: Prediction trend
    plt.subplot(1, 2, 2)
    plt.plot(preds_history)
    plt.title("Prediction Trend")

    plt.tight_layout()
    plt.show()
