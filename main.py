# main.py
# Fixed Unified Neural Network for IPL + Movie + GNN

import torch
import torch.nn as nn
import torch.nn.functional as F

# =========================
# 1. SPORTS ENCODER
# =========================
class SportsEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)

    def forward(self, x):
        _, (h_n, _) = self.lstm(x)
        return h_n[-1]   # (batch, hidden_dim)


# =========================
# 2. MOVIE ENCODER
# =========================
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
        return self.fc(x)   # (batch, hidden_dim)


# =========================
# 3. SOCIAL ENCODER
# =========================
class SocialEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.fc = nn.Linear(input_dim, hidden_dim)

    def forward(self, x):
        return F.relu(self.fc(x))   # (batch, hidden_dim)


# =========================
# 4. ATTENTION FUSION
# =========================
class AttentionFusion(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)

    def forward(self, h_s, h_m, h_x):
        # (batch, 3, dim)
        H = torch.stack([h_s, h_m, h_x], dim=1)

        Q = self.query(H)
        K = self.key(H)
        V = self.value(H)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / (H.size(-1) ** 0.5)
        weights = torch.softmax(scores, dim=-1)

        fused = torch.matmul(weights, V)
        return fused.mean(dim=1)   # (batch, dim)


# =========================
# 5. GNN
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
        return x.mean(dim=0)   # (hidden_dim,)  ← global graph embedding


# =========================
# 6. FINAL MODEL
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
        # Encoders
        h_s = self.sports(sport_x)
        h_m = self.movies(movie_x)
        h_x = self.social(social_x)

        # Fusion
        fused = self.fusion(h_s, h_m, h_x)   # (batch, hidden_dim)

        # GNN
        gnn_embed = self.gnn(graph_x, adj)   # (hidden_dim,)

        # ✅ FIX: expand to batch
        gnn_embed = gnn_embed.unsqueeze(0)              # (1, hidden_dim)
        gnn_embed = gnn_embed.repeat(fused.size(0), 1)  # (batch, hidden_dim)

        # Combine
        combined = torch.cat([fused, gnn_embed], dim=1)

        return self.fc_out(combined)


# =========================
# 7. TEST RUN
# =========================
if __name__ == "__main__":
    batch_size = 8
    seq_len = 10

    sport_x = torch.randn(batch_size, seq_len, 16)
    movie_x = torch.randn(batch_size, 12)
    social_x = torch.randn(batch_size, 8)

    graph_x = torch.randn(20, 16)
    adj = torch.eye(20)

    model = UnifiedModel(
        sport_dim=16,
        movie_dim=12,
        social_dim=8,
        hidden_dim=32,
        gnn_dim=16
    )

    output = model(sport_x, movie_x, social_x, graph_x, adj)
    print("Output shape:", output.shape)
