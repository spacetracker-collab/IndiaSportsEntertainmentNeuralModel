# main.py
# Unified Model: Transformer + GAT + Multi-task + Fixed Plotting

import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

# =========================
# 1. SPORTS TRANSFORMER
# =========================
class SportsTransformer(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.proj = nn.Linear(input_dim, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=4, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)

    def forward(self, x):
        x = self.proj(x)
        x = self.transformer(x)
        return x.mean(dim=1)


# =========================
# 2. MOVIE ENCODER
# =========================
class MovieEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

    def forward(self, x):
        return self.net(x)


# =========================
# 3. SOCIAL ENCODER
# =========================
class SocialEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.fc = nn.Linear(input_dim, hidden_dim)

    def forward(self, x):
        return F.relu(self.fc(x))


# =========================
# 4. ATTENTION FUSION
# =========================
class AttentionFusion(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, num_heads=4, batch_first=True)

    def forward(self, h_s, h_m, h_x):
        H = torch.stack([h_s, h_m, h_x], dim=1)
        out, _ = self.attn(H, H, H)
        return out.mean(dim=1)


# =========================
# 5. GAT (SIMPLIFIED)
# =========================
class GATLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x, adj):
        h = self.linear(x)
        attn = torch.matmul(h, h.T)
        attn = attn.masked_fill(adj == 0, float('-inf'))
        attn = torch.softmax(attn, dim=1)
        return F.relu(torch.matmul(attn, h))


class GAT(nn.Module):
    def __init__(self, in_dim, hidden_dim):
        super().__init__()
        self.gat1 = GATLayer(in_dim, hidden_dim)
        self.gat2 = GATLayer(hidden_dim, hidden_dim)

    def forward(self, x, adj):
        x = self.gat1(x, adj)
        x = self.gat2(x, adj)
        return x.mean(dim=0)


# =========================
# 6. FINAL MODEL
# =========================
class UnifiedModel(nn.Module):
    def __init__(self, dims):
        super().__init__()

        self.sports = SportsTransformer(dims['sport'], dims['hidden'])
        self.movies = MovieEncoder(dims['movie'], dims['hidden'])
        self.social = SocialEncoder(dims['social'], dims['hidden'])

        self.fusion = AttentionFusion(dims['hidden'])
        self.gnn = GAT(dims['gnn'], dims['hidden'])

        self.shared = nn.Linear(dims['hidden'] * 2, dims['hidden'])

        self.sport_head = nn.Linear(dims['hidden'], 1)
        self.movie_head = nn.Linear(dims['hidden'], 1)

    def forward(self, s, m, x, g, adj):
        hs = self.sports(s)
        hm = self.movies(m)
        hx = self.social(x)

        fused = self.fusion(hs, hm, hx)

        g_embed = self.gnn(g, adj)
        g_embed = g_embed.unsqueeze(0).repeat(fused.size(0), 1)

        combined = torch.cat([fused, g_embed], dim=1)
        shared = F.relu(self.shared(combined))

        return self.sport_head(shared), self.movie_head(shared)


# =========================
# 7. DATA GENERATION
# =========================
def generate_data(batch):
    sport = torch.randn(batch, 10, 16)
    movie = torch.randn(batch, 12)
    social = torch.randn(batch, 8)

    graph = torch.randn(30, 16)
    adj = (torch.rand(30, 30) > 0.7).float()
    adj.fill_diagonal_(1)

    y_sport = torch.randn(batch, 1)
    y_movie = torch.randn(batch, 1)

    return sport, movie, social, graph, adj, y_sport, y_movie


# =========================
# 8. TRAINING + PLOTS
# =========================
if __name__ == "__main__":
    torch.manual_seed(0)

    dims = {'sport':16, 'movie':12, 'social':8, 'gnn':16, 'hidden':32}
    model = UnifiedModel(dims)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.MSELoss()

    losses, sport_preds, movie_preds = [], [], []

    for epoch in range(120):
        s, m, x, g, adj, ys, ym = generate_data(32)

        optimizer.zero_grad()
        ps, pm = model(s, m, x, g, adj)

        loss = loss_fn(ps, ys) + loss_fn(pm, ym)
        loss.backward()
        optimizer.step()

        losses.append(loss.item())
        sport_preds.append(ps.mean().item())
        movie_preds.append(pm.mean().item())

        if epoch % 20 == 0:
            print(f"Epoch {epoch}, Loss: {loss.item():.4f}")

    # =========================
    # FIXED SUBPLOTS
    # =========================
    fig, axs = plt.subplots(1, 3, figsize=(12, 4))

    axs[0].plot(losses)
    axs[0].set_title("Loss")

    axs[1].plot(sport_preds)
    axs[1].set_title("Sports Prediction")

    axs[2].plot(movie_preds)
    axs[2].set_title("Movie Prediction")

    plt.tight_layout()
    plt.show()
