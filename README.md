# IndiaSportsEntertainmentNeuralModel

# Unified AI Model: IPL + Indian Movie Industry

## Overview

This project implements a unified neural network combining:

- IPL (sports analytics)
- Indian cinema (Bollywood, Tollywood, etc.)
- Social media signals
- Graph relationships (actors, teams, sponsors)

---

## Architecture

### 1. Sports Transformer
- Captures IPL time-series patterns
- Replaces traditional LSTM

### 2. Movie Encoder
- Learns box office and OTT behavior

### 3. Social Encoder
- Captures sentiment and trends

### 4. Attention Fusion

Combines all domains:

    H = Attention(H_s, H_m, H_x)

---

## Graph Neural Network (GAT)

### Nodes:
- Players
- Actors
- Teams
- Movies

### Edges:
- Ownership
- Sponsorship
- Social connections

Uses attention-based aggregation.

---

## Multi-task Learning

Outputs:

- Sports prediction (engagement/viewership)
- Movie prediction (box office/OTT)

---

## Training

Loss:

    L = MSE(sports) + MSE(movies)

---

## Visualization

Subplots:
- Loss curve
- Sports prediction trend
- Movie prediction trend

---

## How to Run

```bash
pip install torch matplotlib
python main.py

 Epoch 0, Loss: 1.8172
Epoch 20, Loss: 1.8761
Epoch 40, Loss: 1.6392
Epoch 60, Loss: 2.0349
Epoch 80, Loss: 2.2635
Epoch 100, Loss: 1.6672
<Figure size 640x480 with 0 Axes>
