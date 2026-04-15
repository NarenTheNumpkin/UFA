import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import os
import torch    
import torch.nn as nn
import torch.optim as optim

device = "mps"
epochs = 1000
os.makedirs("learning_frames", exist_ok=True)

y = lambda x: x**2 + 2*x - 4
y = lambda x: np.abs(x)
y = lambda x: np.exp(-np.abs(0.02 * x)) * np.sin(0.2 * x)
y = lambda x: np.sin(0.1 * x + 1e-6) / (0.1 * x + 1e-6)
y = lambda x: np.where(x < 0, -1.0, 1.0)
y = lambda x: np.sin(0.5 * x) + np.cos(0.2 * x)

x_train = np.arange(-100, 100, 0.1).reshape(-1, 1).astype(np.float32)
y_train = y(x_train).astype(np.float32)

x_mean, x_std = x_train.mean(), x_train.std()
y_mean, y_std = y_train.mean(), y_train.std()

x_train = torch.from_numpy((x_train - x_mean) / x_std).to(device)
y_train = torch.from_numpy((y_train - y_mean) / y_std).to(device)

class FnApprox(nn.Module):
    def __init__(self):
        super().__init__()

        self.seq = nn.Sequential(
            nn.Linear(1, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.seq(x)

def train():
    model = FnApprox().to(device)
    loss_fn = nn.MSELoss()
    solver = optim.Adam(model.parameters(), lr=0.001)

    history = []

    for i in range(epochs):
        pred = model(x_train)
        loss = loss_fn(pred, y_train)
        
        loss.backward()
        solver.step()
        solver.zero_grad()

        model.eval()
        with torch.no_grad():
            current_pred = model(x_train).cpu().numpy()
            current_pred = (current_pred * y_std) + y_mean
            history.append(current_pred)
        
        if i % 10 == 0:
            print(f"epoch: {i} loss: {loss.item():.6f}")

    return history

def main():
    history = train()
    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(-100, 100, 0.1).reshape(-1, 1).astype(np.float32)
    y_ = y(x).astype(np.float32)
    
    def update(frame):
        ax.clear()
        ax.plot(x, y_, label="Target", color="blue", alpha=0.5)
        ax.plot(x, history[frame], label="Approximation", color="red", linewidth=1)

        y_min, y_max = y_.min(), y_.max()
        margin = (y_max - y_min) * 0.1 
        ax.set_ylim(y_min - margin, y_max + margin)

        ax.set_title(f"Epoch: {frame}")
        ax.legend()
        ax.grid(True)

        plt.savefig(f"learning_frames/epoch_{frame:03d}.png")
    ani = animation.FuncAnimation(fig, update, frames=len(history), repeat=False)
    plt.show()

if __name__ == "__main__":
    main()
