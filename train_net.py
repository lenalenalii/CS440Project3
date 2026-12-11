import os 
import sys
import numpy as np
import random
import torch
import torch.nn as nn
#import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from pathlib import Path
from collections import deque

# Check if GPU is available
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

class ResidualBlock(nn.Module):
    """Standard 2-layer ResNet block that preserves spatial dimensions (15x15)."""

    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        out += identity  # Skip connection
        return self.relu(out)

class BotNet(nn.Module):
    """ResNet-style CNN for predicting remaining steps until the lost bot is found."""

    def __init__(
        self,
        input_channels = 3,
        grid_size = 15,
        base_channels = 32,
        num_blocks = 6,
        output_size = 1,
        dropout = 0.25,
        initial_bias = 40
    ):
        super().__init__()

        # Lift input channels to higher-dim feature space
        self.stem = nn.Sequential(
            nn.Conv2d(input_channels, base_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
        )

        # Residual blocks preserving spatial dimensions (15x15)
        self.res_blocks = nn.Sequential(
            *[ResidualBlock(base_channels) for _ in range(num_blocks)]
        )

        # Pool before MLP head
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        # MLP head
        self.mlp = nn.Sequential(
            nn.Linear(base_channels * 2, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, output_size),
            nn.Softplus(),  # Smooth, strictly non-negative output
        )

        self.initialize_weights(initial_bias)

    def initialize_weights(self, initial_bias):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # final layer issue
        final_linear_layer = self.mlp[-2]
        nn.init.normal_(final_linear_layer.weight, mean=0.0, std=1e-3)
        if initial_bias is not None and final_linear_layer.bias is not None:
            nn.init.constant_(final_linear_layer.bias, initial_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.res_blocks(x)

        # Apply both average and max pooling, then concatenate
        avg_pooled = self.avg_pool(x).flatten(1)
        max_pooled = self.max_pool(x).flatten(1)
        x = torch.cat([avg_pooled, max_pooled], dim=1)
        return self.mlp(x)


# create dataset for loading to model

class ShipSearchDataset(Dataset):
    def __init__(self, indices, boards, ship_id, bot_pos, prob, moves_left, scale_prob=False, augment=True):
        self.indices = indices
        self.boards = boards
        self.ship_id = ship_id
        self.bot_pos = bot_pos
        self.prob = prob
        self.moves_left = moves_left
        self.scale_prob = scale_prob
        self.augment = augment

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]
        s_id = int(self.ship_id[idx])

        # Channel 0 - Ship layout (1 = open, 0 = closed)
        ship = self.boards[s_id].astype(np.float32)

        # Channel 1 - Knowledge base probability map
        belief = self.prob[idx].astype(np.float32)
        if self.scale_prob:
            # Rescale so uniform belief ~ 1.0 per open cell instead of ~0.008 for better initial learning
            belief = belief * max(ship.sum(), 1.0)

        # Channel 2 - One-hot matrix indicating bot position
        bot_grid = np.zeros_like(ship, dtype=np.float32)
        r, c = int(self.bot_pos[idx, 0]), int(self.bot_pos[idx, 1])
        bot_grid[r, c] = 1.0

        # Stack into (3, 15, 15)
        state = np.stack([ship, belief, bot_grid], axis=0)

        # Add data augmentation through random rotations and horizontal flips
        rng = np.random.default_rng()
        if self.augment:
            k = int(rng.integers(0, 4))
            if k > 0:
                state = np.rot90(state, k=k, axes=(1, 2))
            if int(rng.integers(0, 2)) == 1:
                state = np.flip(state, axis=2)
            state = np.ascontiguousarray(state)
        target = np.float32(self.moves_left[idx])

        return torch.from_numpy(state), torch.tensor(target, dtype=torch.float32)

grad_clip = 1.0  # Maximum gradient norm for gradient clipping

def train_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    total_error = 0.0
    n_samples = 0

    for states, targets in dataloader:
        states = states.to(device, non_blocking=True)
        #targets = targets.to(device, non_blocking=True).view(-1, 1)

        optimizer.zero_grad()
        #outputs = model(states)
        #print(outputs.shape)
        outputs = model(states).view(-1)   # force shape (B,)
        targets = targets.to(device).float().view(-1) # force shape (B,)
        #print(outputs.shape, targets.shape)
        #assert outputs.shape == targets.shape, f"Shape mismatch: {outputs.shape} vs {targets.shape}"
        
        loss = criterion(outputs, targets)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip) # Included in case batches cause exploding gradients
        optimizer.step()

        total_loss += loss.item() * states.size(0) # multiply by batch size because Huber returns mean loss over batch, not total
        total_error += torch.abs(outputs - targets).sum().item()
        n_samples += states.size(0)

    avg_loss = total_loss / n_samples
    avg_error = total_error / n_samples
    return avg_loss, avg_error

@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_err = 0.0
    n_samples = 0

    for states, targets in loader:
        states = states.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True).view(-1, 1)

        preds = model(states)
        loss = criterion(preds, targets)

        batch_n = states.size(0)
        diff = preds - targets
        total_loss += loss.item() * batch_n
        total_err += torch.abs(diff).sum().item()
        n_samples += batch_n

    avg_loss = total_loss / n_samples
    avg_error = total_err / n_samples
    return avg_loss, avg_error

def make_plots(history, test_loss, test_mae, out_dir):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    train_loss = np.array(history["train_loss"])
    val_loss = np.array(history["val_loss"])
    train_mae = np.array(history["train_mae"])
    val_mae = np.array(history["val_mae"])
    epochs = np.arange(1, len(train_loss) + 1)

    # loss plot
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_loss, label="Train Loss", marker="o", markersize=3)
    ax.plot(epochs, val_loss, label="Val Loss", marker="o", markersize=3)
    ax.axhline(test_loss, color="tab:green", linestyle=":", label=f"Test Loss ({test_loss:.3f})")
    ax.set_title("Loss Progression")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Huber Loss")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "loss_progression.png")
    plt.close(fig)

    # mae plot
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_mae, label="Train MAE", marker="o", markersize=3)
    ax.plot(epochs, val_mae, label="Val MAE", marker="o", markersize=3)
    ax.axhline(test_mae, color="tab:green", linestyle=":", label=f"Test MAE ({test_mae:.3f})")
    ax.set_title("Mean Absolute Error Progression")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MAE")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "mae_progression.png")
    plt.close(fig)

def pick_states_from_episodes(indices, ep_id, max_states_per_episode = 4):
    selected_indices = []
    unique_episodes = np.zeros(len(np.unique(ep_id)), dtype=np.int32)
    print(unique_episodes.shape)
    for i in indices:
        ep = ep_id[i]
        if unique_episodes[ep] < max_states_per_episode:
            selected_indices.append(i)
            unique_episodes[ep] += 1
    return np.array(selected_indices, dtype=np.int32)

if __name__ == "__main__":
    # Training setup

    model = BotNet(input_channels=3, grid_size=15, num_blocks=4).to(device)

    optimizer = torch.optim.AdamW( #AdamW optimizer with weight decay
        model.parameters(),
        lr=1e-3,
        betas=(0.9, 0.999),
        weight_decay=1e-2,
    )

    criterion = nn.L1Loss()

    # load data

    boards = np.load("data_set/boards.npy")
    bot_id = np.load("data_set/bot_id.npy")
    bot_pos = np.load("data_set/bot_pos.npy")
    ep_id = np.load("data_set/ep_id.npy")
    episodes = np.load("data_set/episodes.npy")
    moves_left = np.load("data_set/moves_left.npy")
    prob = np.load("data_set/prob.npy")
    ship_id = np.load("data_set/ship_id.npy")
    step = np.load("data_set/step.npy")

    # print("Boards shape:", boards.shape)
    # print("Bot ID shape:", bot_id.shape)
    # print("Bot position shape:", bot_pos.shape)
    # print("Episode ID shape:", ep_id.shape)
    # print("Episodes shape:", episodes.shape)
    # print("Moves left shape:", moves_left.shape)
    # print("Probability shape:", prob.shape)
    # print("Ship ID shape:", ship_id.shape)
    # print("Step shape:", step.shape)

    # print("bot_id:", bot_id)
    # print("bot_pos:", bot_pos)
    # print("ep_id:", ep_id)
    # print("ship_id:", ship_id)
    # print("moves_left:", moves_left)

    # split ships into training, validation, and testing sets
    rng = np.random.default_rng(seed=42)
    unique_ships = np.unique(ship_id)
    rng.shuffle(unique_ships)

    n_train = int(0.8 * len(unique_ships))
    n_val = int(0.1 * len(unique_ships))
    n_test = len(unique_ships) - n_train - n_val

    train_ships = unique_ships[:n_train]
    val_ships = unique_ships[n_train:n_train+n_val]
    test_ships = unique_ships[n_train+n_val:]

    #print("Train ships:", train_ships)
    #print("Validation ships:", val_ships)
    #print("Test ships:", test_ships)

    # prefilter bot IDs for just bot 2, throw out bot 1 episodes
    is_bot2 = (bot_id == 2)
    train_idx = np.flatnonzero(is_bot2 & np.isin(ship_id, list(train_ships)))
    val_idx = np.flatnonzero(is_bot2 & np.isin(ship_id, list(val_ships)))
    test_idx = np.flatnonzero(is_bot2 & np.isin(ship_id, list(test_ships)))

    # pick up to 4 states from each episode for training
    #slimmed_train_idx = pick_states_from_episodes(train_idx, ep_id, max_states_per_episode=10)
    #slimmed_val_idx = pick_states_from_episodes(val_idx, ep_id, max_states_per_episode=10)
    #slimmed_test_idx = pick_states_from_episodes(test_idx, ep_id, max_states_per_episode=10)

    # print(train_idx)
    # print(val_idx)
    # print(test_idx)

    print("Number of training indices:", len(train_idx))
    print("Number of validation indices:", len(val_idx))
    print("Number of test indices:", len(test_idx))
    #print("Number of slimmed training indices:", len(slimmed_train_idx))
    #print("Number of slimmed validation indices:", len(slimmed_val_idx))
    #print("Number of slimmed test indices:", len(slimmed_test_idx))

    # Build DataLoaders
    BATCH_SIZE = 256

    train_ds = ShipSearchDataset(train_idx, boards, ship_id, bot_pos, prob, moves_left, augment=True)
    val_ds = ShipSearchDataset(val_idx, boards, ship_id, bot_pos, prob, moves_left, augment=True)
    test_ds = ShipSearchDataset(test_idx, boards, ship_id, bot_pos, prob, moves_left, augment=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        drop_last=False,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        drop_last=False,
    )

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {n_params:,}\n")

    epochs = 40
    patience = 40

    # scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    #     optimizer, T_max=40, eta_min=1e-5
    # )

    best_val_mae = float("inf")
    best_epoch = 0
    epochs_since_improve = 0
    
    # setup checkpoint to save best model
    checkpoint_path = "best_model.pt"

    header = (
        f"{'Epoch':>5} | {'LR':>8} | {'Tr Loss':>8} | {'Tr MAE':>7} | "
        f"{'Val Loss':>8} | {'Val MAE':>7} | Status"
    )
    print(header)
    print("-" * len(header))

    # store training and validation metrics for plotting
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_mae": [],
        "val_mae": [],
    }

    for epoch in range(1, epochs + 1):
        print("Training epoch", epoch)
        lr = optimizer.param_groups[0]['lr']
        train_loss, train_mae = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_mae = evaluate(model, val_loader, criterion, device)
        #scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_mae"].append(train_mae)
        history["val_mae"].append(val_mae)

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_epoch = epoch
            epochs_since_improve = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_mae": val_mae,
                    "val_loss": val_loss
                },
                checkpoint_path
            )
            status = "Improvement!"
        else:
            epochs_since_improve += 1
            status = f"No improvement for {epochs_since_improve} epochs"

        print(
            f"{epoch:5d} | {lr:8.2e} | {train_loss:8.3f} | {train_mae:7.2f} | "
            f"{val_loss:8.3f} | {val_mae:7.2f} | {status}"
        )

        if epochs_since_improve >= patience:
            print(f"Early stopping triggered after {epochs_since_improve} epochs with no improvement.")
            break
    
    # Final testing
    print("Loading best model for final testing...")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    test_loss, test_mae = evaluate(model, test_loader, criterion, device)
    print(f"FINAL TESTING ON 10 SHIPS")
    print(f"Test Loss: {test_loss:.3f} | Test MAE: {test_mae:.2f}")

    # Plotting training and validation metrics
    make_plots(history, out_dir="training_plots", test_loss=test_loss, test_mae=test_mae)
    np.savez("training_history.npz", **{k: np.array(v) for k, v in history.items()})
