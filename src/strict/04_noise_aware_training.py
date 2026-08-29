import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

"""
Deprecated for strict paper reproduction.
This version trains reshape on precomputed embeddings only.
Kept for debugging and ablation.
"""


# =====================================
# Config
# =====================================

INPUT_PATH = Path("data/movie/embeddings/movie_cde_embedding_triplets_k5.pt")
OUTPUT_DIR = Path("models/strict_movie_cde_k5_dim64")

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

BATCH_SIZE = 64
EPOCHS = 5
LEARNING_RATE = 2e-5

INPUT_DIM = 384

# Paper-style CiM config
CIM_CONFIG = {
    "name": "default_cim",
    "target_dim": 64,
    "precision": "int8",
    "sigma": 0.1
}

MARGIN = 1.0
PRINT_EVERY = 20


# =====================================
# Dataset
# =====================================

class EmbeddingTripletDataset(Dataset):

    def __init__(self, anchor, positive, negative):
        self.anchor = anchor
        self.positive = positive
        self.negative = negative

    def __len__(self):
        return self.anchor.shape[0]

    def __getitem__(self, idx):
        return {
            "anchor": self.anchor[idx],
            "positive": self.positive[idx],
            "negative": self.negative[idx]
        }


# =====================================
# Quantization
# =====================================

def quantize_int8_ste(x):
    max_abs = x.detach().abs().amax(
        dim=1,
        keepdim=True
    ).clamp(min=1e-6)

    x_scaled = x / max_abs

    x_quant = torch.round(
        x_scaled * 127
    ) / 127

    x_quant = x_quant * max_abs

    return x + (x_quant - x).detach()


# =====================================
# Device Variation
# =====================================

def inject_gaussian_variation(x, sigma):
    noise = torch.randn_like(x) * sigma
    return x + noise


# =====================================
# Flexible Reshape Module
# =====================================

class FlexibleReshapeModule(nn.Module):

    def __init__(self, input_dim, target_dim, precision):
        super().__init__()

        self.input_dim = input_dim
        self.target_dim = target_dim
        self.precision = precision

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.ReLU(),
            nn.Linear(input_dim, target_dim)
        )

        self.decoder = nn.Sequential(
            nn.Linear(target_dim, input_dim),
            nn.ReLU(),
            nn.Linear(input_dim, input_dim)
        )

    def quantize(self, z):
        if self.precision == "int8":
            return quantize_int8_ste(z)

        raise ValueError(
            f"Unsupported precision: {self.precision}"
        )

    def forward(self, embedding, add_noise=True, sigma=0.1):
        z = self.encoder(embedding)

        z = F.normalize(
            z,
            p=2,
            dim=1
        )

        z = self.quantize(z)

        if add_noise:
            z = inject_gaussian_variation(
                z,
                sigma=sigma
            )

        z = F.normalize(
            z,
            p=2,
            dim=1
        )

        reconstructed = self.decoder(z)

        reconstructed = F.normalize(
            reconstructed,
            p=2,
            dim=1
        )

        return z, reconstructed


# =====================================
# Main
# =====================================

def main():
    print("Loading embedding triplets...")

    data = torch.load(
        INPUT_PATH,
        weights_only=False
    )

    anchor = data["anchor"]
    positive = data["positive"]
    negative = data["negative"]

    print("Anchor:", anchor.shape)
    print("Positive:", positive.shape)
    print("Negative:", negative.shape)
    print("Metadata:", data["metadata"])

    dataset = EmbeddingTripletDataset(
        anchor,
        positive,
        negative
    )

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    print()
    print("Initializing reshape module...")
    print("CiM config:", CIM_CONFIG)

    reshape = FlexibleReshapeModule(
        input_dim=INPUT_DIM,
        target_dim=CIM_CONFIG["target_dim"],
        precision=CIM_CONFIG["precision"]
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        reshape.parameters(),
        lr=LEARNING_RATE
    )

    triplet_loss_fn = nn.TripletMarginLoss(
        margin=MARGIN,
        p=2
    )

    print("Start strict noise-aware training...")

    history = []

    for epoch in range(EPOCHS):

        total_loss = 0.0
        total_triplet_loss = 0.0
        total_recon_loss = 0.0

        for step, batch in enumerate(dataloader):

            anchor_emb = batch["anchor"].to(DEVICE)
            positive_emb = batch["positive"].to(DEVICE)
            negative_emb = batch["negative"].to(DEVICE)

            optimizer.zero_grad(set_to_none=True)

            anchor_z, anchor_recon = reshape(
                anchor_emb,
                add_noise=True,
                sigma=CIM_CONFIG["sigma"]
            )

            positive_z, positive_recon = reshape(
                positive_emb,
                add_noise=True,
                sigma=CIM_CONFIG["sigma"]
            )

            negative_z, negative_recon = reshape(
                negative_emb,
                add_noise=True,
                sigma=CIM_CONFIG["sigma"]
            )

            triplet_loss = triplet_loss_fn(
                anchor_z,
                positive_z,
                negative_z
            )

            recon_loss = (
                F.mse_loss(anchor_recon, anchor_emb) +
                F.mse_loss(positive_recon, positive_emb) +
                F.mse_loss(negative_recon, negative_emb)
            ) / 3.0

            loss = triplet_loss + 0.1 * recon_loss

            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_triplet_loss += triplet_loss.item()
            total_recon_loss += recon_loss.item()

            if step % PRINT_EVERY == 0:
                print(
                    f"Epoch {epoch + 1} | "
                    f"Step {step} | "
                    f"Loss {loss.item():.4f} | "
                    f"Triplet {triplet_loss.item():.4f} | "
                    f"Recon {recon_loss.item():.4f}"
                )

        avg_loss = total_loss / len(dataloader)
        avg_triplet = total_triplet_loss / len(dataloader)
        avg_recon = total_recon_loss / len(dataloader)

        history.append(
            {
                "epoch": epoch + 1,
                "avg_loss": avg_loss,
                "avg_triplet_loss": avg_triplet,
                "avg_recon_loss": avg_recon
            }
        )

        print()
        print(f"Epoch {epoch + 1} finished")
        print(f"Average Loss: {avg_loss:.4f}")
        print(f"Average Triplet: {avg_triplet:.4f}")
        print(f"Average Recon: {avg_recon:.4f}")
        print()

        if DEVICE == "mps":
            torch.mps.empty_cache()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.save(
        reshape.state_dict(),
        OUTPUT_DIR / "reshape_module.pt"
    )

    with open(
        OUTPUT_DIR / "cim_config.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            CIM_CONFIG,
            f,
            indent=2
        )

    with open(
        OUTPUT_DIR / "training_history.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            history,
            f,
            indent=2
        )

    print("Training finished")
    print(f"Model saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()