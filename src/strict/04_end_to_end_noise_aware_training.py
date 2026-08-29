import json
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader
from torch.nn import TripletMarginLoss
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.strict.rocr_model import RoCREndToEndModel


# =====================================
# Config
# =====================================

TRIPLET_PATH = Path(
    "data/movie/triplets/movie_cde_triplets_k5.json"
)

OUTPUT_DIR = Path(
    "models/strict_movie_cde_k5_e2e_dim64"
)

# 服务器连接不上huggingface，只能本地压缩模型文件上传，所以将上传到服务器的模型文件解压到这个指定的目录中
BASE_MODEL_NAME = "pretrained_models/all-MiniLM-L6-v2"
# BASE_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"



# 本机跑小样本数据
# DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
# 扩充样本数据量，服务器运行
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

INPUT_DIM = 384

CIM_CONFIG = {
    "name": "default_cim",
    "target_dim": 64,
    "precision": "int8",
    "sigma": 0.1
}

ANCHOR_DROPOUT = 0.0
POSITIVE_DROPOUT = 0.1
NEGATIVE_DROPOUT = 0.0

# 小样本训练
# BATCH_SIZE = 4
# 扩充数据量
BATCH_SIZE = 32

# 小样本训练
# EPOCHS = 1
# 扩充数据量
EPOCHS = 5
LEARNING_RATE = 2e-5
MAX_LENGTH = 128

# 小样本训练
# MAX_TRIPLETS = 500
# 扩充数据量，不加以限制，根据锚点数据生成对应的*5数量的三元组数据
MAX_TRIPLETS = None

ALPHA_CLEAN = 0.2
LAMBDA_RECON = 0.1

MARGIN = 1.0
PRINT_EVERY = 10


# =====================================
# Dataset
# =====================================

class TextTripletDataset(Dataset):

    def __init__(
        self,
        triplets
    ):
        self.triplets = triplets

    def __len__(self):
        return len(self.triplets)

    def __getitem__(
        self,
        idx
    ):
        item = self.triplets[idx]

        return {
            "anchor": item["anchor"],
            "positive": item["positive"],
            "negative": item["negative"]
        }


def collate_fn(batch):
    return {
        "anchor": [x["anchor"] for x in batch],
        "positive": [x["positive"] for x in batch],
        "negative": [x["negative"] for x in batch]
    }


# =====================================
# Tokenization
# =====================================

def tokenize_texts(
    tokenizer,
    texts,
    device
):
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt"
    )

    return {
        key: value.to(device)
        for key, value in encoded.items()
    }


# =====================================
# Save
# =====================================

def save_model(
    model,
    tokenizer,
    history
):
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    encoder_dir = OUTPUT_DIR / "encoder"

    encoder_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    model.encoder.save_pretrained(
        encoder_dir
    )

    tokenizer.save_pretrained(
        encoder_dir
    )

    torch.save(
        model.reshape.state_dict(),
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
        OUTPUT_DIR / "training_config.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            {
                "base_model": BASE_MODEL_NAME,
                "anchor_dropout": ANCHOR_DROPOUT,
                "positive_dropout": POSITIVE_DROPOUT,
                "negative_dropout": NEGATIVE_DROPOUT,
                "batch_size": BATCH_SIZE,
                "epochs": EPOCHS,
                "learning_rate": LEARNING_RATE,
                "max_length": MAX_LENGTH,
                "max_triplets": MAX_TRIPLETS,
                "alpha_clean": ALPHA_CLEAN,
                "lambda_recon": LAMBDA_RECON,
                "margin": MARGIN
            },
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

    print(f"Model saved to: {OUTPUT_DIR}")


# =====================================
# Main
# =====================================

def main():
    print("Loading text triplets...")

    with open(
        TRIPLET_PATH,
        "r",
        encoding="utf-8"
    ) as f:
        triplets = json.load(f)

    if MAX_TRIPLETS is not None:
        triplets = triplets[:MAX_TRIPLETS]

    print(f"Triplets used: {len(triplets)}")

    dataset = TextTripletDataset(
        triplets
    )

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn
    )

    print("Loading tokenizer and RoCR model...")

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_NAME
    )

    model = RoCREndToEndModel(
        base_model_name=BASE_MODEL_NAME,
        input_dim=INPUT_DIM,
        target_dim=CIM_CONFIG["target_dim"],
        precision=CIM_CONFIG["precision"]
    )

    model.to(DEVICE)
    model.train()

    print(f"Device: {DEVICE}")
    print(f"CiM config: {CIM_CONFIG}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    triplet_loss_fn = TripletMarginLoss(
        margin=MARGIN,
        p=2
    )

    history = []

    print("Start end-to-end noise-aware training...")

    for epoch in range(EPOCHS):

        total_loss = 0.0
        total_noisy_triplet = 0.0
        total_clean_triplet = 0.0
        total_recon = 0.0

        for step, batch in enumerate(dataloader):

            anchor_inputs = tokenize_texts(
                tokenizer,
                batch["anchor"],
                DEVICE
            )

            positive_inputs = tokenize_texts(
                tokenizer,
                batch["positive"],
                DEVICE
            )

            negative_inputs = tokenize_texts(
                tokenizer,
                batch["negative"],
                DEVICE
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            anchor_out = model.forward_branch(
                input_ids=anchor_inputs["input_ids"],
                attention_mask=anchor_inputs["attention_mask"],
                dropout_rate=ANCHOR_DROPOUT,
                sigma=CIM_CONFIG["sigma"],
                add_noise=True
            )

            positive_out = model.forward_branch(
                input_ids=positive_inputs["input_ids"],
                attention_mask=positive_inputs["attention_mask"],
                dropout_rate=POSITIVE_DROPOUT,
                sigma=CIM_CONFIG["sigma"],
                add_noise=True
            )

            negative_out = model.forward_branch(
                input_ids=negative_inputs["input_ids"],
                attention_mask=negative_inputs["attention_mask"],
                dropout_rate=NEGATIVE_DROPOUT,
                sigma=CIM_CONFIG["sigma"],
                add_noise=True
            )

            noisy_triplet_loss = triplet_loss_fn(
                anchor_out["noisy_z"],
                positive_out["noisy_z"],
                negative_out["noisy_z"]
            )

            clean_triplet_loss = triplet_loss_fn(
                anchor_out["clean_z"],
                positive_out["clean_z"],
                negative_out["clean_z"]
            )

            # ========== 新增：距离统计 ==========
            with torch.no_grad():
                # 干净分支距离
                clean_ap = torch.norm(anchor_out["clean_z"] - positive_out["clean_z"], dim=1)
                clean_an = torch.norm(anchor_out["clean_z"] - negative_out["clean_z"], dim=1)
                # 噪声分支距离
                noisy_ap = torch.norm(anchor_out["noisy_z"] - positive_out["noisy_z"], dim=1)
                noisy_an = torch.norm(anchor_out["noisy_z"] - negative_out["noisy_z"], dim=1)

                clean_margin_value = clean_ap - clean_an + MARGIN
                noisy_margin_value = noisy_ap - noisy_an + MARGIN

                clean_active_ratio = (clean_margin_value > 0).float().mean().item()
                noisy_active_ratio = (noisy_margin_value > 0).float().mean().item()
            # ========== 新增结束 ==========

            recon_loss = (
                F.mse_loss(
                    anchor_out["reconstructed"],
                    anchor_out["embedding_384"].detach()
                )
                +
                F.mse_loss(
                    positive_out["reconstructed"],
                    positive_out["embedding_384"].detach()
                )
                +
                F.mse_loss(
                    negative_out["reconstructed"],
                    negative_out["embedding_384"].detach()
                )
            ) / 3.0

            loss = (
                noisy_triplet_loss
                +
                ALPHA_CLEAN * clean_triplet_loss
                +
                LAMBDA_RECON * recon_loss
            )

            loss.backward()

            optimizer.step()

            total_loss += loss.item()
            total_noisy_triplet += noisy_triplet_loss.item()
            total_clean_triplet += clean_triplet_loss.item()
            total_recon += recon_loss.item()

            if step % PRINT_EVERY == 0:
                print(
                    f"Epoch {epoch + 1} | "
                    f"Step {step} | "
                    f"Loss {loss.item():.4f} | "
                    f"NoisyTriplet {noisy_triplet_loss.item():.4f} | "
                    f"CleanTriplet {clean_triplet_loss.item():.4f} | "
                    f"Recon {recon_loss.item():.4f}"
                    f"clean_ap {clean_ap.mean().item():.4f} | "
                    f"clean_an {clean_an.mean().item():.4f} | "
                    f"clean_active {clean_active_ratio:.4f} | "
                    f"noisy_ap {noisy_ap.mean().item():.4f} | "
                    f"noisy_an {noisy_an.mean().item():.4f} | "
                    f"noisy_active {noisy_active_ratio:.4f}"
                )

            del anchor_out
            del positive_out
            del negative_out
            del loss

            if DEVICE == "mps":
                torch.mps.empty_cache()

        avg_loss = total_loss / len(dataloader)
        avg_noisy = total_noisy_triplet / len(dataloader)
        avg_clean = total_clean_triplet / len(dataloader)
        avg_recon = total_recon / len(dataloader)

        epoch_record = {
            "epoch": epoch + 1,
            "avg_loss": avg_loss,
            "avg_noisy_triplet_loss": avg_noisy,
            "avg_clean_triplet_loss": avg_clean,
            "avg_recon_loss": avg_recon
        }

        history.append(
            epoch_record
        )

        print()
        print(f"Epoch {epoch + 1} finished")
        print(epoch_record)
        print()

    save_model(
        model,
        tokenizer,
        history
    )


if __name__ == "__main__":
    main()