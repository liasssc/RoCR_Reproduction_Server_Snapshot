import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import AutoModel

from src.strict.device_variation import apply_cim_constraint


class FlexibleReshapeModule(nn.Module):

    def __init__(
        self,
        input_dim: int,
        target_dim: int,
        precision: str
    ):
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

    def forward(
        self,
        embedding: torch.Tensor,
        sigma: float,
        add_noise: bool
    ):
        clean_z = self.encoder(embedding)

        clean_z = F.normalize(
            clean_z,
            p=2,
            dim=1
        )

        noisy_z = apply_cim_constraint(
            clean_z,
            precision=self.precision,
            sigma=sigma,
            add_noise=add_noise
        )

        noisy_z = F.normalize(
            noisy_z,
            p=2,
            dim=1
        )

        reconstructed = self.decoder(noisy_z)

        reconstructed = F.normalize(
            reconstructed,
            p=2,
            dim=1
        )

        return clean_z, noisy_z, reconstructed


class RoCREndToEndModel(nn.Module):

    def __init__(
        self,
        base_model_name: str,
        input_dim: int,
        target_dim: int,
        precision: str
    ):
        super().__init__()

        self.encoder = AutoModel.from_pretrained(
            base_model_name
        )

        self.reshape = FlexibleReshapeModule(
            input_dim=input_dim,
            target_dim=target_dim,
            precision=precision
        )

    def set_dropout_rate(
        self,
        dropout_rate: float
    ):
        for module in self.encoder.modules():
            if isinstance(module, nn.Dropout):
                module.p = dropout_rate

    def mean_pooling(
        self,
        model_output,
        attention_mask
    ):
        token_embeddings = model_output.last_hidden_state

        mask = (
            attention_mask
            .unsqueeze(-1)
            .expand(token_embeddings.size())
            .float()
        )

        summed = torch.sum(
            token_embeddings * mask,
            dim=1
        )

        counts = torch.clamp(
            mask.sum(dim=1),
            min=1e-9
        )

        return summed / counts

    def encode_texts(
        self,
        input_ids,
        attention_mask,
        dropout_rate: float
    ):
        self.set_dropout_rate(dropout_rate)

        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        embedding = self.mean_pooling(
            outputs,
            attention_mask
        )

        embedding = F.normalize(
            embedding,
            p=2,
            dim=1
        )

        return embedding

    def forward_branch(
        self,
        input_ids,
        attention_mask,
        dropout_rate: float,
        sigma: float,
        add_noise: bool
    ):
        embedding_384 = self.encode_texts(
            input_ids=input_ids,
            attention_mask=attention_mask,
            dropout_rate=dropout_rate
        )

        clean_z, noisy_z, reconstructed = self.reshape(
            embedding=embedding_384,
            sigma=sigma,
            add_noise=add_noise
        )

        return {
            "embedding_384": embedding_384,
            "clean_z": clean_z,
            "noisy_z": noisy_z,
            "reconstructed": reconstructed
        }
