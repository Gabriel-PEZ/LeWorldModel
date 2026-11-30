# %%

import json
import sys
from pathlib import Path

import torch
from torch import nn

from transformers import ViTConfig, ViTModel


# %%

def load_authors_model(device: str | None = None):
    """
    Load the original LeWorldModel pretrained on PushT.

    Uses:
        - Original authors' JEPA, ARPredictor, Embedder and MLP
        - Hugging Face ViT-tiny architecture
        - Original pretrained weights

    Returns:
        model: pretrained JEPA in evaluation mode
    """

    # --------------------------------------------------
    # Paths
    # --------------------------------------------------

    repo_root = Path(__file__).resolve().parents[3]

    checkpoint_dir = (
        repo_root / "checkpoints" / "authors" / "pusht"
    )

    authors_repo = repo_root.parent / "le-wm-official"

    config_path = checkpoint_dir / "config.json"
    weights_path = checkpoint_dir / "weights.pt"

    for path in (config_path, weights_path):
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {path}")

    if not authors_repo.is_dir():
        raise FileNotFoundError(
            f"Authors repository not found: {authors_repo}"
        )

    # --------------------------------------------------
    # Original authors' modules
    # --------------------------------------------------

    if str(authors_repo) not in sys.path:
        sys.path.insert(0, str(authors_repo))

    from jepa import JEPA
    from module import ARPredictor, Embedder, MLP

    # --------------------------------------------------
    # Configuration
    # --------------------------------------------------

    with open(config_path, encoding="utf-8") as f:
        cfg = json.load(f)

    # --------------------------------------------------
    # Vision Transformer
    # --------------------------------------------------

    if cfg["encoder"]["size"] != "tiny":
        raise ValueError(
            "This loader currently supports ViT-tiny only."
        )

    vit_config = ViTConfig(
        hidden_size=192,
        num_hidden_layers=12,
        num_attention_heads=3,
        intermediate_size=768,
        image_size=cfg["encoder"]["image_size"],
        patch_size=cfg["encoder"]["patch_size"],
        num_channels=3,
        qkv_bias=True,
    )

    encoder = ViTModel(
        vit_config,
        add_pooling_layer=False,
        use_mask_token=False,
    )

    encoder.config.interpolate_pos_encoding = True

    # --------------------------------------------------
    # Projectors
    # --------------------------------------------------

    def make_mlp(name: str):
        params = cfg[name]

        return MLP(
            input_dim=params["input_dim"],
            output_dim=params["output_dim"],
            hidden_dim=params["hidden_dim"],
            norm_fn=nn.BatchNorm1d,
        )

    # Remove Hydra configuration fields
    def get_params(name: str):
        return {
            k: v
            for k, v in cfg[name].items()
            if not k.startswith("_")
        }

    # --------------------------------------------------
    # Original JEPA architecture
    # --------------------------------------------------

    model = JEPA(
        encoder=encoder,
        predictor=ARPredictor(
            **get_params("predictor")
        ),
        action_encoder=Embedder(
            **get_params("action_encoder")
        ),
        projector=make_mlp("projector"),
        pred_proj=make_mlp("pred_proj"),
    )

    # --------------------------------------------------
    # Pretrained weights
    # --------------------------------------------------

    state_dict = torch.load(
        weights_path,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(
        state_dict,
        strict=True,
    )

    # --------------------------------------------------
    # Device and evaluation mode
    # --------------------------------------------------

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = model.to(device)
    model.eval()

    n_params = sum(
        p.numel() for p in model.parameters()
    )

    print("Pretrained weights loaded successfully.")
    print(f"Device: {device}")
    print(f"Parameters: {n_params:,}")

    return model


# %%

if __name__ == "__main__":

    model = load_authors_model()

    device = next(model.parameters()).device

    # --------------------------------------------------
    # Dummy observations and actions
    # --------------------------------------------------

    # B=1, T=3, C=3, H=W=224
    pixels = torch.rand(
        1, 3, 3, 224, 224,
        device=device,
    )

    # B=1, T=3, K=5, action_dim=2
    actions = torch.zeros(
        1, 3, 10,
        device=device,
    )

    # --------------------------------------------------
    # Forward inference
    # --------------------------------------------------

    with torch.inference_mode():

        info = model.encode({
            "pixels": pixels,
            "action": actions,
        })

        z = info["emb"]
        a_emb = info["act_emb"]

        z_pred = model.predict(
            z,
            a_emb,
        )

    # --------------------------------------------------
    # Validation
    # --------------------------------------------------

    assert z.shape == (1, 3, 192)
    assert z_pred.shape == (1, 3, 192)
    assert torch.isfinite(z_pred).all()

    print(f"Latent representations: {z.shape}")
    print(f"Predictions: {z_pred.shape}")

    print("Smoke test passed!")