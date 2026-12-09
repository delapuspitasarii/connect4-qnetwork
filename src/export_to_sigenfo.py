import json
import os
import torch
from src.model import build_q_network

OUT_DIR = r"D:\TUBES ML\IF25-31020-SIGENFO\webstack\public\models"

MODELS_TO_EXPORT = [
    {
        "run_dir": "runs/qn-2layer-seed42",
        "pt_name": "qn_2layer_model.pt",
        "json_name": "model_2layer.json",
        "hidden_layers": 2,
        "architecture": "Vanilla-QN-2Layers",
        "default_episode": 15000,
    },
    {
        "run_dir": "runs/qn-3layer-seed42",
        "pt_name": "qn_3layer_model.pt",
        "json_name": "model_3layer.json",
        "hidden_layers": 3,
        "architecture": "Vanilla-QN-3Layers",
        "default_episode": 15000,
    },
]


def resolve_episode(run_dir: str, fallback: int) -> int:
    metrics_path = os.path.join(run_dir, "training_metrics.json")
    if os.path.exists(metrics_path):
        try:
            with open(metrics_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            episodes = data.get("episodes", [])
            if episodes:
                return int(episodes[-1])
        except Exception:
            pass
    return fallback


def export_one(cfg: dict):
    pt_path = os.path.join(cfg["run_dir"], cfg["pt_name"])
    if not os.path.exists(pt_path):
        raise FileNotFoundError(f"Model tidak ditemukan: {pt_path}")

    episode = resolve_episode(cfg["run_dir"], cfg["default_episode"])

    model = build_q_network(hidden_layers=cfg["hidden_layers"], hidden_dim=128)
    model.load_state_dict(torch.load(pt_path, map_location="cpu"))
    model.eval()

    layers_data = []
    for idx, layer in enumerate(model.net):
        if isinstance(layer, torch.nn.Linear):
            layers_data.append({
                "name": f"linear_{idx}",
                "in_features": layer.in_features,
                "out_features": layer.out_features,
                "weight": layer.weight.detach().numpy().tolist(),
                "bias": layer.bias.detach().numpy().tolist(),
            })

    payload = {
        "scheme": "vanilla-qn-mlp",
        "architecture": cfg["architecture"],
        "episode": episode,
        "input_shape": [2, 6, 7],
        "hidden_activation": "relu",
        "output_activation": "tanh",
        "layers": layers_data,
    }

    out_path = os.path.join(OUT_DIR, cfg["json_name"])
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    print(f"Sukses ekspor {cfg['architecture']} (episode {episode}) -> {out_path}")


def main():
    for cfg in MODELS_TO_EXPORT:
        export_one(cfg)


if __name__ == "__main__":
    main()