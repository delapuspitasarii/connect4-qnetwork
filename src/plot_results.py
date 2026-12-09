import argparse
import json
import os
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description="Plot hasil evaluasi Vanilla Q-Network")
    parser.add_argument("--run-dir", type=str, required=True, help="Folder hasil run (misal: runs/qn-2layer-seed42)")
    args = parser.parse_args()

    metrics_path = os.path.join(args.run_dir, "training_metrics.json")
    with open(metrics_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    episodes = data["episodes"]
    wr_random = data["win_rate_random"]
    wr_heuristic = data["win_rate_heuristic"]
    losses = data["loss"]
    arch = data.get("architecture", "Vanilla-QN")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    # Grafik 1: Win Rate
    ax1.plot(episodes, wr_random, marker="o", label="vs Random Bot", linewidth=2)
    ax1.plot(episodes, wr_heuristic, marker="s", label="vs Heuristic Bot", linewidth=2)
    ax1.set_title(f"Win Rate Evaluasi ({arch})")
    ax1.set_xlabel("Episode Training")
    ax1.set_ylabel("Win Rate (%)")
    ax1.set_ylim(-5, 105)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend()

    # Grafik 2: Online TD Loss
    ax2.plot(episodes, losses, marker="^", color="crimson", label="Online TD MSE Loss", linewidth=2)
    ax2.set_title(f"Kurva Loss Pelatihan ({arch})")
    ax2.set_xlabel("Episode Training")
    ax2.set_ylabel("Mean Squared Error Loss")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend()

    plt.tight_layout()
    out_path = os.path.join(args.run_dir, "kurva_evaluasi_qn.png")
    plt.savefig(out_path, dpi=200)
    print(f"Grafik tersimpan di: {out_path}")


if __name__ == "__main__":
    main()