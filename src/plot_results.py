import argparse
import json
import os
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=str, required=True)
    args = parser.parse_args()

    metrics_file = os.path.join(args.run_dir, "training_metrics.json")
    with open(metrics_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    hist = data["evaluation_history"]
    episodes = [h["episode"] for h in hist]
    win_rand = [h["vs_random_win_rate"] for h in hist]
    win_heur = [h["vs_heuristic_win_rate"] for h in hist]
    losses = [h["avg_loss"] for h in hist]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    ax1.plot(episodes, win_rand, marker="o", label="vs Random Bot", color="#16a34a")
    ax1.plot(episodes, win_heur, marker="s", label="vs Heuristic Bot", color="#2563eb")
    ax1.set_title(f"Win Rate Evaluasi ({data['scheme'].upper()})")
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Win Rate (%)")
    ax1.set_ylim(0, 100)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend()

    ax2.plot(episodes, losses, marker="^", label="Avg Smooth L1 Loss", color="#7c3aed")
    ax2.set_title("Kurva Loss Pelatihan")
    ax2.set_xlabel("Episode")
    ax2.set_ylabel("Loss")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend()

    plt.tight_layout()
    out_img = os.path.join(args.run_dir, "kurva_evaluasi_dqn.png")
    plt.savefig(out_img, dpi=200)
    print(f"Grafik tersimpan di: {out_img}")


if __name__ == "__main__":
    main()