import argparse
import json
import os
import random
import numpy as np
import torch
from pettingzoo.classic import connect_four_v3

from src.agent import QNetworkAgent
from src.bots import random_bot_action, heuristic_bot_action


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def evaluate_agent(agent: QNetworkAgent, opponent_type: str, games: int = 100) -> float:
    env = connect_four_v3.env()
    wins = 0

    for g in range(games):
        env.reset(seed=10000 + g)
        agent_player = "player_0" if g % 2 == 0 else "player_1"

        for player in env.agent_iter():
            obs_dict, reward, termination, truncation, _ = env.last()
            done = termination or truncation

            if done:
                if player == agent_player and reward == 1:
                    wins += 1
                env.step(None)
                continue

            obs = np.transpose(obs_dict["observation"], (2, 0, 1))
            mask = obs_dict["action_mask"]

            if player == agent_player:
                action = agent.select_action(obs, mask, eval_mode=True)
            else:
                if opponent_type == "random":
                    action = random_bot_action(mask)
                else:
                    action = heuristic_bot_action(obs_dict["observation"], mask)

            env.step(action)

    env.close()
    return (wins / games) * 100.0


def main():
    parser = argparse.ArgumentParser(description="Train Vanilla Q-Network (Shallow MLP) on Connect Four")
    parser.add_argument("--layers", type=int, default=2, choices=[2, 3], help="Jumlah hidden layer (2 atau 3)")
    parser.add_argument("--hidden-dim", type=int, default=128, help="Jumlah neuron per hidden layer")
    parser.add_argument("--episodes", type=int, default=3000, help="Jumlah episode training")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    run_dir = f"runs/qn-{args.layers}layer-seed{args.seed}"
    os.makedirs(run_dir, exist_ok=True)

    agent = QNetworkAgent(hidden_layers=args.layers, hidden_dim=args.hidden_dim)
    env = connect_four_v3.env()

    metrics = {
        "architecture": f"Vanilla-QN-{args.layers}Layers",
        "hidden_layers": args.layers,
        "hidden_dim": args.hidden_dim,
        "episodes": [],
        "loss": [],
        "win_rate_random": [],
        "win_rate_heuristic": [],
    }

    print(f"Mulai training Vanilla Q-Network ({args.layers} Hidden Layers, {args.hidden_dim} unit) | Device: {agent.device}")

    recent_losses = []

    for ep in range(1, args.episodes + 1):
        env.reset(seed=args.seed + ep)
        agent_player = "player_0" if ep % 2 == 1 else "player_1"
        use_heuristic_opp = (ep % 2 == 0)

        last_obs = None
        last_action = None

        for player in env.agent_iter():
            obs_dict, reward, termination, truncation, _ = env.last()
            done = termination or truncation
            obs = np.transpose(obs_dict["observation"], (2, 0, 1))
            mask = obs_dict["action_mask"]

            if player == agent_player:
                if last_obs is not None:
                    loss = agent.update_online(last_obs, last_action, reward, obs, mask, done)
                    recent_losses.append(loss)

                if done:
                    env.step(None)
                    continue

                action = agent.select_action(obs, mask, eval_mode=False)
                last_obs = obs
                last_action = action
                env.step(action)
            else:
                if done:
                    env.step(None)
                    continue

                if use_heuristic_opp:
                    opp_action = heuristic_bot_action(obs_dict["observation"], mask)
                else:
                    opp_action = random_bot_action(mask)
                env.step(opp_action)

        agent.decay_epsilon()

        if ep % 250 == 0 or ep == args.episodes:
            avg_loss = float(np.mean(recent_losses[-500:])) if recent_losses else 0.0
            wr_random = evaluate_agent(agent, "random", games=100)
            wr_heuristic = evaluate_agent(agent, "heuristic", games=100)

            metrics["episodes"].append(ep)
            metrics["loss"].append(round(avg_loss, 5))
            metrics["win_rate_random"].append(round(wr_random, 2))
            metrics["win_rate_heuristic"].append(round(wr_heuristic, 2))

            print(
                f"[Ep {ep:4d}/{args.episodes}] eps={agent.eps:.3f} | "
                f"loss={avg_loss:.4f} | vs Random: {wr_random:5.1f}% | vs Heuristic: {wr_heuristic:5.1f}%"
            )

    model_path = os.path.join(run_dir, f"qn_{args.layers}layer_model.pt")
    metrics_path = os.path.join(run_dir, "training_metrics.json")
    agent.save(model_path)

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nSelesai! Model: {model_path} | Metrics: {metrics_path}")


if __name__ == "__main__":
    main()