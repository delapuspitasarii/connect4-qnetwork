import argparse
import json
import os
import random
from typing import Dict, List

import numpy as np
import torch
from pettingzoo.classic import connect_four_v3

from src.agent import DQNAgent
from src.bots import heuristic_action, obs_to_channels, random_legal_action


def evaluate_agent(agent: DQNAgent, opponent_type: str = "heuristic", num_games: int = 100) -> Dict[str, float]:
    env = connect_four_v3.env()
    wins, draws, losses = 0, 0, 0

    for game_idx in range(num_games):
        env.reset(seed=1000 + game_idx)
        dqn_player = "player_0" if game_idx % 2 == 0 else "player_1"

        for agent_name in env.agent_iter():
            obs, reward, termination, truncation, _ = env.last()
            if termination or truncation:
                if agent_name == dqn_player:
                    if reward > 0:
                        wins += 1
                    elif reward < 0:
                        losses += 1
                    else:
                        draws += 1
                action = None
            else:
                mask = obs["action_mask"]
                if agent_name == dqn_player:
                    state = obs_to_channels(obs["observation"])
                    action = agent.select_action(state, mask, eval_mode=True)
                else:
                    action = (
                        random_legal_action(mask)
                        if opponent_type == "random"
                        else heuristic_action(obs["observation"], mask)
                    )
            env.step(action)

    env.close()
    return {
        "opponent": opponent_type,
        "games": num_games,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "win_rate_pct": round((wins / num_games) * 100, 2),
        "half_points": wins + 0.5 * draws,
    }


def main():
    parser = argparse.ArgumentParser(description="Training Q-Network pada Connect Four")
    parser.add_argument("--arch", type=str, default="cnn", choices=["cnn", "mlp"])
    parser.add_argument("--episodes", type=int, default=3000)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--eval-games", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    out_dir = args.output_dir or f"runs/dqn-{args.arch}-seed{args.seed}"
    os.makedirs(out_dir, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    agent = DQNAgent(arch=args.arch)
    env = connect_four_v3.env()
    history: List[Dict] = []

    print(f"Mulai training Q-Network ({args.arch.upper()}) | Device: {agent.device}")

    for ep in range(1, args.episodes + 1):
        env.reset(seed=args.seed + ep)
        dqn_player = "player_0" if ep % 2 == 1 else "player_1"

        if ep <= args.episodes * 0.4:
            opponent_mode = "random"
        elif random.random() < 0.6:
            opponent_mode = "heuristic"
        else:
            opponent_mode = "self_play"

        pending = None
        ep_losses: List[float] = []

        for agent_name in env.agent_iter():
            obs, reward, termination, truncation, _ = env.last()
            done = termination or truncation
            mask = obs["action_mask"]
            state = obs_to_channels(obs["observation"])

            if agent_name == dqn_player:
                if pending is not None:
                    prev_s, prev_a = pending
                    agent.replay_buffer.push(prev_s, prev_a, float(reward), state, mask, done)
                    loss_val = agent.train_step()
                    if loss_val > 0:
                        ep_losses.append(loss_val)
                    pending = None

                action = None if done else agent.select_action(state, mask, eval_mode=False)
                if not done:
                    pending = (state, action)
            else:
                if done:
                    action = None
                elif opponent_mode == "random":
                    action = random_legal_action(mask)
                elif opponent_mode == "heuristic":
                    action = heuristic_action(obs["observation"], mask)
                else:
                    action = agent.select_action(state, mask, eval_mode=False)

            env.step(action)

        agent.decay_epsilon()

        if ep % args.eval_interval == 0 or ep == args.episodes:
            eval_rand = evaluate_agent(agent, "random", num_games=args.eval_games)
            eval_heur = evaluate_agent(agent, "heuristic", num_games=args.eval_games)
            avg_loss = round(float(np.mean(ep_losses)), 5) if ep_losses else 0.0

            row = {
                "episode": ep,
                "epsilon": round(agent.epsilon, 4),
                "avg_loss": avg_loss,
                "vs_random_win_rate": eval_rand["win_rate_pct"],
                "vs_random_half_points": eval_rand["half_points"],
                "vs_heuristic_win_rate": eval_heur["win_rate_pct"],
                "vs_heuristic_half_points": eval_heur["half_points"],
            }
            history.append(row)
            print(
                f"[Ep {ep:4d}/{args.episodes}] eps={agent.epsilon:.3f} | loss={avg_loss:.4f} | "
                f"vs Random: {eval_rand['win_rate_pct']:5.1f}% | "
                f"vs Heuristic: {eval_heur['win_rate_pct']:5.1f}%"
            )

    env.close()

    model_path = os.path.join(out_dir, f"dqn_{args.arch}_model.pt")
    torch.save({"arch": args.arch, "state_dict": agent.q_net.state_dict()}, model_path)

    metrics_path = os.path.join(out_dir, "training_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "scheme": f"dqn-{args.arch}",
                "seed": args.seed,
                "episodes": args.episodes,
                "evaluation_history": history,
            },
            f,
            indent=2,
        )

    print(f"\nSelesai! Model: {model_path} | Metrics: {metrics_path}")


if __name__ == "__main__":
    main()