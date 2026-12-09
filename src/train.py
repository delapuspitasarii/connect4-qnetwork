import argparse
import copy
import json
import os
import random
import numpy as np
import torch
from pettingzoo.classic import connect_four_v3

from src.agent import QNetworkAgent
from src.bots import (
    _check_win,
    _drop_piece,
    heuristic_bot_action,
    random_bot_action,
)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def count_immediate_wins(raw_board: np.ndarray, mask: np.ndarray, channel: int) -> int:
    """Menghitung berapa banyak kolom legal yang langsung menghasilkan 4-sejajar untuk `channel`."""
    threats = 0
    for col in np.flatnonzero(mask == 1):
        sim = _drop_piece(raw_board, int(col), channel=channel)
        if sim is not None and _check_win(sim, channel=channel):
            threats += 1
    return threats


def compute_shaped_reward(
    env_reward: float,
    done: bool,
    prev_raw_obs: np.ndarray,
    prev_mask: np.ndarray,
    action: int,
    curr_raw_obs: np.ndarray,
    curr_mask: np.ndarray,
) -> float:
    """
    Memberikan sinyal taktis tambahan di setiap langkah agar Vanilla Q-Network
    cepat belajar memblokir ancaman lawan dan membangun serangan 3-sejajar.
    """
    if done:
        return float(env_reward)

    shaped = float(env_reward)

    # 1. Apakah sebelum melangkah lawan punya ancaman menang langsung (channel 1), dan aksi kita memblokirnya?
    opp_threats_before = count_immediate_wins(prev_raw_obs, prev_mask, channel=1)
    if opp_threats_before > 0:
        sim_after_move = _drop_piece(prev_raw_obs, action, channel=0)
        if sim_after_move is not None:
            opp_threats_after = count_immediate_wins(sim_after_move, prev_mask, channel=1)
            if opp_threats_after < opp_threats_before:
                shaped += 0.25  # Hadiah memblokir ancaman menang lawan!
            else:
                shaped -= 0.30  # Hukuman karena membiarkan lawan punya langkah menang terbuka

    # 2. Apakah setelah melangkah agen berhasil menciptakan ancaman menang baru (channel 0)?
    my_threats_now = count_immediate_wins(curr_raw_obs, curr_mask, channel=0)
    if my_threats_now >= 2:
        shaped += 0.25  # Double-threat (jebakan 2 arah)
    elif my_threats_now == 1:
        shaped += 0.10  # Ancaman 3-sejajar terbuka

    # 3. Bonus kecil untuk kontrol kolom tengah (kolom 2, 3, 4) di fase awal permainan
    if action == 3:
        shaped += 0.02
    elif action in (2, 4):
        shaped += 0.01

    return shaped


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
    parser.add_argument("--episodes", type=int, default=15000, help="Jumlah episode training")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    run_dir = f"runs/qn-{args.layers}layer-seed{args.seed}"
    os.makedirs(run_dir, exist_ok=True)

    agent = QNetworkAgent(hidden_layers=args.layers, hidden_dim=args.hidden_dim)
    agent.configure_schedule(args.episodes)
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

    print(
        f"Mulai training Vanilla Q-Network ({args.layers} Hidden Layers, {args.hidden_dim} unit, "
        f"{args.episodes} ep) | Device: {agent.device}"
    )

    recent_losses = []
    best_combined_wr = -1.0
    best_state_dict = None
    best_episode = 0

    for ep in range(1, args.episodes + 1):
        env.reset(seed=args.seed + ep)
        agent_player = "player_0" if ep % 2 == 1 else "player_1"

        # Rotasi 3 jenis lawan: Heuristik (50%), Self-Play (25%), Acak (25%)
        mode = ep % 4
        if mode in (0, 1):
            opp_mode = "heuristic"
        elif mode == 2:
            opp_mode = "self"
        else:
            opp_mode = "random"

        last_obs = None
        last_raw_obs = None
        last_mask = None
        last_action = None

        for player in env.agent_iter():
            obs_dict, reward, termination, truncation, _ = env.last()
            done = termination or truncation
            raw_obs = obs_dict["observation"]
            obs = np.transpose(raw_obs, (2, 0, 1))
            mask = obs_dict["action_mask"]

            if player == agent_player:
                if last_obs is not None:
                    shaped_r = compute_shaped_reward(
                        env_reward=reward,
                        done=done,
                        prev_raw_obs=last_raw_obs,
                        prev_mask=last_mask,
                        action=last_action,
                        curr_raw_obs=raw_obs,
                        curr_mask=mask,
                    )
                    loss = agent.update_with_symmetry(
                        last_obs, last_action, shaped_r, obs, mask, done
                    )
                    recent_losses.append(loss)

                if done:
                    env.step(None)
                    continue

                action = agent.select_action(obs, mask, eval_mode=False)
                last_obs = obs
                last_raw_obs = raw_obs.copy()
                last_mask = mask.copy()
                last_action = action
                env.step(action)
            else:
                if done:
                    env.step(None)
                    continue

                if opp_mode == "heuristic":
                    opp_action = heuristic_bot_action(raw_obs, mask)
                elif opp_mode == "self":
                    opp_action = agent.select_action(obs, mask, eval_mode=False)
                else:
                    opp_action = random_bot_action(mask)
                env.step(opp_action)

        agent.decay_epsilon()

        if ep % 500 == 0 or ep == args.episodes:
            avg_loss = float(np.mean(recent_losses[-500:])) if recent_losses else 0.0
            wr_random = evaluate_agent(agent, "random", games=100)
            wr_heuristic = evaluate_agent(agent, "heuristic", games=100)

            metrics["episodes"].append(ep)
            metrics["loss"].append(round(avg_loss, 5))
            metrics["win_rate_random"].append(round(wr_random, 2))
            metrics["win_rate_heuristic"].append(round(wr_heuristic, 2))

            combined = wr_random + (2.5 * wr_heuristic)
            if combined >= best_combined_wr:
                best_combined_wr = combined
                best_state_dict = copy.deepcopy(agent.q_net.state_dict())
                best_episode = ep

            print(
                f"[Ep {ep:5d}/{args.episodes}] eps={agent.eps:.3f} | "
                f"loss={avg_loss:.4f} | vs Random: {wr_random:5.1f}% | vs Heuristic: {wr_heuristic:5.1f}%"
            )

    if best_state_dict is not None:
        agent.q_net.load_state_dict(best_state_dict)
        print(f"\nMenggunakan checkpoint terbaik dari Episode {best_episode}!")

    model_path = os.path.join(run_dir, f"qn_{args.layers}layer_model.pt")
    metrics_path = os.path.join(run_dir, "training_metrics.json")
    agent.save(model_path)

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Selesai! Model: {model_path} | Metrics: {metrics_path}")


if __name__ == "__main__":
    main()