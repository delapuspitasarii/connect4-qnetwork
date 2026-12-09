import numpy as np


def obs_to_channels(obs_board: np.ndarray) -> np.ndarray:
    """Mengubah observasi PettingZoo (6, 7, 2) menjadi tensor PyTorch (2, 6, 7)."""
    return np.transpose(obs_board.astype(np.float32), (2, 0, 1))


def random_legal_action(action_mask: np.ndarray) -> int:
    legal_cols = np.flatnonzero(action_mask == 1)
    return int(np.random.choice(legal_cols))


def heuristic_action(obs_board: np.ndarray, action_mask: np.ndarray) -> int:
    """Bot heuristik: 1) Menang langsung, 2) Blokir lawan, 3) Prioritas kolom tengah."""
    own = obs_board[:, :, 0]
    opp = obs_board[:, :, 1]
    legal_cols = np.flatnonzero(action_mask == 1)

    def check_win_if_drop(grid: np.ndarray, col: int) -> bool:
        empty_rows = np.where((own[:, col] == 0) & (opp[:, col] == 0))[0]
        if len(empty_rows) == 0:
            return False
        r = empty_rows[-1]
        temp = grid.copy()
        temp[r, col] = 1
        for dr, dc in [(0, 1), (1, 0), (1, 1), (1, -1)]:
            count = 1
            for step in (1, -1):
                nr, nc = r + dr * step, col + dc * step
                while 0 <= nr < 6 and 0 <= nc < 7 and temp[nr, nc] == 1:
                    count += 1
                    nr += dr * step
                    nc += dc * step
            if count >= 4:
                return True
        return False

    for col in legal_cols:
        if check_win_if_drop(own, int(col)):
            return int(col)

    for col in legal_cols:
        if check_win_if_drop(opp, int(col)):
            return int(col)

    center_order = sorted(legal_cols, key=lambda c: abs(int(c) - 3))
    return int(center_order[0])