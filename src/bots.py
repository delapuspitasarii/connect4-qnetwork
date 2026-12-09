import random
import numpy as np


def random_bot_action(action_mask: np.ndarray) -> int:
    legal_actions = np.flatnonzero(action_mask == 1)
    if len(legal_actions) == 0:
        return 0
    return int(random.choice(legal_actions))


def _check_win(board: np.ndarray, channel: int) -> bool:
    grid = board[:, :, channel]
    rows, cols = grid.shape

    # Horizontal
    for r in range(rows):
        for c in range(cols - 3):
            if np.all(grid[r, c : c + 4] == 1):
                return True
    # Vertikal
    for r in range(rows - 3):
        for c in range(cols):
            if np.all(grid[r : r + 4, c] == 1):
                return True
    # Diagonal turun
    for r in range(rows - 3):
        for c in range(cols - 3):
            if all(grid[r + i, c + i] == 1 for i in range(4)):
                return True
    # Diagonal naik
    for r in range(3, rows):
        for c in range(cols - 3):
            if all(grid[r - i, c + i] == 1 for i in range(4)):
                return True
    return False


def _drop_piece(board: np.ndarray, col: int, channel: int) -> np.ndarray | None:
    new_board = board.copy()
    for r in range(5, -1, -1):
        if new_board[r, col, 0] == 0 and new_board[r, col, 1] == 0:
            new_board[r, col, channel] = 1
            return new_board
    return None


def heuristic_bot_action(raw_obs: np.ndarray, action_mask: np.ndarray) -> int:
    legal_actions = list(np.flatnonzero(action_mask == 1))
    if not legal_actions:
        return 0

    # 1. Ambil langkah yang langsung menang (channel 0 = pemain aktif)
    for col in legal_actions:
        sim = _drop_piece(raw_obs, col, channel=0)
        if sim is not None and _check_win(sim, channel=0):
            return int(col)

    # 2. Blokir langkah lawan yang akan menang di giliran berikutnya (channel 1 = lawan)
    for col in legal_actions:
        sim = _drop_piece(raw_obs, col, channel=1)
        if sim is not None and _check_win(sim, channel=1):
            return int(col)

    # 3. Prioritaskan kolom tengah (kolom 3) jika tersedia, selain itu acak
    if 3 in legal_actions and random.random() < 0.7:
        return 3

    return int(random.choice(legal_actions))