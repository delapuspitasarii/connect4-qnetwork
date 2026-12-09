# Connect Four — Deep Q-Network (DQN)

Implementasi **Q-Network (CNN-DQN & MLP-DQN)** pada permainan papan Connect Four ($6 \times 7$) menggunakan standar environment **Farama PettingZoo (`connect_four_v3`)**.

## Fitur Utama
- **Arsitektur CNN-DQN & MLP-DQN** dengan input tensor `(2, 6, 7)` sesuai kontrak observasi PettingZoo.
- **Action Masking** untuk mencegah agen memilih kolom yang sudah penuh.
- **Experience Replay Buffer** & **Target Network** + **Gradient Clipping** untuk stabilitas pelatihan.
- **Evaluasi Otomatis ($\varepsilon = 0$)** melawan *Random Bot* dan *Heuristic Bot* (bergantian sebagai Player 1 dan Player 2).

## Cara Menjalankan
1. Aktifkan virtual environment:
   ```powershell
   .venv\Scripts\activate

   ```