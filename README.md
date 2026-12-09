# Connect Four — Vanilla Q-Network (Shallow MLP)

Implementasi **Vanilla Q-Network** menggunakan pendekatan *Reinforcement Learning* dengan *Function Approximation* berbasis *Shallow Multi-Layer Perceptron* (MLP) pada permainan papan Connect Four ($6 \times 7$) menggunakan environment Farama PettingZoo (`connect_four_v3`).

## Karakteristik Arsitektur
- **Shallow MLP (2 & 3 Hidden Layers):** Menerima input observasi `(2, 6, 7)` yang di-*flatten* menjadi `84` fitur, diproses melalui **2 atau 3 *hidden layer*** (`128` neuron per layer, aktivasi `ReLU`), serta output layer terikat `Tanh` untuk `7` aksi kolom.
- **Online TD(0) Update:** Pembaruan bobot dilakukan secara langsung (*online*) per transisi langkah menggunakan persamaan *Temporal Difference* Bellman dengan fungsi *Smooth L1 Loss* dan pengoptimal *Adam*.
- **Action Masking:** Memastikan agen hanya memilih kolom yang sah (belum penuh).
- **Evaluasi Otomatis ($\varepsilon = 0$):** Diuji setiap 250 episode sebanyak 100 pertandingan (bergantian sebagai Player 1 dan Player 2) melawan *Random Bot* dan *Heuristic Bot*.

## Cara Menjalankan

1. Aktifkan *virtual environment*:
   ```powershell
   .venv\Scripts\activate
    
    ```