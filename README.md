# PPO vs DQN CARLA Autonomous Driving Project

Proyek ini membandingkan performa dua algoritma reinforcement learning (PPO dan DQN) untuk autonomous driving di CARLA simulator.

## 📋 Struktur Project

```
PPO_DQN_CARLA_Project/
├── agents/                          # RL agents implementation
│   ├── __init__.py
│   ├── ppo_agent.py                # PPO agent using Stable-Baselines3
│   └── dqn_agent.py                # DQN agent using Stable-Baselines3
├── environments/                    # CARLA environment wrapper
│   ├── __init__.py
│   └── carla_env.py                # Custom Gymnasium environment
├── models/                          # Saved trained models
│   ├── ppo/                        # PPO trained models
│   └── dqn/                        # DQN trained models
├── logs/                           # Tensorboard logs
│   ├── ppo/
│   └── dqn/
├── results/                        # Evaluation results
├── train_ppo.py                    # PPO training script
├── train_dqn.py                    # DQN training script
├── evaluate.py                     # Evaluation script
├── requirements.txt                # Python dependencies
└── README.md                       # Project documentation
```

## 🔧 Instalasi & Setup

### Prerequisites

- Python 3.8+
- CARLA 0.9.15 (sudah ada di folder `CARLA_0.9.15/WindowsNoEditor`)
- Windows OS

### 1. Copy CARLA Python API

```bash
# CARLA Python API sudah ada di:
# d:\KULIAH UMS\skripsi carla ppo dqn\CARLA_0.9.15\WindowsNoEditor\PythonAPI\carla
```

### 2. Install Python Dependencies

```bash
cd "PPO_DQN_CARLA_Project"
pip install -r requirements.txt
```

Dependencies yang diinstall:
- **numpy, scipy** - Numerical computing
- **matplotlib, pandas** - Data visualization & analysis
- **torch** - Deep learning framework
- **stable-baselines3** - RL algorithms (PPO, DQN)
- **gymnasium** - RL environment interface
- **tqdm, pyyaml** - Utilities

## 🚀 Cara Menggunakan

### Step 1: Start CARLA Server

```bash
# Di command prompt Windows
cd "d:\KULIAH UMS\skripsi carla ppo dqn\CARLA_0.9.15\WindowsNoEditor"
CarlaUE4.exe
```

Tunggu sampai CARLA server ready (biasanya muncul di console).

### Step 2: Train PPO Agent

```bash
cd "d:\KULIAH UMS\skripsi carla ppo dqn\PPO_DQN_CARLA_Project"
python train_ppo.py \
    --total-timesteps 500000 \
    --carla-host localhost \
    --carla-port 2000 \
    --town Town05
```

**Parameter PPO:**
- `--learning-rate 3e-4` - Learning rate (default: 3e-4)
- `--n-steps 1024` - Rollout steps (default: 1024)
- `--batch-size 128` - Batch size (default: 128)
- `--n-epochs 8` - Training epochs (default: 8)
- `--gamma 0.99` - Discount factor (default: 0.99)
- `--gae-lambda 0.95` - GAE lambda (default: 0.95)

**Output:**
- Model disimpan ke: `models/ppo/ppo_carla.zip`
- Tensorboard logs: `logs/ppo/`

### Step 3: Train DQN Agent

```bash
python train_dqn.py \
    --total-timesteps 500000 \
    --carla-host localhost \
    --carla-port 2000 \
    --town Town05
```

**Parameter DQN:**
- `--learning-rate 1e-4` - Learning rate (default: 1e-4)
- `--buffer-size 50000` - Replay buffer size (default: 50000)
- `--learning-starts 1000` - Steps sebelum learning (default: 1000)
- `--target-update-frequency 1000` - Update target network (default: 1000)
- `--exploration-fraction 0.1` - Exploration fraction (default: 0.1)

**Output:**
- Model disimpan ke: `models/dqn/dqn_carla.zip`
- Tensorboard logs: `logs/dqn/`

### Step 4: Evaluasi Kedua Agent

```bash
python evaluate.py \
    --num-episodes 10 \
    --ppo-model-path models/ppo/ppo_carla.zip \
    --dqn-model-path models/dqn/dqn_carla.zip
```

**Output:**
- Metrics (CSV): `results/ppo_metrics.csv`, `results/dqn_metrics.csv`
- Comparison plot: `results/comparison.png`
- Console output dengan detailed statistics

## 📊 Environment Configuration

### State Representation (6D)

$$o_t = [v_t, th_t, st_t, he_t, lo_t, pr_t]$$

- `v_t`: Normalized velocity (0-1)
- `th_t`: Current throttle value (-1 to 1)
- `st_t`: Current steer value (-1 to 1)
- `he_t`: Heading error w.r.t. waypoint
- `lo_t`: Lane offset from lane center
- `pr_t`: Progress (distance traveled)

### Action Spaces

**PPO (Continuous):**
- Action shape: (2,) - [steer, throttle]
- Range: [-1, 1] untuk both dimensions

**DQN (Discrete):**
- 5 discrete actions:
  - 0: Go straight with throttle
  - 1: Turn left with throttle
  - 2: Turn right with throttle
  - 3: Brake
  - 4: Emergency brake

### Reward Function

$$R_t = v_t + 0.5\max(pr_t, 0) - 0.05|st_t| - 0.1|he_t| - 0.1|lo_t| + R_t^{col}$$

- `v_t`: Speed component
- `0.5*max(pr_t, 0)`: Progress reward
- `-0.05|st_t|`: Steer penalty
- `-0.1|he_t|`: Heading error penalty
- `-0.1|lo_t|`: Lane offset penalty
- `R_t^{col}`: Collision penalty (-20)

### CARLA Configuration

| Parameter | Value |
|-----------|-------|
| Simulator | CARLA 0.9.15 |
| Mode | Synchronous |
| Delta Time | 0.05 seconds |
| Max Steps | 600 |
| Vehicle | Tesla Model 3 |

## 📈 Evaluation Metrics

Setelah training, evaluation mengukur:

1. **Mean Reward** - Average reward per episode
2. **Reward Std Dev** - Stability of rewards
3. **Episode Length** - Average steps per episode
4. **Collision Rate** - Percentage of episodes dengan collision
5. **Success Rate** - Percentage tanpa collision
6. **Distance Traveled** - Total distance per episode
7. **Max/Min Reward** - Best/worst episode

## 🧠 Algorithm Details

### PPO (Proximal Policy Optimization)

**Objective Function:**
$$L^{CLIP}(\theta) = \hat{E_t}[\min(r_t(\theta)\hat{A_t}, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A_t})]$$

**Features:**
- Policy gradient method
- Clip objective untuk stabilitas
- Actor-Critic architecture
- Continuous action output

### DQN (Deep Q-Network)

**Q-Value Update:**
$$y_t = r_t + \gamma(1-d_t)\max_{a'} Q_{target}(s_{t+1}, a')$$

**Loss Function:**
$$\mathcal{L} = (Q_{online}(s_t, a_t) - y_t)^2$$

**Features:**
- Value-based method
- Target network untuk stabilitas
- Experience replay buffer
- Epsilon-greedy exploration
- Discrete action output

## 📝 Monitoring Training

### Tensorboard

```bash
# Lihat training progress dengan tensorboard
tensorboard --logdir logs/
```

Buka browser ke: `http://localhost:6006`

## 🔍 Troubleshooting

### CARLA Connection Error

```
Error: Failed to connect to CARLA server
```

**Solusi:**
1. Pastikan CARLA server sudah running: `CarlaUE4.exe`
2. Check port (default: 2000) tidak digunakan
3. Coba timeout lebih lama:
   ```bash
   python train_ppo.py --carla-host localhost --carla-port 2000
   ```

### Out of Memory Error

Jika GPU kehabisan memory:
```bash
# Reduce batch size atau n_steps untuk PPO
python train_ppo.py --batch-size 64 --n-steps 512

# Reduce buffer size untuk DQN
python train_dqn.py --buffer-size 25000
```

### Episode Terminates Too Early

Jika episode terus collision:
1. Check reward function (mungkin terlalu strict)
2. Reduce steer penalty:
   - Edit `carla_env.py` line untuk steer_penalty
3. Increase max steps

## 📁 File Descriptions

| File | Deskripsi |
|------|-----------|
| `carla_env.py` | Custom Gymnasium environment wrapper untuk CARLA |
| `ppo_agent.py` | PPO agent implementation using Stable-Baselines3 |
| `dqn_agent.py` | DQN agent implementation using Stable-Baselines3 |
| `train_ppo.py` | Main training script untuk PPO |
| `train_dqn.py` | Main training script untuk DQN |
| `evaluate.py` | Evaluation script untuk kedua agents |

## 🎯 Typical Workflow

```
1. Start CARLA Server (CarlaUE4.exe)
   ↓
2. Train PPO Agent
   python train_ppo.py --total-timesteps 500000
   ↓
3. Train DQN Agent (di terminal baru)
   python train_dqn.py --total-timesteps 500000
   ↓
4. Evaluate Both Agents
   python evaluate.py --num-episodes 10
   ↓
5. Check Results
   - CSV files: results/ppo_metrics.csv, results/dqn_metrics.csv
   - Plot: results/comparison.png
   - Tensorboard: tensorboard --logdir logs/
```

## 📚 References

- CARLA: https://carla.readthedocs.io/
- Stable-Baselines3: https://stable-baselines3.readthedocs.io/
- Gymnasium: https://gymnasium.farama.org/
- PPO Paper: https://arxiv.org/abs/1707.06347
- DQN Paper: https://arxiv.org/abs/1312.5602

## 📞 Notes

- Pastikan CARLA server sudah fully loaded sebelum training
- Training membutuhkan GPU untuk kecepatan optimal
- Total dari beiden training bisa memakan waktu beberapa jam
- Save model secara periodik (gunakan callbacks)

---

**Created for:** Skripsi CARLA PPO DQN Comparison  
**Last Updated:** April 2026
