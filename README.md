# AUV-IITK RL Challenge: ATAL Dead-Balance

> **Full Guide & Track Details:** See [`ATAL-RL-Challenge.pdf`](ATAL-RL-Challenge.pdf) (or `../ATAL-RL-Challenge.pdf`).

Welcome to this hands-on AUV-IITK **Reinforcement Learning Controls** track—built as an accessible introduction for first-year students to learn RL in simulation. Your goal is to train a policy for **ATAL** that holds target depth and rejects rocking disturbances using **only its four vertical thrusters (`M2, M3, M6, M7`)**.

In [`cad/auv.xml`](cad/auv.xml), ATAL is mechanically constrained in `X`, `Y`, and yaw, leaving three Degrees of Freedom: vertical heave (`Z`), roll (`roll_x`), and pitch (`pitch_y`). Because there are no forward or lateral thrusters active in this task, stability depends entirely on vertical thrust allocation.

---

## 5-Phase Challenge Progression

| Phase | Name | Mode | Obs / Act | Perturbations | Goal |
| :---: | :--- | :--- | :---: | :---: | :--- |
| **1** | Explore & PID | `pid_baseline.py` | — | Optional | Run MuJoCo viewer & PID across phases |
| **2** | Calm Depth Hold | `depth_1` | `2` / `1` | Off (tilt locked) | Hover smoothly at `-1.50 m` (16k steps) |
| **3** | Vertical Wave Pokes | `depth_1` | `2` / `1` | Vertical pokes | Recover depth after vertical impulses |
| **4** | 4-Thruster Anti-Rocking | `vertical_4` | `6` / `4` | Off-center pokes | Independently command `M2, M3, M6, M7` to damp roll & pitch |
| **5** | Hard Disturbance & Efficiency | `vertical_4` | `6` / `4` | Strong off-center | Beat `pid_baseline.py --phase 5` on error & thrust |

---

## Quickstart

### 1. Fork, clone & install dependencies

Fork [`github.com/AUV-IITK/RL-Challenge-FY-2026`](https://github.com/AUV-IITK/RL-Challenge-FY-2026) to your GitHub account, then clone your fork:

```bash
git clone https://github.com/<your-username>/RL-Challenge-FY-2026.git
cd RL-Challenge-FY-2026
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Phase 1 — Inspect the simulator & PID baseline

```bash
python3 pid_baseline.py --phase 2
python3 pid_baseline.py --phase 4
python3 animate.py --mode viewer --pid --phase 4
```

### 3. Phases 2–5 — Edit & train your reward starter

Open [`challenge_template.py`](challenge_template.py), implement `my_reward(obs, action, info)`, and train across Phases 2–5 (either by editing `PHASE` inside the script or passing `--phase`):

```bash
python3 challenge_template.py --phase 2 --steps 16384
python3 challenge_template.py --phase 3 --steps 16384
python3 challenge_template.py --phase 4 --steps 49152
python3 challenge_template.py --phase 5 --steps 65536
```

*(Optionally, `python3 train.py --phase 4` trains the built-in default reward from `auv_env.py` as a quick sanity check. On macOS, launch interactive GUI windows with `mjpython animate.py --mode viewer ...`.)*

### 4. Render Rollout Video & Compare vs. PID

```bash
python3 animate.py --mode video --phase 4 --gif
python3 pid_baseline.py --phase 4
```

Trained checkpoints auto-save to `checkpoints/phase{N}_policy.pt`, and rollout videos/GIFs save automatically to `results_depth/` (Phases 2–3) and `results_balance/` (Phases 4–5).

---

## Repository Contents

- [`auv_env.py`](auv_env.py) — Constrained MuJoCo Gymnasium environment (`AUVDeadBalanceEnv`), `PHASE_PRESETS`, `state_dict(obs)`.
- [`challenge_template.py`](challenge_template.py) — Starter file (`PHASE`, `TOTAL_STEPS`, `my_reward`) supporting `--phase`, `--steps`, `--seed`.
- [`train.py`](train.py) — Clean PyTorch PPO Actor-Critic trainer (`checkpoints/phase{N}_policy.pt`).
- [`pid_baseline.py`](pid_baseline.py) — Tuned classical PID benchmark across Phases 2–5.
- [`animate.py`](animate.py) — Live MuJoCo viewer and offscreen MP4/GIF renderer (`results_depth/`, `results_balance/`).
- [`cad/`](cad/) — Provided CAD assets (`atal_auv.step`, `*.stl`, `auv.urdf`, `auv.xml`).

---

## Deliverables & GitHub Submission

Commit and push all deliverables below to your **public fork** on GitHub (`venv/` and `__pycache__/` are already excluded in `.gitignore`), then submit your **forked GitHub repository link** via the Google Form provided:

- Modified scripts at repo root (`challenge_template.py`, and `train.py` if changed).
- `checkpoints/` — Saved PPO weights (`phase2_policy.pt` ... `phase5_policy.pt`).
- `results_depth/` — Phase 2–3 rollout animations (`.mp4` / `.gif`) for Calm Depth & Vertical Waves.
- `results_balance/` — Phase 4–5 rollout animations (`.mp4` / `.gif`) for 4-Thruster Anti-Rocking.
- `README.md` — Brief run notes and RL vs. PID benchmark summary.
- `report.pdf` — A short **1–2 page typed report written strictly in your own words** committed at the repo root (AI tools are encouraged for learning/debugging, but raw AI copy-paste will not be accepted).
