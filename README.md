# Unitree RL Lab — RL & Web 3D Digital Twin

[![IsaacSim](https://img.shields.io/badge/IsaacSim-5.1.0-blue.svg)](https://docs.omniverse.nvidia.com/isaacsim/latest/overview.html)
[![Isaac Lab](https://img.shields.io/badge/IsaacLab-2.3.0-blue.svg)](https://isaac-sim.github.io/IsaacLab)
[![License](https://img.shields.io/badge/License-Apache--2.0-yellow.svg)](LICENCE)

Reinforcement learning training, MuJoCo Sim2Sim verification, and Sim2Real deployment for Unitree robots (**Go2**, **Go2W**, **B2**, **H1**, **G1-23dof**, **G1-29dof**), extended with a **browser-based Web Control Portal** and live **Three.js 3D Digital Twin** (`index.html`).

> **Note:** All bundled robots are supported in training configs and the Web Portal 3D Digital Twin selector, **but end-to-end deployment and the Web Control Portal have been tested on Unitree Go2 only.**

<p align="center">
  <img src="doc/web_portal.png" alt="Unitree RL Web Control Portal and 3D Digital Twin" width="520" />
</p>

---

## Features

- **Isaac Lab RL Training & Export:** Train velocity/locomotion policies with RSL-RL PPO and export TorchScript / ONNX checkpoints.
- **C++ Deployment Controller (`deploy/robots/go2`):**
  - `go2_ctrl` (`main.cpp`) — WebSocket + FSM controller with real-time 3D Digital Twin telemetry (for **MuJoCo Sim2Sim**).
  - `go2_ctrl_new` (`main_new.cpp`) — Adds automatic `MotionSwitcherClient` release/restore for **physical Unitree Go2** hardware.
  - Includes safe crouch/stand FSM states (`State_Crouch.h`, `State_FixStand.h`, `State_RLBase.h`).
- **Browser Web Portal & 3D Digital Twin (`index.html`):** Supports selecting all bundled Unitree robots (`go2`, `go2w`, `b2`, `h1`, `g1_23dof`, `g1_29dof`) from `unitree_ros/robots/`, connect/disconnect, start/stop RL walking policy, E-stop, live activity logs, and English/Japanese UI toggle *(tested on Go2 only)*.

---

## 1. Training Setup (Isaac Lab)

### Prerequisites
- [Isaac Lab](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html) installed in a conda environment (e.g. `env_isaaclab`).
- [Git LFS](https://git-lfs.com/) installed (`sudo apt install git-lfs && git lfs install`) — required to download all bundled robot USD models, URDF meshes, and Digital Twin assets directly with this repo (no separate Hugging Face or `unitree_ros` download needed).

### Clone & Install
```bash
git lfs install
git clone https://github.com/sallu-786/unitree_rl_lab_working_repo.git
cd unitree_rl_lab_working_repo
git lfs pull   # downloads bundled USD models, URDF meshes, and 3D Digital Twin assets

conda activate env_isaaclab
./unitree_rl_lab.sh -i
```

### Robot Models (USD Default & URDF Included)
Both **USD** (`unitree_model/`) and **URDF** (`unitree_ros/robots/`) models for Go2, Go2W, B2, H1, and G1 are bundled directly in this repository via Git LFS, and their paths are **automatically resolved** in `source/unitree_rl_lab/unitree_rl_lab/assets/robots/unitree.py`:

- **Default:** Uses **USD** models (`unitree_model/`). No configuration edits needed.
- **Switch to URDF (optional, Isaac Sim >= 5.0):**
  ```bash
  export UNITREE_ASSET_FORMAT=urdf
  ```
- *(Optional)* You can still point to custom asset folders with `UNITREE_MODEL_DIR` or `UNITREE_ROS_DIR`.

### Train & Play
```bash
# List available tasks
./unitree_rl_lab.sh -l

# Train (example: Go2 velocity)
python scripts/rsl_rl/train.py --headless --task Unitree-Go2-Velocity

# Evaluate & export ONNX/JIT policy
python scripts/rsl_rl/play.py --task Unitree-Go2-Velocity
```

---

## 2. Deployment Build (Sim2Sim & Sim2Real)

### Install Dependencies & `unitree_sdk2`
```bash
sudo apt update && sudo apt install -y \
  libyaml-cpp-dev libboost-all-dev libeigen3-dev libspdlog-dev libfmt-dev websocketd

git clone https://github.com/unitreerobotics/unitree_sdk2.git
cd unitree_sdk2 && mkdir build && cd build
cmake .. -DBUILD_EXAMPLES=OFF
sudo make install
```

### Download ONNX Runtime Library
Place the `onnxruntime-linux-x64-1.22.0` library files in `deploy/thirdparty/onnxruntime-linux-x64-1.22.0/lib/`:
```bash
wget https://github.com/microsoft/onnxruntime/releases/download/v1.22.0/onnxruntime-linux-x64-1.22.0.tgz
tar -xzf onnxruntime-linux-x64-1.22.0.tgz
cp -r onnxruntime-linux-x64-1.22.0/lib/* deploy/thirdparty/onnxruntime-linux-x64-1.22.0/lib/
```

### Build a Robot Controller
Replace `go2` with your target robot (`go2`, `go2w`, `b2`, `h1`, `g1_23dof`, `g1_29dof`):
```bash
cd deploy/robots/go2
mkdir -p build && cd build
cmake .. && make -j
```
For `go2`, this builds both `go2_ctrl` (Sim2Sim) and `go2_ctrl_new` (real Go2 with automatic `MotionSwitcherClient` handling).

---

## 3. Running the Web Control Portal (All Robots — Tested on Go2 Only)

The web portal (`index.html`, `web_portal.sh`, `web_portal_new.sh`) supports switching between all bundled robots (**`go2`**, **`go2w`**, **`b2`**, **`h1`**, **`g1_23dof`**, **`g1_29dof`**) via the UI dropdown, CLI argument, or URL parameter (`?robot=<id>`).

> **Tested on Go2 only:** Live WebSocket control and real-hardware verification have been tested **only on Go2**. Non-Go2 C++ controllers (`deploy/robots/<robot>/main.cpp`) currently use standard Unitree CLI/joystick input by default and require porting the JSON stdin/stdout WebSocket bridge from `deploy/robots/go2/main.cpp` for live web button/state streaming.

### Option A: MuJoCo Sim2Sim
1. Start [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco) configured for your robot (e.g. `domain_id: 0`, `robot: go2`):
   ```bash
   cd /path/to/unitree_mujoco/simulate/build
   ./unitree_mujoco
   ```
2. Launch the web portal (`./web_portal.sh [robot] [network_interface]`, defaults to `go2 eth0`):
   ```bash
   cd unitree_rl_lab_working_repo
   ./web_portal.sh go2 eth0        # or: ./web_portal.sh g1_29dof lo
   ```
3. Open **http://localhost:8889/index.html?robot=go2** (or switch robots in the top dropdown).

### Option B: Physical Robot (Sim2Real — Tested on Go2 Only)
1. Connect your PC to the robot network and identify the interface name with `ip addr` (e.g. `eth0`).
2. Keep the physical Unitree remote controller within reach as your hardware E-stop.
3. Launch the real-robot portal (for Go2, automatically releases/restores built-in sport mode via `MotionSwitcherClient`):
   ```bash
   cd unitree_rl_lab_working_repo
   ./web_portal_new.sh go2 eth0
   ```
4. Open **http://localhost:8889/index.html?robot=go2** in your browser.

---

## License & Attribution

Licensed under the **Apache License 2.0** — see [LICENCE](LICENCE) for details.

This repository is derived from [unitreerobotics/unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab) (Copyright Unitree Robotics Co., Ltd., Apache-2.0), with modifications for Go2 web control, safety crouch states, and 3D Digital Twin telemetry. Third-party licenses (Isaac Lab BSD-3-Clause, ONNX Runtime MIT) are retained in `doc/licenses/`.
