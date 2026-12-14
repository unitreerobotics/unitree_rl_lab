# Unitree RL Lab — Go2 RL & Web 3D Digital Twin

[![IsaacSim](https://img.shields.io/badge/IsaacSim-5.1.0-blue.svg)](https://docs.omniverse.nvidia.com/isaacsim/latest/overview.html)
[![Isaac Lab](https://img.shields.io/badge/IsaacLab-2.3.0-blue.svg)](https://isaac-sim.github.io/IsaacLab)
[![License](https://img.shields.io/badge/License-Apache--2.0-yellow.svg)](LICENCE)

Reinforcement learning training, MuJoCo Sim2Sim verification, and Sim2Real deployment for Unitree robots (**Go2**, **H1**, **G1-29dof**), extended with a **browser-based Go2 Web Control Portal** and live **Three.js 3D Digital Twin** (`index.html`).

---

## Features

- **Isaac Lab RL Training & Export:** Train velocity/locomotion policies with RSL-RL PPO and export TorchScript / ONNX checkpoints.
- **C++ Deployment Controller (`deploy/robots/go2`):**
  - `go2_ctrl` (`main.cpp`) — WebSocket + FSM controller with real-time 3D Digital Twin telemetry (for **MuJoCo Sim2Sim**).
  - `go2_ctrl_new` (`main_new.cpp`) — Adds automatic `MotionSwitcherClient` release/restore for **physical Unitree Go2** hardware.
  - Includes safe crouch/stand FSM states (`State_Crouch.h`, `State_FixStand.h`, `State_RLBase.h`).
- **Browser Web Portal & 3D Digital Twin (`index.html`):** Connect/disconnect, start/stop RL walking policy, E-stop, live activity logs, English/Japanese UI toggle, and live Three.js URDF visualization (`go2_description/`).

---

## 1. Training Setup (Isaac Lab)

### Prerequisites
- [Isaac Lab](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html) installed in a conda environment (e.g. `env_isaaclab`).
- [Git LFS](https://git-lfs.com/) installed (`sudo apt install git-lfs && git lfs install`) — required to download the 3D mesh assets (`go2_description/dae/*.dae`) for the Digital Twin.

### Clone & Install
```bash
git lfs install
git clone https://github.com/sallu-786/unitree_rl_lab_working_repo.git
cd unitree_rl_lab_working_repo
git lfs pull   # ensure large 3D mesh / media assets are downloaded

conda activate env_isaaclab
./unitree_rl_lab.sh -i
```

### Download Robot Models (USD or URDF)
Clone the Unitree model repo inside this repository (or set `UNITREE_MODEL_DIR` / `UNITREE_ROS_DIR`):

```bash
# Option A: USD models (default)
git clone https://huggingface.co/datasets/unitreerobotics/unitree_model

# Option B: URDF models (Isaac Sim >= 5.0)
git clone https://github.com/unitreerobotics/unitree_ros.git
```

By default, `source/unitree_rl_lab/unitree_rl_lab/assets/robots/unitree.py` resolves `./unitree_model/` and `./unitree_ros` relative to the repo root, or you can override them via environment variables:
```bash
export UNITREE_MODEL_DIR=/path/to/unitree_model/
export UNITREE_ROS_DIR=/path/to/unitree_ros
```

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

### Build the Go2 Controllers
```bash
cd deploy/robots/go2
mkdir -p build && cd build
cmake .. && make -j
```
This builds both `go2_ctrl` (Sim2Sim) and `go2_ctrl_new` (real Go2 with automatic `MotionSwitcherClient` handling).

---

## 3. Running the Go2 Web Control Portal

### Option A: MuJoCo Sim2Sim
1. Start [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco) configured for Go2 (`domain_id: 0`, `robot: go2`):
   ```bash
   cd /path/to/unitree_mujoco/simulate/build
   ./unitree_mujoco
   ```
2. Launch the web portal (pass your loopback or active network interface, e.g. `lo` or `eth0`):
   ```bash
   cd unitree_rl_lab_working_repo
   ./web_portal.sh eth0
   ```
3. Open **http://localhost:8889/index.html** in your browser.

### Option B: Physical Unitree Go2 (Sim2Real)
1. Connect your PC to the Go2 network and identify the interface name with `ip addr` (e.g. `eth0`).
2. Keep the physical Unitree remote controller within reach as your hardware E-stop.
3. Launch the real-robot portal (automatically releases/restores built-in sport mode via `MotionSwitcherClient`):
   ```bash
   cd unitree_rl_lab_working_repo
   ./web_portal_new.sh eth0
   ```
4. Open **http://localhost:8889/index.html** in your browser.

---

## License & Attribution

Licensed under the **Apache License 2.0** — see [LICENCE](LICENCE) for details.

This repository is derived from [unitreerobotics/unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab) (Copyright Unitree Robotics Co., Ltd., Apache-2.0), with modifications for Go2 web control, safety crouch states, and 3D Digital Twin telemetry. Third-party licenses (Isaac Lab BSD-3-Clause, ONNX Runtime MIT) are retained in `doc/licenses/`.
