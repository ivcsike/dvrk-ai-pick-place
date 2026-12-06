# dVRK pick & place with three AI layers (ROS 2)

**English** | [Magyar](README.hu.md)

A ROS 2 (Jazzy) project for the **da Vinci Research Kit (dVRK)** surgical robot simulator: an interactive RViz object that the robot's instrument (PSM) can grasp, carry and release. On top of a classical, hand-written pick & place pipeline, the robot gets three AI components, each at a different level of the stack:

| | AI component | What it replaces | Method | Result |
|---|---|---|---|---|
| **1** | **Learned grasp detector** *(perception)* | a hand-tuned 8 mm sphere rule | MLP classifier (scikit-learn), runs in numpy | **98.1%** vs 79.1% accuracy (theoretical max: 98.2%) |
| **2** | **Natural-language control** *(interface)* | clicking through a menu | local LLM (Qwen 3.5 9B via Ollama) + tool calling + validation layer | Hungarian commands → validated robot actions, fully offline |
| **3** | **RL pilot** *(control)* | a hand-written 9-phase motion script | PPO (stable-baselines3), runs in numpy | **100%** success on 200 unseen scenes, ~30% fewer steps than a scripted expert |

The three parts build on each other: the RL agent is trained in a simulation where **the learned grasp detector decides** whether a grasp succeeded, and the LLM can **launch the RL pilot** on request ("move the sphere with the RL pilot").

---

## 1. Learned grasp detector

The simulator has no physics, so "is the object grasped?" has to be decided by code. The original rule says *"grasped if the object is within 8 mm of the tool tip when the jaws close"*. Real jaws do not grasp in a sphere, though. They are tolerant in the opening direction, strict across the jaw width, and closing *above* an object grasps nothing.

A small neural network learns this from **60,000 simulated grasp attempts** with noisy position measurements (0.5 mm std). The labels come from a jaw-geometry model that the running system never sees, standing in for the real outcome of an experiment.

| 15,000 unseen test attempts | accuracy | false grasps | missed grasps |
|---|---|---|---|
| hand-written rule (8 mm sphere) | 79.1% | 22.3% | 0.3% |
| **learned model (MLP 32-32)** | **98.1%** | **0.8%** | 18.4% |
| theoretical max (exact geometry on noisy data) | 98.2% | 1.0% | 14.0% |

![Decision boundary of the learned model vs. reality and the rule](dvrk_interactive_marker/models/grasp_model.png)
*Green: learned model (shade = probability). Dashed black: reality. Red: the hand-written rule.*

**Demo:** with `pick_offset: [0, 0, 0.006]` the robot closes its jaws 6 mm *above* the sphere. In rule mode the sphere is "grasped" and carried away, which is wrong. In learned mode it correctly stays where it is. The mode can be switched from the RViz menu at runtime.

Details (in Hungarian): [docs/AI_MEGFOGAS.md](docs/AI_MEGFOGAS.md)

## 2. Natural-language control with a local LLM

```
   you> switch to learned mode, then move the sphere to the target
 robot> Switched to learned mode and placed the sphere on the target.
   you> move the target 1 metre to the right
 robot> I can't do that: the point is outside the workspace.
```
*(The system prompt and the tested commands are Hungarian; the model understands both languages.)*

- **Tool calling:** the LLM does not produce free text about what it would do. It returns structured calls to 8 tools (`pick_and_place`, `rl_pick_and_place`, `move_target(x_mm, y_mm)`, `set_grasp_mode`, `release`, `cancel`, `reset_object`, `get_status`).
- **Validation layer:** every call passes `validate_call()` before it reaches the robot: the tool must exist, the argument types must be correct, and coordinates must lie inside the workspace. Rejected calls are reported back to the LLM, so it can explain the problem to the user.
- **Agent loop:** tool results are fed back to the model (max. 5 rounds), so multi-step and relative commands work ("move the target 2 cm to the left, then run it again").
- **Fully local:** Qwen 3.5 9B (Q4, 5.6 GB) runs on an AMD RX 9070 XT through Ollama. No cloud, no API key.

Details (in Hungarian): [docs/AI_LLM_VEZERLES.md](docs/AI_LLM_VEZERLES.md)

## 3. RL pilot: the robot learns pick & place by itself

The classical pipeline follows 9 hand-written phases (open, approach, descend, close, lift…). The RL pilot gets **no phases at all**. A neural network looks at the scene 20 times per second and decides how to move and whether to open or close the jaws, using only a reward signal.

- **Observation (11 numbers):** tool tip position, jaw angle, object relative to the tip, goal relative to the object, grasped flag.
- **Action (4 numbers):** dx, dy, dz (max. 2 mm per step) and jaw open/close.
- **Reward:** potential-based shaping for progress (tip → object, object → goal), +2 for the first grasp, −1 for releasing away from the goal, +10 for success, −0.01 per step.
- **Training:** PPO, 8 parallel environments, 2M steps, **12.5 minutes on a Ryzen 7 9800X3D**.

![RL learning curve](docs/rl_learning_curve.png)

The typical RL pattern is clearly visible: nothing happens until the first successful grasps occur by chance (~500k steps), then the policy improves within 100k steps. The saved policy solved **200/200** new random scenes in an average of **68 steps**, compared with 96 steps for a scripted expert under the same speed limit.

Before training, two sanity checks were run: a scripted expert solves the task in 100/100 episodes (the task is solvable), and a network of the same size trained to imitate the expert reaches 100% (the 11-number observation is sufficient).

Details (in Hungarian): [docs/AI_RL.md](docs/AI_RL.md)

---

## Architecture

```mermaid
flowchart LR
    subgraph User
        RViz[RViz<br/>interactive markers + menu]
        Chat[nl_chat<br/>terminal]
    end
    subgraph AI
        NL[nl_command_node<br/>LLM agent + validation]
        RL[rl_pilot<br/>PPO policy, 20 Hz]
        Ollama[(Ollama<br/>Qwen 3.5 9B, GPU)]
    end
    MS[marker_server<br/>object, grasp state machine<br/>rule / learned MLP]
    PP[psm_pick_place<br/>action server, 9 phases]
    PSM[dVRK simulator<br/>or fake_psm]

    RViz <--> MS
    Chat -- /nl_command --> NL
    NL <--> Ollama
    NL -- services --> MS
    NL -- /rl_pilot/run --> RL
    MS -- /pick_place action --> PP
    MS -- /rl_pilot/run --> RL
    PP -- servo_cp / jaw --> PSM
    RL -- servo_cp / jaw --> PSM
    PSM -- measured_cp / jaw --> MS & PP & RL
```

Design choices that run through all three parts:

- **ROS-independent cores.** `grasp_logic`, `sim_core`, `llm_tools` and `rl_env` contain no ROS code, so they can be unit-tested and used for fast training. The ROS nodes are thin wrappers around them.
- **One simulation for everything.** The ROS `fake_psm` node, the tests, the grasp-data generator and the RL environment all use the same `sim_core`, so training and runtime behave identically.
- **No heavy dependencies at runtime.** Both trained networks are exported to `.npz` and executed with a few lines of numpy. The ROS nodes need neither scikit-learn nor PyTorch.

## Quick start

**Requirements:** Ubuntu 24.04 (native or WSL2), ROS 2 Jazzy. Optional: the dVRK simulator, Ollama (for part 2), PyTorch (only for retraining part 3).

```bash
sudo apt install -y ros-jazzy-desktop ros-dev-tools python3-sklearn python3-matplotlib python3-pytest
mkdir -p ~/ros2_ws/src && cd ~/ros2_ws/src
git clone https://github.com/ivcsike/dvrk-ai-pick-place.git dvrk_marker_project
cd ~/ros2_ws && colcon build --symlink-install && source install/setup.bash

# run without the dVRK (built-in fake PSM); add llm:=true for natural-language control
ros2 launch dvrk_interactive_marker dvrk_marker.launch.py sim:=fake
```

In RViz, right-click the green sphere:

| Menu item | What happens |
|---|---|
| *Felvesz es lerak a celra* | classical pick & place (9 phases) |
| *AI pilota: felvesz es lerak (RL)* | the RL pilot does the same task |
| *Megfogas mod valtasa (szabaly / tanult)* | switch grasp detection: rule ↔ learned MLP |
| *Megszakitas / Elengedes / Visszaallitas* | cancel / release / reset |

**Natural-language control:** install [Ollama](https://ollama.com), run `ollama pull qwen3.5:9b`, start the launch file with `llm:=true`, then in a second terminal run `ros2 run dvrk_interactive_marker nl_chat`. On WSL2, set `networkingMode=mirrored` in `%USERPROFILE%\.wslconfig` so that `localhost:11434` reaches Ollama running on Windows.

**With the real dVRK simulator:** `sim:=dvrk`, then press HOME on the dVRK console.

**Retraining:**
```bash
python3 -m dvrk_interactive_marker.train_grasp_model      # ~30 s, scikit-learn
python3 -m dvrk_interactive_marker.train_rl               # ~12 min, needs torch + gymnasium + stable-baselines3
```

**Tests** (no ROS needed): `cd dvrk_interactive_marker && python3 -m pytest test/ -v` runs 49 tests. They cover the trajectories, the grasp state machine, the learned model, the LLM agent (with a scripted fake LLM and a fake HTTP server), the RL environment and the trained policy.

## Repository layout

```
dvrk_marker_interfaces/          custom action: PickPlace.action
dvrk_interactive_marker/
├── dvrk_interactive_marker/
│   ├── marker_server.py         NODE  interactive markers, grasp simulation, menu, services
│   ├── psm_pick_place.py        NODE  PickPlace action server (classical 9-phase motion)
│   ├── fake_psm.py              NODE  lightweight PSM simulator
│   ├── nl_command_node.py       NODE  natural-language control (LLM)
│   ├── nl_chat.py               NODE  terminal chat
│   ├── rl_pilot.py              NODE  RL policy at 20 Hz (~/run service)
│   ├── grasp_logic.py           grasp state machine (rule or learned)
│   ├── sim_core.py              shared ROS-free simulation
│   ├── grasp_oracle.py          jaw geometry for labelling training data
│   ├── train_grasp_model.py     MLP training + evaluation + plot
│   ├── learned_grasp.py         MLP inference in numpy
│   ├── llm_tools.py             tool schema, validation layer, Ollama client, agent loop
│   ├── rl_env.py                RL task: observation, action, reward
│   ├── train_rl.py              PPO training + export
│   └── rl_policy.py             policy inference in numpy
├── models/                      grasp_model.npz, rl_policy.npz (trained weights)
├── launch/  config/  rviz/
└── test/                        49 pytest tests
docs/                            detailed write-ups (Hungarian)
```

## ROS interfaces

| Name | Type | From → to |
|---|---|---|
| `/PSM1/measured_cp`, `/PSM1/jaw/measured_js` | topic | dVRK / fake → all |
| `/PSM1/servo_cp`, `/PSM1/jaw/servo_jp` | topic | psm_pick_place, rl_pilot → dVRK / fake |
| `/pick_place` | action `PickPlace` | marker_server → psm_pick_place |
| `/dvrk_marker_server/{pick_place, cancel, release, reset}` | service `Trigger` | anyone (LLM) → marker_server |
| `/dvrk_marker_server/set_grasp_mode` | service `SetBool` | anyone → marker_server |
| `/dvrk_marker_server/status` | topic `String` (JSON) | marker_server → LLM, rl_pilot |
| `/dvrk_marker_server/object_pose`, `object_state` | topic | marker_server → anyone |
| `/rl_pilot/run` | service `Trigger` | marker_server, LLM → rl_pilot |
| `/nl_command` → `/nl_command/reply` | topic `String` | nl_chat ↔ nl_command_node |

All parameters live in `config/params.yaml`.

## Limitations

- **Simulation only.** There is no contact physics: grasping is decided by code, and the "ground truth" for the grasp detector is a simplified jaw-geometry model.
- **Fixed tool orientation.** The grasp model works in the base frame. With a rotating instrument the relative vector would first need to be transformed into the tool frame.
- **The RL pilot takes the shortest path.** Apart from the tray floor nothing can be collided with, so it approaches diagonally. On real hardware, obstacles and approach direction would have to be part of the reward.
- **LLM latency.** The first command takes ~10 s while the model loads; afterwards a few seconds per decision.

## How this project was built

This project was developed with substantial help from **Claude** (Anthropic's AI assistant), which wrote most of the code. I chose the direction and the AI features, set up and ran everything on my own machines (WSL2, ROS 2, Ollama on the GPU, RL training), and tested the system end to end. The `docs/` folder explains every part in detail.

## License

MIT
