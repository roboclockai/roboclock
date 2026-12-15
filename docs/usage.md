# RoboClock usage guide

- [Installation](#installation)
- [Command line](#command-line)
- [Running policies and evaluation](#running-policies-and-evaluation)
- [Time model](#time-model)
- [Results and scoring](#results-and-scoring)
- [Bundled policies](#bundled-policies)
- [Robot rig](#robot-rig)
- [Collecting demonstrations](#collecting-demonstrations)
- [Tests](#tests)

## Installation

RoboClock needs Linux (GLIBC 2.35 or newer), an NVIDIA RTX GPU with a working Vulkan driver,
and Isaac Sim:

| Isaac Sim | Python | Environments |
| :-- | :-- | :-- |
| 5.1.0 | 3.11 | `lab`, `hospital`, `household` |
| 6.0.1 | 3.12 | all five (`industry` and `sports` need it: their robot assets use the Isaac Sim 6 layout) |

```bash
git clone https://github.com/roboclockai/roboclock.git && cd roboclock

# Isaac Sim 5.1
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# or Isaac Sim 6.0.1
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e '.[sim6]' --extra-index-url https://pypi.nvidia.com

export OMNI_KIT_ACCEPT_EULA=YES
```

With a standalone Isaac Sim install, use its interpreter instead:
`/path/to/isaac-sim/python.sh -m pip install -e .`, then `/path/to/isaac-sim/python.sh -m roboclock ...`.

On a minimal Ubuntu image, install the graphics libraries with
`apt-get install libglu1-mesa libxt6 libvulkan1 vulkan-tools`. In a container, enable the
`graphics` capability of the NVIDIA Container Toolkit.

Then download the assets as described in the [README](../README.md#-quick-start) and run
`roboclock doctor --env <domain>`, which reports the Python and Isaac Sim versions, the GPU,
the graphics libraries, and whether the configuration and tasks load.

Listing tasks, planning episodes, summarizing results, and the tests need no simulator:
`pip install -e '.[dev]'` is enough for those.

## Command line

Every command takes `--env lab|hospital|household|industry|sports` (default `lab`).

| Command | Purpose |
| :-- | :-- |
| `roboclock envs` | List the environments. |
| `roboclock tasks` | List an environment's tasks. |
| `roboclock doctor` | Check the runtime and the configuration. |
| `roboclock plan` | Print the episode plan (tasks × difficulties × seeds) with each sampled episode. |
| `roboclock smoke` | Reset one task and step it for `--steps` control steps. |
| `roboclock render` | Write one rendered frame of a task (`--usd` also exports the stage). |
| `roboclock eval` | Run a policy over a plan and write the results. |
| `roboclock summarize` | Aggregate one or more `episodes.jsonl` files. |

`plan`, `smoke`, `render` and `eval` select episodes with `--task A1,B2|all`,
`--difficulty easy,medium,hard|all`, `--seeds N` and `--seed-start S`. `--gui` opens the Isaac Sim
window, `--depth` adds depth images to the observation, and `--config PATH` loads another
configuration file.

## Running policies and evaluation

```bash
# scripted oracle (uses privileged state; it is a feasibility check, not a baseline)
roboclock eval --env lab --policy oracle --oracle --task A1 --difficulty easy --seeds 1

# your policy on every task and difficulty, 10 seeds each
roboclock eval --env lab --policy my_policy:Policy --task all --difficulty all --seeds 10 \
  --output results/lab/my_policy
```

`--policy` is `hold` (keep the start posture), `oracle` (with `--oracle`), or `module:factory`.
The factory is called without arguments and returns an object with two methods:

```python
class Policy:
    def reset(self, observation):
        ...

    def act(self, observation):
        return observation["joint_positions"].copy()   # 16 joint targets
```

A policy never receives simulator, event or scoring state. The observation holds:

| Key | Content |
| :-- | :-- |
| `rgb`, `left_wrist_rgb`, `right_wrist_rgb` | Head and wrist camera images, 480×640×3 `uint8`. |
| `depth`, `left_wrist_depth`, `right_wrist_depth` | Depth in metres, `float32`; only with `--depth`. |
| `joint_positions` | 16 values: left arm, then right arm; per arm 6 joints (rad) and 2 fingers (m). |
| `ee_pose` | 14 values: per arm the world position and `wxyz` quaternion of the point between the jaws. |
| `gripper_width` | 2 values (m). |
| `instruction` | The task text, including its time limits. |
| `sim_time` | Elapsed simulation time (s). |

The action has the layout of `joint_positions`. "Left" is the arm on the rig's +y side, the
one `left_wrist_rgb` rides on. Camera images are rendered when the policy first reads them, so
a policy that skips observations does not pay for their rendering.

Physics runs at 250 Hz and one environment step is one 50 Hz control period. A policy runs at
50 Hz by default; with `--policy-hz 25` each action spans two steps and the joint targets are
ramped linearly between actions.

## Time model

All timing is simulation time, and simulation time keeps advancing while the policy computes.
For each model query the evaluator

1. gives the policy the observation taken at time `t`,
2. measures the inference latency `L` of `act()`,
3. advances the simulation by `L + δ` under the previous joint targets (`δ` is `--control-delay`),
4. applies the action that was computed from the observation at `t`.

| Option | Effect |
| :-- | :-- |
| `--inference-latency measured` | Default. `L` passes in simulation; this gives LTSR. |
| `--inference-latency zero` | The simulation pauses during inference; this gives TSR. `L` is still recorded. |
| `--inference-latency ideal` | `L` is the query's output tokens at the model's fastest surveyed decode speed (`--model-speeds`, default `src/roboclock/evaluation/model_speeds.yaml`). |
| `--control-delay δ [δ ...]` | Fixed delay per model query; one run of the plan per value. The paper's latency-aligned results use one control step, `0.02`. |
| `--time-model streaming` | Alternative to the default: the robot keeps executing the previous actions while the policy computes. |

A policy can refine what is charged through optional attributes:

- `last_inference_latency` (s): the model's own compute time, e.g. as reported by a remote
  server, used instead of the wall time of `act()`.
- `queried = False` on a cycle answered from an action chunk the policy already holds; such a
  cycle is charged nothing.
- `inference_model` and `last_output_tokens`: needed for `--inference-latency ideal`.

`hold` and `oracle` are never charged.

## Results and scoring

`roboclock eval` writes to `--output` (default `results/<env>/<run id>/`) and never overwrites
an existing run:

| File | Content |
| :-- | :-- |
| `manifest.json` | Configuration, policy, time model, and the episode plan. |
| `episodes.jsonl` | One row per episode: outcome flags, metrics, per-query latencies, event log. |
| `summary.json` | Aggregates overall and per task, difficulty, control delay, and category. |

Each row has three outcome flags:

- `task_success`: the physical goal was reached (PSR).
- `temporal_success`: every temporal constraint was met. A violation is latched: the episode
  continues, but the flag stays false.
- `joint_success`: both. Its rate is TSR with `--inference-latency zero` and LTSR with `measured`.

Throughput tasks always run for their full time budget. Each row also carries a stage score
`score` from 0 to 100 (intermediate stages below 80, physical success 80, joint success 100);
`python -m roboclock.evaluation.score DIR...` rescores existing runs.

```bash
roboclock summarize results/lab/my_policy/episodes.jsonl results/hospital/my_policy/episodes.jsonl
```

## Bundled policies

Each policy is configured through environment variables, which are documented in the docstring
of its module.

**XPolicyLab policies.** `roboclock.envs.lab.policies.xpolicylab:make` is a websocket client
for an [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab) policy server and works in every
environment. It sends RoboDojo's `arx_x5` observation layout and resamples the 25 Hz action
chunks onto the control clock. The server reports its inference time, which is what the time
model charges.

```bash
bash scripts/xpolicylab/setup_pi05_server.sh        # once, on the policy machine
bash scripts/xpolicylab/serve_pi05.sh                # serves on port 6000

XPOLICYLAB_URL=ws://<policy host>:6000 \
roboclock eval --env lab --policy roboclock.envs.lab.policies.xpolicylab:make --task A1
```

[`scripts/xpolicylab/`](../scripts/xpolicylab/) has a launch script per model (π0.5, X-VLA,
WALL-OSS, InternW0, OpenWAM, …); the models that need their own client have one next to
`xpolicylab.py`. `probe_policy.py` and `stub_policy_server.py` check the connection without a
simulator or a checkpoint, and [`scripts/xpolicylab/sweep/`](../scripts/xpolicylab/sweep/) runs a
model over all tasks on a multi-GPU node. The fine-tuning inputs of the paper's fine-tuned
models are in [`scripts/train45/`](../scripts/train45/).

**Vision-language agents.** Three agents drive the arms from any OpenAI-compatible chat
endpoint (`VISION_LLM_URL`, `VISION_LLM_MODEL`, `VISION_LLM_API_KEY`):

| Policy | Interface |
| :-- | :-- |
| `roboclock.policies.vision_llm_primitives:make` | Tool calls for manipulation primitives (move, grasp, place, press, turn, wait, …) with pixel or world targets; run with `--depth`. This is the tool-augmented interface of the paper. |
| `roboclock.policies.vision_llm_move_eef:make` | A single `move_eef` tool with absolute end-effector targets. |
| `roboclock.policies.vision_llm:make` | Free-form waypoints for the two tool points; run with `--depth`. |

```bash
VISION_LLM_URL=https://<host>/v1 VISION_LLM_MODEL=<model> VISION_LLM_API_KEY=<key> VISION_LLM_DIALECT=openai \
roboclock eval --env household --policy roboclock.policies.vision_llm_primitives:make --depth --task A1
```

`scripts/xpolicylab/serve_qwen.sh` serves an open-weight model with vLLM, and
`scripts/xpolicylab/serve_sam3.py` serves the optional SAM3 grasp refinement.

**Browser teleoperation.** `roboclock.policies.teleop:make` lets a person drive the arms with
the keyboard from a web page (`TELEOP_PORT`, default page at `http://<host>:<port>/`). It is an
ordinary policy, so episodes are scored like any other; run it with `--inference-latency zero`.
The page lists the keys.

**Game** opens with both arms side by side. Each panel controls its own arm independently.
While one moves, you can start the other. For a shared start, enable **Pair**, choose one
action in each panel, then press **Run both**. A new choice replaces that side's pending action.
For two different targets, click the first pixel and **Move here** in one panel, then repeat
for the other arm. Each panel remembers the pixel and height at the time you stage the action.
If the episode is waiting, press **Start** to begin. **Stop** cancels one side and **Stop both**
cancels both. Turn **Pair** off to resume immediate controls. The keyboard still follows the
arm selected with 1, 2 or 3 and keyboard motion pauses during Game moves.

Use X, Y or Z to move by the chosen step
along a world axis. Click the head or either wrist image to mark a pixel, set **Above** and press **Move here**
on either arm to position the tool with its current orientation. The three views stay fixed.
The target uses depth and camera pose from the clicked frame. It stays at that world position
even if the wrist or object moves. Click again to update it. For a relative rotation, pick Roll (X),
Pitch (Y) or Yaw (Z), drag the dial or select a signed preset, then press **Rotate**.
Arrow keys adjust the focused dial by one degree. Rotation uses the current tool point
and leaves the gripper unchanged even when a pixel is marked. Use **Open** and **Close**
to operate the fingers. **Stop** interrupts an active move. These controls reuse the motion
controller and its logged calls. Switching modes changes the controls on screen.

**Primitive** has a button for each manipulation primitive of `vision_llm_primitives` (move,
grasp, place, press, push, pull, turn, move by, home, wait, stop), so a person or a GUI agent
can act through primitives instead of keys: click any camera image to set the target point, pick
the arm and the options, and click the primitive. The call runs through the same checks and
closed-loop skills as a model's tool call, and its result is shown on the page and written to
`TELEOP_LOG`. Pixel targets need `--depth`:

```bash
TELEOP_PORT=8765 roboclock eval --env lab --policy roboclock.policies.teleop:make \
  --task A1 --difficulty easy --seeds 1 --inference-latency zero --depth
```

### Interactive task picker

Start one persistent browser session from the project root in an Isaac Sim environment.

```bash
TELEOP_PORT=8766 ROBOCLOCK_CPU_THREADS=8 python -m roboclock.policies.teleop \
  --domain lab --task A1 --difficulty easy --seed 0
```

Use **Change task** above the instruction before starting or after finishing an attempt.
Select the domain, task, difficulty and seed, then select **Load task**. The same tab
remains connected while the scene loads. If loading fails, select another task or retry.
During an attempt, **Give up** ends the attempt and resets it before another task can load.

**Hint image** opens the reference for the current task. The selector previews the
proposed task separately. Images are local copies of the 60 thumbnails from the
[RoboClock task gallery](https://roboclockai.github.io/tasks.html), keyed by domain
and task ID. They may show a different seed or difficulty. The simulation continues
while a hint is open. Follow the live instruction for quantities and timing.

The picker uses depth for all three cameras and the lightweight preview in all five domains.
Switching domains automatically applies the same preview profile. Household writes poses to USD so that the next
domain can verify its camera mounts. Interactive evaluations go under `results/teleop/`.
Fixed `roboclock eval` plans keep their original task order and hide the picker.

### Automatic browser recording

When the header shows **Auto REC**, click **Start** or press Enter to record this
attempt. The initiating tab renders the dashboard to WebM, including the three
cameras, controls, target and feedback. Keep the tab in the foreground until **Saved**
appears. No audio, other tabs, desktop or browser dialogs are captured. Browser
support for canvas capture and WebM/VP8 MediaRecorder is required.

Each start creates a unique subdirectory in `web_result/` relative to the server
working directory. Set `TELEOP_WEB_RESULT` to change the root. The directory contains
`page.webm`, `actions.jsonl` (commands, click positions, key states, joint targets,
tool poses and primitive results) and `result.json` (outcome and available scores).
**Give up** saves the attempt as `gave_up`. A new recording starts only on the next
**Start**. A disconnected tab can leave a `page.partial.webm` file. Refreshing during
an attempt interrupts video recording. The server keeps logging the simulation.
Videos are limited to 1 GiB per attempt. Raw API clients do not initiate page capture.

### Interactive preview for all domains

For a lighter preview, add `--teleop-realtime` to the teleop command for any built-in domain.

```bash
ROBOCLOCK_CPU_THREADS=8 TELEOP_PORT=8766 roboclock eval --env lab \
  --policy roboclock.policies.teleop:make --teleop-realtime --task A1 \
  --difficulty easy --seeds 1 --inference-latency zero --depth
```

The preview preserves each task’s physics and control rates. It renders the head at 640×480
and each wrist at 320×240. With `--depth`, each camera produces depth at its own resolution. PhysX writes
poses to USD before each camera sample instead of on every tick. Reflections, indirect
diffuse lighting, ambient occlusion and anti-aliasing are disabled. These changes affect
observations, so keep preview results separate from benchmark runs.

The header shows achieved simulation speed. At 1× the camera target defaults to 5 fps.
Use the Camera menu to select 1, 2, 5 or 10 fps while running, or set the initial rate
with `TELEOP_FPS`. Lower the camera rate if the clock falls behind. Actual speed depends
on the task and machine load. Omit the preview flag for the original camera and timing defaults.

## Robot rig

Every task uses the same rig, which follows [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo):
two ARX X5 arms side by side, 0.60 m apart, a head camera 0.54 m above and 0.04 m ahead of
their midpoint, pitched 60° down, and one camera on each wrist. Tasks only place the rig in
their scene. The values, the camera intrinsics, and their sources are in
[`src/roboclock/envs/robodojo_rig.py`](../src/roboclock/envs/robodojo_rig.py).

## Collecting demonstrations

[`scripts/collect/`](../scripts/collect/) records oracle demonstrations as RoboDojo v1.0
`arx_x5` HDF5 episodes (25 Hz, three cameras, joint states, end-effector poses):

```bash
python scripts/collect/record_demo.py --root $DEMOS_DIR/run --env lab --task A1 --difficulty easy --seed 0
python scripts/collect/campaign.py --root $DEMOS_DIR/run --envs lab,hospital --gpus 0,1   # all tasks, resumable
```

`splits.py` defines the seed split: demonstrations use seeds 0–99 per task (100–199 are spares
for failed rollouts), and seeds 1000–1099 are held out for testing.

## Tests

```bash
pip install -e '.[dev]'
python -m pytest -q
```

The tests are simulator-free but read asset metadata, so download the assets first.
