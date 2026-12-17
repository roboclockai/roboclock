# RoboClock usage guide

- [Installation](#installation)
- [Launch and view the simulation](#launch-and-view-the-simulation)
- [Command line](#command-line)
- [Running policies and evaluation](#running-policies-and-evaluation)
- [Time model](#time-model)
- [Results and scoring](#results-and-scoring)
- [Bundled policies](#bundled-policies)
- [Browser controls](#browser-controls)
- [Interactive task picker](#interactive-task-picker)
- [Targeting, grasping and retrying actions](#targeting-grasping-and-retrying-actions)
- [Automatic browser recording](#automatic-browser-recording)
- [Robot rig](#robot-rig)
- [Collecting demonstrations](#collecting-demonstrations)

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

Listing tasks, planning episodes and summarizing results need no simulator.
`pip install -e '.[dev]'` is enough for those.

## Launch and view the simulation

For live head and wrist views, start a browser session on the GPU machine. Isaac Sim
runs headless, so you can use a laptop to view and control a remote simulation.
To watch a policy run on a desktop, use the [Isaac Sim window](#watch-a-policy-run-in-isaac-sim).
For a quick scene check, [save one frame](#save-a-camera-frame).

### Start the browser session

Complete [installation](#installation) and [download the rendering assets](../README.md#-quick-start).
Use Isaac Sim 6.0.1 for access to all 60 tasks. From the repository root, activate
the Python environment you installed RoboClock in and run the following on the GPU host.

```bash
roboclock doctor --env lab
python -m pip install aiohttp  # only if missing from this environment
ROBOCLOCK_CPU_THREADS=8 python -m roboclock.policies.teleop \
  --domain lab --task A1 --difficulty easy --seed 0
```

Keep this terminal running. One process starts the web server, loads Lab A1 and
renders all three cameras with the lightweight real-time settings. The first scene
can take time to load. To change the port, set `export TELEOP_PORT=8785` before
launch and use that port in the instructions below.

### Open the browser page

| Where the browser runs | How to connect |
| --- | --- |
| On the GPU machine | Open [http://127.0.0.1:8784/](http://127.0.0.1:8784/). |
| In a workspace with a port proxy | Open `/proxy/8784/` on the workspace host. Keep the trailing slash and enable WebSocket forwarding. |
| On a separate computer with SSH access | Run the tunnel command below on that computer, keep it running and open [http://127.0.0.1:8784/](http://127.0.0.1:8784/). |

```bash
ssh -N -L 8784:127.0.0.1:8784 user@sim-host
```

Replace `user@sim-host` with your SSH login and GPU host. The server listens on
all interfaces by default. Restrict access to trusted clients because anyone
who can reach the page can send robot commands.

### Watch and control an attempt

1. Wait for **Ready to start** and the **Head**, **Left wrist** and **Right wrist**
   images. The clock stays paused while you inspect the scene. To load another
   scene, use [Change task](#interactive-task-picker).
2. Click **Start** or press **Enter**. Check that **Sim time** advances. Use
   [Manual or Primitives](#browser-controls) to move the robot. **Status & keys**
   lists keyboard controls.
3. Watch the speed and frame rate in the header. The default target is 1×.
   **Camera → Auto** adapts to the rendering load, up to 10 fps. If the simulation
   is slow, try **2 fps** to spend less time rendering.
4. When **Auto REC** is active, keep the initiating tab in the foreground until
   **Saved** appears. Hover over **Saved** to find the folder on the GPU host and
   [play the recording](#automatic-browser-recording). Press **Ctrl+C** in the
   server terminal when you are done.

If the page stays on **connecting…**, verify the port and WebSocket proxy settings.
If it connects but the cameras stay blank, check the server terminal for asset or
driver errors and rerun `roboclock doctor --env lab` for this example.

### Watch a policy run in Isaac Sim

On a GPU workstation with a graphical desktop, use `--gui` to open the native
Isaac Sim window. This example runs one scripted episode without a model server.

```bash
roboclock eval --env lab --task A1 --difficulty easy --seeds 1 \
  --policy oracle --oracle --gui
```

For a VLA, WAM or Vision LLM, add `--gui` to a [model evaluation command](#real-time-environment-for-model-policies).
Model evaluations run headless by default. The optional `--realtime-env` flag selects
lightweight cameras and targets 1× simulation speed. It does not start a web server.
Omit it for standard benchmark rendering.

### Save a camera frame

On the GPU host, render the initial Lab A1 head-camera view at seed 0.

```bash
roboclock render --env lab --task A1 --difficulty easy --seeds 1 --seed-start 0 \
  --output results/lab/A1.png
```

The command prints the absolute output path and exits. Open `results/lab/A1.png`
in an image viewer, or download it from the GPU host to inspect it locally.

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
`--difficulty easy,medium,hard|all`, `--seeds N` and `--seed-start S`. Use `--config PATH` to load another
configuration file. For `smoke`, `render` and `eval`, `--gui` opens the Isaac Sim window
and `--depth` adds depth images to the observation.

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
50 Hz by default. With `--policy-hz 25`, observation periods are 40 ms long. The block
model ramps targets across two control steps. The concurrent schedule applies
targets on physics ticks and spaces entries of an explicit action chunk 20 ms apart.

## Time model

Both environments use simulation time for scoring. Choose how inference runs in each episode.

| Schedule | When to use it |
| :-- | :-- |
| `concurrent` (model default) | Overlap inference and physics. The robot continues executing scheduled actions until the new targets take effect. |
| `block` | Reproduce the original benchmark. The simulator waits for inference and replays the delay under held targets. |

VLA, WAM, Vision LLM and custom model policies default to `concurrent` with measured
latency. Standard rendering runs without wall-clock pacing. Add `--realtime-env`
for lightweight rendering with 1× pacing. Both use the same inference worker.
For the original schedule, pass `--time-model block`. This remains the default for
`hold`, `oracle` and interactive teleoperation.

In the `block` model, for each query the evaluator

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
| `--workers N` | Run up to N independent episodes in parallel with any time model. Defaults to 1. |

A policy can refine what is charged through optional attributes:

- `last_inference_latency` (s): the model's own compute time, e.g. as reported by a remote
  server, used instead of the wall time of `act()`.
- `queried = False` on a cycle answered from an action chunk the policy already holds; such a
  cycle is charged nothing.
- `inference_model` and `last_output_tokens`: needed for `--inference-latency ideal`.

`hold` and `oracle` are never charged.

### Real-time environment for model policies

Add `--realtime-env` to a VLA, WAM or Vision LLM evaluation in any of the five built-in
domains. With the corresponding model server already configured, run one of these examples.

```bash
# X-VLA
roboclock eval --env lab --task A1 --difficulty easy --seeds 1 \
  --policy roboclock.envs.lab.policies.xvla:make --policy-hz 25 --realtime-env

# OpenWAM
roboclock eval --env lab --task A1 --difficulty easy --seeds 1 \
  --policy roboclock.envs.lab.policies.openwam:make --policy-hz 25 --realtime-env

# Vision LLM with manipulation primitives
roboclock eval --env lab --task A1 --difficulty easy --seeds 1 \
  --policy roboclock.policies.vision_llm_primitives:make --depth --realtime-env
```

The head image is 640×480 and the two wrist images are 320×240 each. Depth matches
each image when enabled. Models request fresh observations on demand. The teleop
browser's frame limit does not apply. The [preview settings](#interactive-preview-for-all-domains)
reduce rendering effects and can simplify scenes, so keep these runs separate from
standard benchmark results.

After reset, the evaluator waits whenever simulation gets ahead of wall time.
Heavy rendering or inference can bring the achieved speed below 1×. Physics and
control rates, scoring in simulation time and the selected latency model stay unchanged.

`manifest.json` and each episode record `realtime_env`. When enabled, episodes include
`episode_wall_time_s`, `rtf` (simulated seconds per wall second) and `render_fps`
(rendered observations per wall second, counting a set of camera views once).
The summary reports `mean_rtf` and `mean_render_fps`.

For sweeps, use a separate `SWEEP_ROOT`. The queue checks the environment setting on resume.

```bash
SWEEP_ROOT="$PWD/results/xvla-realtime" REALTIME_ENV=1 \
  bash scripts/xpolicylab/sweep/start.sh xvla:0,1
```

### Concurrent evaluation

Model inference can overlap physics within each episode by default.
Use `--workers` to run independent episodes in separate processes.
For example, with two XPolicyLab servers already running, this command distributes six
seeds across two simulators.

```bash
XPOLICYLAB_URLS=ws://127.0.0.1:6000,ws://127.0.0.1:6001 \
roboclock eval --env lab --task A1 --difficulty easy --seeds 6 \
  --policy roboclock.envs.lab.policies.xpolicylab:make --workers 2
```

**Within one episode.** `concurrent` reuses one inference thread per episode. The main thread owns physics and
renders images before sending an observation to the worker. Only one query is in flight.
The evaluator waits for it on exit, including after simulator errors. Set a timeout on
remote requests so a hung server cannot block shutdown.

- `act_chunk(obs)` returns a whole chunk. A new chunk replaces older actions from its first
  effective tick. The evaluator copies the targets, so a policy can reuse its output buffer.
  `wants_query(remaining)` and `on_action(query, index)` run on the main thread between calls.
- A step policy with `act(obs)` and `queried` plays one frame per policy period after its
  first target takes effect. A cached frame with `queried=False` incurs no inference or
  control delay and contributes no query, token or latency sample. Implement a side-effect-free
  `will_query(obs)` returning true for known model calls to enable overlap. Uncertain calls
  and cache hits run on the main thread with lazy rendering. A policy such as the Vision
  LLM primitive agent can implement `prepare_action(obs)` to advance a local skill on the
  main thread. It returns the finished action or `None` to resume with `act(obs)` on the
  worker when the next model call is due. Policies without a `queried`
  flag are treated as making a query on every call. Worker code must use only its observation.
- In measured mode, simulation waits for the first query to establish the timing margin.
  For server-reported latency, the simulator subtracts twice the largest observed gap
  between call duration and reported latency from elapsed time. It also caps advance
  during a pending call at the shortest latency reported so far. If a later report
  arrives too late to apply at its intended time, the evaluator counts it in
  `floored_queries`. Check this counter before comparing schedules. `concurrent_sim_time`
  measures simulated seconds advanced under pending calls. The summary includes the
  per-episode averages `mean_floored_queries` and `mean_concurrent_sim_time`.
  Zero latency leaves no time to overlap. Ideal latency permits overlap up to the configured
  time to the first token. Actual speedups depend on rendering, model latency and CPU load.

**Reproducing older runs.** Existing commands using `streaming` still run the serial
reference for `concurrent`. It waits for each result and replays the elapsed time using
the same action schedule. Results keep their original labels for comparison and resume.

**Across episodes.** Each worker owns a simulator and reuses it for its share of the plan.
Workers inherit GPU visibility and need enough GPU memory for separate simulator instances.
For XPolicyLab, supply a distinct endpoint per worker in `XPOLICYLAB_URLS` to isolate server
state. A single worker uses `XPOLICYLAB_URL`. Custom policies can read the zero-based
`ROBOCLOCK_WORKER_INDEX`. Interactive teleoperation uses one worker. The parent merges
completed rows in plan order. If a worker fails, partial files remain under `workers/`.

**Multi-GPU sweeps.** New runs default to `TIME_MODEL=concurrent LATENCY=measured`
with the sweep's measured-mode control delay of 0.02 s. Measured runs use at most one
simulator per local model server, including a vLLM server spanning several GPUs.
Set `LATENCY=zero` for inference-paused scoring. To resume a run using the previous
defaults, set `TIME_MODEL=block LATENCY=zero`. Use separate `SWEEP_ROOT` directories
for different environment, timing, latency and control delay settings.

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

### Browser controls

Follow [Launch and view the simulation](#launch-and-view-the-simulation) to connect.
The head and wrist cameras show the scene as the simulation runs. **Status & keys**
lists the keyboard shortcuts. For a fixed evaluation plan, use
`--policy roboclock.policies.teleop:make --inference-latency zero --depth`.

**Manual** opens with both arms side by side. Each panel controls its own arm independently.
While one moves, you can start the other. For a shared start, enable **Pair**, choose one
action in each panel, then press **Run both**. A new choice replaces that side's pending action.
For two different targets, click the first pixel and **Move here** in one panel, then repeat
for the other arm. Each panel remembers the pixel and height at the time you stage the action.
If the episode is waiting, press **Start** to begin. **Stop** cancels one side and **Stop both**
cancels both. Turn **Pair** off to resume immediate controls. The keyboard still follows the
arm selected with 1, 2 or 3 and keyboard motion pauses during manual moves.

In **Sports A1 (chess)** both panels control WHITE. The task picker selects the right
arm for keyboard and primitive actions when the episode loads. BLACK moves first.
Its scripted controller reads ground-truth poses and contacts on the simulator side
and drives the opposing robot. Wait for BLACK to press its clock and return home.
Use WHITE’s right arm to move the indicated piece, press WHITE’s clock and return
to the starting pose. The clock deadline starts at BLACK’s press.

Each arm has a row of translation modes above its rotation controls.

- **Point** is the default. Click **Move here** to reach the surface at the selected pixel.
- **Plane** keeps the current tool height. Drag or click in a camera view and press **Move XY**.
  The camera ray intersects a horizontal plane at tool height, so the XY destination can differ
  from the surface under the selected pixel. Recheck the preview after lifting the tool.
- **Height** holds XY. Drag the slider or pick a signed preset in millimetres, then press **Move Z**.
  Each press applies the offset again. For example, try +10 mm to check a grip before lifting higher.
- **Wrist** moves along the local axes drawn on the head image. WZ+ advances along the fingers
  and WZ− retracts. The rotation frame is independent of the translation mode.

The step buttons move immediately unless **Pair** is on. Hover over a step to preview it.
In the head image, blue represents the left arm and green the right. The dashed arrows and
XYZ deltas show geometric displacement in world coordinates. Actual motion depends on reach,
contact and clearance. **Gap** is the measured finger opening. Translation speeds are capped
at 6 cm/s for Fine, 25 cm/s for Normal and 40 cm/s for Fast.

In **Point**, use X, Y or Z to move by the chosen step along a world axis. Click a camera image to select a pixel on a visible surface.
Press **Move here** on either arm to target that point while keeping the tool orientation.
**Above** defaults to 0 cm. Choose a larger value to offset the goal along world Z. The three views stay fixed.
The target uses depth and camera pose from the clicked frame. It stays at that world position
even if the wrist or object moves. Click again to update it.

Choose a rotation frame independently for each arm.

- **Wrist** (default) rotates around the tool point using the gripper's local axes at the
  start of the motion. **Spin · Z** turns along the fingers.
- **World** rotates around the tool point using a fixed world axis.
- **Target** uses the world X, Y or Z axis through the clicked 3D point. The tool follows
  an arc and turns with it. Pick a point on the intended axis. The **Above** setting only
  affects **Move here**. In **Pair**, each press of **Rotate** saves that arm's pivot.
  **Clear target** cancels pending target rotations.

Pick an axis and drag the dial or select a signed preset, then press **Rotate**.
Arrow keys adjust the focused dial by one degree. Looking toward the pivot from the
positive end of the axis, positive angles are counterclockwise. All three modes leave
the gripper opening unchanged. Use **Open** and **Close**
to operate the fingers. **Stop** interrupts an active move. These controls reuse the motion
controller and its logged calls. Switching modes changes the controls on screen.

**Primitives** offers Move to, Grasp, Place, Verified Press, Push, Pull, Turn, Move by,
Home, Open, Close, Wait and Stop. Click a camera image to set a target point,
pick the arm and options, and click the primitive. The call runs through the same checks and
closed-loop skills as a model's tool call, and its result is shown on the page and written to
`TELEOP_LOG`. Pixel targets need `--depth`:

```bash
roboclock eval --env lab --policy roboclock.policies.teleop:make \
  --task A1 --difficulty easy --seeds 1 --inference-latency zero --depth
```

For a fixed knob, click its centre once and use **Turn** with the desired angle.
The button keeps the displayed world point even when the wrist covers the original
pixel. Click again if the knob moves. Changing the angle changes the next command.
For a vertical knob use **top** with −90° to turn clockwise from above and +90° to
reverse it. The sign stays under operator control.

If a guarded top Turn stops more than 3 mm above the clicked surface, the
gripper stays open. With automatic jaw orientation, Turn can back up to the
approach pose and try one different grip. It centres the jaw sweep along the
line between the arm bases to reduce front-to-back overhang. The target, arm,
turn direction and requested angle stay fixed. An explicit yaw or tilt locks
the grip. If the second approach is blocked, check the wrist view and re-aim.
For household B3, use the right arm and click the middle knob's top centre
after ignition. Check that the flame goes out after release. The reported hand
angle alone cannot confirm that the knob reached its stop.

With a target and no hinge, the browser's default **Turn** checks top and front
approaches and symmetric jaw orientations. An explicit approach locks the axis.
The planner tries the current joints, initial joints and joint-range midpoint as IK
seeds. It checks approach, grip, rotation and withdrawal against the other arm and
joint limits before moving. The result reports the chosen approach, jaw orientation,
seed and predicted approach error. This checks reachability only. It cannot determine
the physical axis of an unfamiliar knob or guarantee that the knob follows the hand.
Turns without a target, hinge rotations, manual controls and model tool calls retain their
existing behavior.

### Interactive task picker

[Launch the browser session](#launch-and-view-the-simulation) to switch tasks without
restarting Isaac Sim. A fixed `roboclock eval` plan follows its task order and hides the picker.

Use **Change task** above the instruction before starting or after finishing an attempt.
Select the domain, task, difficulty and seed, then select **Load task**. The same tab
remains connected while the scene loads. If loading fails, select another task or retry.

**Hint image** opens the reference for the current task. The selector previews the
proposed task separately. Images are local copies of the 60 thumbnails from the
[RoboClock task gallery](https://roboclockai.github.io/tasks.html), keyed by domain
and task ID. They may show a different seed or difficulty. The simulation continues
while a hint is open. Follow the live instruction for quantities and timing.

**Easy** is the default for the interactive picker. Each attempt targets
1× real time across all 60 tasks. The speed menu next to Manual and Primitives
allows a manual override for the current attempt. Set `TELEOP_SPEED` before
launch to choose a different default. The measured speed may fall below the
target when rendering or physics cannot keep up.

**Observe through the cameras.** The page shows elapsed simulation time and the
task's public instruction. It does not report live liquid volumes, internal
deadlines or scoring cues. A tip below the instruction suggests what to watch
in the wrist view. For a closer look, select **Primitives**, choose an arm and
use **Move by** with small XYZ offsets. Check clearance after each step. For Lab A4, use
the wrist view to read the meniscus against the burette marks and watch for
a pale pink color in the flask. The camera's depth image is used internally
to locate clicks. The target label shows the selected image pixel.

The picker and benchmark share Easy, Medium and Hard. The former
`--difficulty teleop_easy` spelling selects `easy` for compatibility.
New interactive runs use `results/teleop/<domain>/` and browser recordings
store `selection.difficulty=easy` for Easy. Existing recordings and results
under `results/teleop/teleop_easy/` retain their original labels and scores.

**Repeat an attempt** with **Try again (same seed)** after it ends. During
play, **Give up** saves the attempt as abandoned and resets the same seed.
Each new attempt starts with a fresh clock and its own recording.

### Timing cues for individual tasks

**Healthcare A3** in Easy has two beats six seconds apart. Hover
during WAIT, press once on SQUEEZE, and let the bag refill. The visible
green band lasts four seconds. Scoring allows half a second on each side
for the full compression. Each beat requires exactly one full squeeze.
The result records both `windows` and `scoring_windows`. Medium and Hard
use four beats with two-second and one-second bands respectively, without
additional tolerance.

**Healthcare B1** in Easy allows repeated adjustments after LOW SpO2.
Use Hover to approach, then Turn and check the float. The ball must stay
in the green band for 0.5 continuous seconds within the 55-second response
window. Leaving the band before then resets the hold. A pre-alarm nudge up
to a quarter of a scale division (4.5°) is tolerated. A contact turn of more
than 3° from the position just before the alarm is still required. Larger
early turns invalidate timing for that attempt. Medium and Hard use a
3° threshold. Historical scores are unchanged.

### Shared Easy rules, revision 2026-12-16.4

Easy evaluation rows and completed browser results record
`easy_rules_revision=2026-12-16.4`. Group results by revision when comparing
scores. Older Easy and Teleop Easy runs used different rules.

On Easy, batch tasks allow the full Easy budget before a stall can end the
episode. Lab C2 and C3 allow 18 and 20 seconds per sample respectively.
Healthcare C1–C4 allow 120, 96, 192 and 192 seconds. Household C2 allows
210 seconds. The episode limit is 1.25 times the budget. For comparisons
across difficulty levels, use the selected difficulty's own run, especially
when the physical model or schedule differs.

* Lab A1, A2 and A4 allow another pour after an underfilled stop with robot
  contact. The original volume bounds, contamination and overflow checks,
  closing dwell and episode limit still apply.
* Lab B4–B7 and Household B1 allow incidental contact shorter than 50 ms
  that ends before the signal. Sustained contact, a pre-signal grasp on
  Lab tasks, early actuation or closing the Household lever by more than
  10% still invalidate the attempt.
* Healthcare A1 preserves the entire green interval once the clamp opens
  within the initial episode. B4 measures the first released, stable
  instant if the connection stays stable for the full 0.2 seconds.
* Household A1 checks the amount after the last pour and stable release
  before stirring. In A3 the pancake must stay flipped throughout the
  final release check.
* Industry B1 allows up to 4.5° of pre-event displacement. After closure,
  release the handle and keep the collected amount below the tray mark.

* Household B1 allows about 20.15 seconds from the surge to failure with
  the valve fully open at seed 0. Closing the valve reduces the inflow.
  The overflow limit remains 500 mL.
* Lab A3 allows up to 0.15 seconds of total misalignment per fraction.
  The volume and contamination checks still use the liquid actually collected.
* Healthcare A2 keeps the ten-second visible interval and accepts the
  completed switch up to half a second on either side.
* Healthcare B5 allows the open gripper to touch the trainer in its holder.
  Wait for LOW BP before grasping, moving or pressing it. The three-second
  hold and response limit still apply.
* Household B2 increases rolling resistance in the middle of the incline.
  It eases off near the bottom so unattended objects can still fall.
* Sports B2 gives six seconds to hit the indicated pad after GO and five
  more seconds from contact to return to guard.
* Sports B3 gives twelve seconds to catch with both hands. The descent
  speed is 9 mm/s. Finish the supported return and release within the
  original 45-second episode limit.
* Sports B5 accepts a strike within 2.5 seconds of the indicated beat.
  The beats remain six seconds apart. Extra or wrong-drum hits still fail.

**Sports short rounds** in Easy give WHITE one move and clock press
in A1, followed by the return home. B1 shows one green mole and one red
decoy. B2 asks for a single punch and return to guard. B4 requires one
goal and one red-light stop. B5 cues two separate beats, one per drum.
These five tasks record `sports_format=short-v1` in the evaluation row.
A2 allows 20 seconds for the shot. C3 schedules six demands at 16-second intervals starting at 25 seconds.
Historical recordings retain their own scores.

### Targeting, grasping and retrying actions

All domains and difficulty levels share the same **Primitives** controls.
Clicking a camera locks the point from that frame, including the opening
correction for **Place → into** in the head view. Re-select a moving object.

**Grasp** tests the first 2 cm of the requested lift, then checks again at
the final height. If the jaws narrow sharply or the hand barely rises, the
arm holds its position and grip. **Compare wrist** shows the views after
closing and lifting. A stable gap alone cannot confirm that the object
followed the hand. Uncheck **Lift after grasp** for grip only.

After a failed action, check the wrist view. **Lift ↑ 4 cm** raises the
selected arm while preserving grip and the failed command. Use **Open** if
needed, select the object again, adjust the arm or approach, then press
**Retry**. A relative motion repeats from the current pose. No attempt is
automatically abandoned or restarted.

For a timed press, select the arm and click the object in **Head**.
**Smart Target** looks for a broad, higher surface above a low depth hit.
A teal circle shows the suggested point for default or top **Safe Hover**
and **Press**. Uncheck **Smart Target** to use the red click. Other
primitives and wrist clicks keep their original points.

1. Set the height and grip, then click **Safe Hover**. The arm checks the
   route, approaches under guard and checks the measured position. A guard
   can detect an obstruction only after contact. Inspect the wrist view
   before sending the next command.
2. Click **Pick signal** and select a visible light in **Head**. Choose
   **Change** for a change from the initial color, or **Green** or **Red**
   for the next onset of that color. **Wait only** observes without moving.
3. Set **Repeat on Signal ×** to 1–12 and click **Verified Press**. Each stroke checks the
   measured approach, travel, lateral error and return. Check the visible
   result yourself. A new stroke requires the light to clear and light up
   again. For **Change**, it must first return close to the original color.
   An obstruction or timeout stops the sequence. Retry uses the remaining count.

The timeout applies separately to each cue in simulated seconds. The clock
runs during the watch. A slow camera can miss a flash, and an obstruction
can change the observed color. **Stop** cancels the watch or motion.
Other actions run once. **Quick ↓** moves down the displayed distance at up
to 0.45 m/s and holds there. Without a signal, actions start immediately.

To pour, position the held container above its destination. Set the world
axis and angle, then use **Pour −** or **Pour +** to tilt in place without
changing grip. Watch the stream and use the opposite direction to tilt back.
The pour controls ignore the selected point and hinge pivot.

For a hinged object, click the pivot in any camera and press **Set pivot**.
Click the handle, choose the world axis and signed angle, then press **Swing**.
The button sends a standard **Turn** with the selected hinge. **Auto** uses
vertical Z for **Swing**. Choose Y for a horizontal axis along world Y.
Ordinary **Turn** ignores the saved pivot. **Clear pivot** keeps the selected
handle. **Clear target** clears both points. Use **Manual → Pair** for synchronized
motions of both arms.

After a targeted turn, **Compare turn** pairs wrist images from closing and
before release with head-camera crops from before approach and after release
when available. The signed angle describes hand motion. A large jaw gap
change flags possible slip. Check the object marker or indicator to confirm
the effect, since the wrist camera rotates with the hand.

### Automatic browser recording

When the header shows **Auto REC**, click **Start** or press Enter to record this
attempt. The initiating tab renders the dashboard to WebM, including the three
cameras, controls, target and feedback. Keep the tab in the foreground until **Saved**
appears. No audio, other tabs, desktop or browser dialogs are captured. Browser
support for canvas capture and WebM/VP8 MediaRecorder is required.

New recordings are grouped by domain, task, result and UTC start date. For example,
two attempts at Lab A2 might be stored in these directories.

```text
web_result/lab/A2/success/2026-12-16/20261216-100000-ep001-a1b2c3d4/
web_result/lab/A2/failure/2026-12-16/20261216-100215-ep002-e5f60718/
```

The server writes each attempt under `.pending/` until it ends. Only a finished
attempt with `joint_success=true` goes into `success/`. All other attempts go into
`failure/`, including **Give up** (`outcome=gave_up`). Hover over **Saved** to
see the folder relative to the recording root. Existing recordings stay in place.
The root defaults to `web_result/` in the server working directory. Set
`TELEOP_WEB_RESULT` to change it. The attempt directory contains
`page.webm`, `actions.jsonl` (commands, click positions, key states, joint targets,
tool poses and primitive results) and `result.json` (outcome and available scores).

To watch a finished attempt, open its `page.webm` in a WebM-capable browser or video
player. On a remote machine, download the file from the attempt folder first.
To list recordings from the project root with the default settings, run
`find web_result -name page.webm`. Click **Start** again to record another attempt.

A disconnected tab can leave a `page.partial.webm` file. Refreshing during
an attempt interrupts video recording. The server keeps logging the simulation.
Videos are limited to 1 GiB per attempt. Raw API clients do not initiate page capture.

### Interactive preview for all domains

The [interactive task picker](#interactive-task-picker) enables lightweight rendering and
depth automatically. To play a fixed evaluation plan with the same preview, run the
command below and [open the browser page](#open-the-browser-page).

```bash
ROBOCLOCK_CPU_THREADS=8 roboclock eval --env lab \
  --policy roboclock.policies.teleop:make --teleop-realtime --task A1 \
  --difficulty easy --seeds 1 --inference-latency zero --depth
```

The preview preserves 250 Hz physics and 50 Hz control. The head camera renders
at 640×480 and each wrist at 320×240. With `--depth`, each camera produces depth at
its own resolution. PhysX writes poses to USD before each camera sample. On Isaac
Sim 6.0 the preview samples all three cameras together and waits for the renderer
before reading RGB and depth. If you supply your own shared runtime, create it with
`IsaacRuntime(headless=True, realtime=True)` before creating the preview environments.
Reflections, indirect diffuse lighting, ambient occlusion and anti-aliasing are disabled.

The header shows achieved simulation speed. At 1×, one simulated second takes
one wall second. **Auto** adjusts the camera rate up to 10 frames per wall second
using measured control, physics and capture times. It briefly defers the next frame
after a slow capture to let control catch up. The number beside Auto shows the
measured frame rate. The Camera menu can fix the rate at 1, 2, 5 or 10 fps at 1×.
You can also set `TELEOP_FPS=auto` or a numeric rate before launch. A high fixed
rate can slow the simulation. Omit the preview flag for benchmark runs.

To measure all 60 tasks from the repository root in an Isaac Sim environment, run

```bash
ROBOCLOCK_CPU_THREADS=8 PYTHONPATH=src python scripts/teleop/profile_tasks.py \
  lab hospital household industry sports --paced --seconds 12 \
  --difficulty easy --seed 0 --output preview.jsonl
```

The profiler appends one JSON record per task. To repeat a subset, specify
one domain and add `--tasks A1 B1`. Adding `--min-rtf 0.98` makes the command
fail after the sweep if any task fails or runs below 0.98×. The paced test uses the 1× controller and
publishes three RGB-D views with JPEG encoding offline. It holds the initial
command, excludes reset and the first simulated second, and stops at episode end.
`rtf` is simulated time divided by wall time. `stream_fps` counts published
sets of three views per wall second. `step_ms` and `p95_step_ms` measure
environment steps. `camera_ms` and `max_camera_ms` include capture and publication.
Browser display, network latency and model inference are outside the measurement.

**Household C2** starts at 1× in **Easy**. The Easy model estimates
flow at 50 Hz from bottle tilt and remaining volume. The stream follows the
moving mouth under gravity. It must cross a glass rim from above to fill it.
The level rises with the captured volume, and bottle and glass masses change
during the pour. Aim just short of the centre and tip back before reaching the
line to allow for liquid still in flight. Use 0.5× or 0.25× for finer control.

Easy uses two cylinders per bottle and twelve wall panels per glass for
contact. This approximation omits sloshing, splashes and collisions between
the stream and other objects. Medium and Hard use the PhysX particle
simulation and measure container volumes from particle positions at 50 Hz.
Replaying the same joint commands can give a different fill across levels.

### Contact differences in interactive preview

Preview uses the original visual models. The faster CPU collision shapes can
affect forces, settling and grasps, so keep preview scores separate from benchmark scores.

| Tasks | Preview behavior |
| --- | --- |
| Lab C1 | PhysX uses faceted cylinders while the rack openings retain their original geometry. |
| Industry A2 and B3 | The casting uses convex decomposition. Eight convex sections approximate the bearing and keep the bore open. |
| Industry C2 and C4 | Larger convex pieces cover the same outer hull. C4 omits force logging for pan contacts with feeder posts. |
| Sports A1 | Pieces use convex hulls and the rooks use flat-bottom cylinders. The opponent uses a local inverse kinematics solve with a bounded fallback. |
| Sports C2 | Each hollow cup uses 12 collision sections in place of 24. |

Sports A1 uses up to 12 position and 4 velocity solver iterations on Easy in
both entry points. Medium and Hard retain the original solver limits.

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
