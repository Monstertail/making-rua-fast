# When does pipelining hurt robot-use agents?

[中文说明](README.zh-CN.md) · [Results](#results) · [Reproduce](#reproduce) · [Code map](#code-map)

**Plan the next action early. Check its target close to execution.** FastRUA already overlaps
model inference with robot motion. This benchmark asks what happens when the world changes
between the model's observation and the end of a move.

One example from a live simulation illustrates the timing problem. The harness read a target at
8.568 s. The labels swapped at 8.607 s and again at 9.542 s. The arm arrived at 9.540 s and missed.
A nominal replay of that decision arrived at 9.552 s and hit. A 12 ms change in arrival time
crossed a label swap and changed the episode outcome.

This branch adds a simulation task, a shared-clock evaluation harness and a controlled comparison
of **when to request a plan** and **when to verify its target**. It leaves the upstream robot driver
and hardware controls unchanged.

## Results

### 1. Once motion hides inference, a deeper queue can hurt

Each episode has 12 alternating inspections at two stations. Each station has two slots, A and B,
whose red and blue labels exchange positions. A local language model chooses a slot for the requested
color. A hit requires the correct label **at arrival** and a measured endpoint within 8 mm of the
chosen hover point. Success requires at least 10 hits in 12 seconds. All 12 moves run to completion.

With one request in flight, queue depth counts future actions including the one being planned.
In [96 paired MuJoCo replays](results/depth.csv) the label exchange rate was fixed at one swap
per six seconds per station. Each depth saw the same orders, swaps and per-order request durations.

| Depth | Mean duration | Observation age at first joint command change | Success |
|---:|---:|---:|---:|
| 0 | 13.436 s | 0.282 s | 15/96 |
| 1 | 10.467 s | 0.810 s | 43/96 |
| 2 | 10.467 s | 1.495 s | 29/96 |
| 3 | 10.467 s | 2.089 s | 22/96 |

Depth 3 added 1.279 s of observation age over depth 1 with no time saving.
This motivates keeping the planned action and its supporting observation separate.

### 2. Overlapping the same checks reduces deadline misses

Now both inference latency and label dynamics change **twice per episode**, on independently
sampled schedules. The two fixed verification policies each make 12 model requests and pay for
12 digital checks. Both use depth 1 and issue the next request eagerly.

- **At dequeue** samples the panel when the action reaches the front, then waits 120 ms for processing.
- **Overlap** performs the first check synchronously. For subsequent targets it samples about 120 ms
  before the preceding 840 ms motion ends. It waits for both the answer and the check to be ready.
  If the labels have exchanged positions, it swaps the model's original choice. A wrong initial
  choice stays wrong under this mapping.

![Success versus deadline and the four policies at 12 seconds](results/comparison.png)

| Policy | Success in 2,048 held-out event replays | Mean duration | Mean checks | Live MuJoCo + Qwen |
|---|---:|---:|---:|---:|
| Fixed at dequeue | 39.79% | 12.51 s | 12.00 | 6/10 |
| Online estimates | 39.31% | 12.40 s | 6.58 | 6/10 |
| Known current parameters | 46.19% | 12.35 s | 8.50 | 7/10 |
| Fixed overlap | 62.94% | 11.44 s | 12.00 | 6/10 |

At a 12 s deadline the fixed overlap policy gained **23.14 percentage points** in paired replay
(95% interval +20.56 to +25.54). It completed 0.94 more inspections before the deadline.
Ignoring the deadline, correct inspections fell slightly from 9.93 to 9.87. The earlier check
can be stale by the time a slow request finishes. With a 14 s deadline the advantage disappeared
(64.16% versus 64.99% for checking at dequeue).

**Live runs confirm the time saving, with equal counts of successful episodes.** The two
fixed policies averaged 12.44 s and 11.36 s on the same ten worlds. The 49 live episodes include
nine extra baseline runs and 588 actual Qwen decisions in total. These small live counts cannot
establish the replay effect size.

[Main measures](results/summary.csv) · [Paired differences](results/contrasts.csv) ·
[Deadline and cost sweep](results/cells.csv) · [Live means](results/live_paired.csv)

### 3. How much does online adaptation add with the same tools?

The first comparison grants only fixed overlap the ability to check during motion. We then give
both adaptive policies this ability on **2,048 new worlds**. All policies request eagerly and
perform one check per target. At each dispatch, the adaptive policies choose whether to check the
next target during motion or at dequeue. They share the same decision rule.

![Timeline and equal-budget comparisons on new worlds](results/joint.png)

Online timing gained **0.15 percentage points** over fixed overlap (paired 95% interval
−0.49 to +0.78). It won 24 worlds, lost 21 and tied 2,003. These data support the simpler
fixed overlap policy under the tested conditions. This [follow-up](results/joint.csv) uses
event replay only. A camera that competes with inference for compute, a moving viewpoint or a
costly replan could change that conclusion.

## What the benchmark controls

- **Clock.** The live [FastRUA queue](online_live.py) advances MuJoCo during inference. It uses a
  4 ms controller tick and a 2 ms physics step. Reads, replies, dequeue, verification, submission
  and completion have separate timestamps. Exclude and retry a run if the simulator resynchronizes
  or its real-time factor differs from 1 by at least 3%.
- **World.** Latency and per-station Poisson swap intensity each draw their own switches at
  2.4–4.6 and 6.2–8.6 seconds. Each visits three bands in a random order. The latency bands are
  300–400, 550–700 and 880–1,100 ms. Swap rates are 0.02–0.06, 0.12–0.23 and 0.42–0.68 per second.
  A request keeps the load at its observation time. The simulator owns the future events.
- **Policy inputs.** The online scheduler starts each episode empty. It smooths completed
  request durations and estimates changes from same-station pairs of observations. Those include
  panel reads, checks and free feedback at scan completion. It knows motion duration, check cost,
  deadline and the assumed Poisson model. It cannot read the seed, actual rates or change points.
  [Tracking errors](results/tracking.csv) show that latency estimates recover sooner than swap-rate
  estimates. An even number of swaps can be invisible.
- **Baselines.** Choose the best fixed policy per deadline and check cost on 512 pilot worlds.
  Candidates include serial, eager, a 352 ms lead, checking at dequeue and eight 100–800 ms
  leads. Evaluate the chosen policy on disjoint seeds 24512–26559. The known-parameter scheduler
  reads the current nominal latency and intensity but cannot see future changes. In the main
  experiment it also has a calibrated launch rule. The `given_*` rows in the main table replace
  individual estimates while keeping the online launch rule. The follow-up uses seeds 30000–32047.
- **Evidence.** Live requests use real MLX inference plus a wait up to the current latency floor.
  Event replay re-reads each panel, looks up one of four deterministic model answers and scales
  a measured timing trace by the current load. The [two timing banks](traces/) each contain
  16 sequences of 12 calls. Reusing the same test worlds with the second bank gives +20.75
  points for fixed overlap versus dequeue. Intervals resample worlds in pairs 5,000 times within
  each timing profile and are conditional on those profiles and the pilot selection.
- **Validation.** In 126 controller runs with replayed answers and delays, observation, dequeue,
  check decisions, end times and final scores agreed with event replay. The event model assumes
  successful positioning. For the 40 paired live runs, nominal replay without jitter agreed on
  36 episode outcomes. The live and replay samples are kept separate.
- **Scope.** The [model](model.py) is Qwen2.5-1.5B-Instruct, MLX 4-bit, with one output token.
  The input is a digital two-color panel. Processing cost is simulated and can overlap inference
  without resource contention. The experiment tests scheduling in simulation. It does not measure
  open-ended reasoning, visual recognition, grasping or hardware transfer.

## Reproduce

Tested on an Apple M3 with Python 3.13.1 and i2rt v1.4.0. Work from this branch's repository root.
The default run uses the included timing banks and needs no model download or robot hardware.

```bash
git clone --branch eval/wall-clock-verification https://github.com/Monstertail/making-rua-fast.git
cd making-rua-fast
mkdir -p .cache
git clone --depth 1 --branch v1.4.0 https://github.com/i2rt-robotics/i2rt.git .cache/i2rt
python3.13 -m venv .venv
.venv/bin/python -m pip install -r queue_eval/requirements-mac.txt
.venv/bin/python -m pytest -q tests/test_queue_eval.py tests/test_online_agent.py tests/test_scheduler.py
bash queue_eval/reproduce_online.sh replay
```

The script prints a unique folder under `runs/`. It checks 126 physical simulations, scores both
timing banks and the matched follow-up, then writes tables and figures to the run's `results/`.
The [published tables](results/) contain compact summaries. Raw per-episode records stay local.

For the original depth experiment, run the controller replay separately. This writes tick data
for every motion and takes longer than event replay.

```bash
mkdir -p runs
out="$(mktemp -d "$PWD/runs/depth-XXXXXXXX")"
.venv/bin/python -m queue_eval.replay --bank queue_eval/traces/primary.json --out "$out/replay"
.venv/bin/python -m queue_eval.analyze --replay "$out/replay" --out "$out/results"
```

For live inference, install the model runtime in a separate environment. The first live run
downloads the pinned model from Hugging Face. No API key is required.

```bash
python3.13 -m venv .cache/mlx-env
.cache/mlx-env/bin/python -m pip install -r queue_eval/requirements-mlx.txt
bash queue_eval/reproduce_online.sh all
```

## Code map

| Question | Entry point |
|---|---|
| How do the labels change and how is a hit scored? | [Task](task.py), [changing world](online.py) |
| What information can each scheduler use? | [Agent](online.py), [launch and check rules](scheduler.py) |
| How is the next observation captured during a motion? | [Real-time driver](online_live.py) |
| Where are the two replay models compared? | [Event evaluator](online_eval.py), [controller](online_physics.py) |
| How is the matched-tool experiment run? | [Joint verification experiment](online_joint.py) |
| How are the intervals and plots computed? | [Analysis](online_report.py), [figures](online_plots.py) |
