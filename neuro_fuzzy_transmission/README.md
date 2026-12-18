# Neuro-Fuzzy Automatic Transmission Simulator

Educational, Nissan-inspired simulation of a generic five-speed automatic sedan. A custom NumPy neural network
estimates **driver acceleration demand**; a **Mamdani fuzzy controller** uses that estimate plus vehicle conditions
to decide upshift / maintain / downshift.

> This is **not** a reproduction of any Nissan ECU or factory calibration. All vehicle parameters are generic
> illustrative values.

> **Beyond the specification.** The specification says the NN must not learn an individual driver, must not be
> updated between attempts, and that there are no user profiles. This project deliberately goes further: every
> driver profile has its **own network that keeps learning from that driver across sessions**, so an aggressive
> driver ends up with a car that behaves differently from a calm driver's car. The shared base network is still
> trained, evaluated and reported exactly as the specification describes.

## Integration strategy

**Integration strategy: sequential.** The neural network estimates the driver's acceleration demand from six
driving signals; that estimate is passed directly as the `driver_demand` input of the Mamdani fuzzy controller,
whose shift score then goes through the safety layer to the gearbox (NN -> fuzzy -> safety -> transmission). In
Adaptive mode the network's second output (driving style) also plays a secondary, auxiliary role: it adjusts the
fuzzy controller's calibration (shift-score bias, RPM scale, mode selection) rather than feeding it an input.

| Mode | Demand estimate | Calibration |
|---|---|---|
| Eco / Normal / Sport | shared base network (same for every driver) | fixed preset, style off |
| Adaptive | the active profile's own network | chosen from the profile's learned style |

If the model file is missing, every mode falls back to a pedal heuristic
`(throttle + 0.25 * max(throttle rate, 0)) * (1 - brake/100)` with a warning; results produced that way are
development-only.

## Setup and running (Windows)

```bat
py -3 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python scripts/generate_dataset.py         # synthetic training data (~15 min on 8 cores)
python scripts/train_nn.py                 # train the base network
python scripts/evaluate_nn.py              # test-split metrics + per-profile demo
python src/main.py                         # the driving application
python scripts/run_automated_evaluation.py # 6 scenarios x Eco/Normal/Sport
python scripts/compare_estimators.py       # NN vs heuristic, seeds 0-4 (~5 min)

python -m pytest                           # tests (also: python -m unittest discover -s tests -t .)
```

The trained base model is committed, so the game runs without the first three steps; re-run them after changing
the simulation, the driver generator or `config/neural_network.json`. Other scripts: `plot_fuzzy.py` (membership
plots, shift-score surfaces and the rule list in `outputs/fuzzy/`), `tune_modes.py` (how the mode bias moves the
upshift points), `train_demo_profiles.py` (creates calm / normal / aggressive demo profiles by playing the game
automatically).

## Project layout

```
config/    vehicle.json, fuzzy_controller.json, hybrid.json, neural_network.json, app_settings.json
src/       simulation/ fuzzy/ hybrid/ neural_network/ evaluation/ app/ ui/ audio/ utils/
scripts/   dataset, training, evaluation, comparison, tuning and plotting scripts
data/      models/ (trained base NN), generated/ (dataset, git-ignored), profiles/ (per-driver networks, git-ignored)
outputs/   neural_network/ (NN metrics and plots), evaluation/ (scenario results), fuzzy/ (fuzzy plots)
tests/     unit and integration tests
```

All tunable values live in `config/` and are validated at start-up (a typo, missing key or out-of-range value
raises `ConfigError`). Values marked FIXED in the specification (gear ratios, mass, idle/max RPM, 60 Hz physics,
+/-20 thresholds, feature order) are asserted by the tests.

## How it works

### Vehicle model (`src/simulation/`)

* Fixed-step (60 Hz) longitudinal force model `F_net = F_traction - F_aero - F_rolling - F_grade - F_brake`.
* Five gears (2.8 / 1.8 / 1.3 / 0.95 / 0.7); a shift takes 0.4 s with a full torque cut; torque-converter
  approximation below 15 km/h for launches.
* Torque curve peaking at 217 N·m near 3,500 RPM; no engine braking; rev limiter at the maximum safe RPM.
* Fuel flow (L/h) = 0.8 idle + 0.3 per 1,000 RPM above idle + 0.3 L per kWh of engine work.
* Roads: seeded City / Highway / Mountain gradient profiles (+/-10 deg).
* Added assumptions (not in the specification): air density 1.225 kg/m3, Cd 0.28, frontal area 2.0 m2,
  Crr 0.012, brake force 9,000 N. All are illustrative, not calibrated to any real car.

### Fuzzy controller (`src/fuzzy/`, pure NumPy)

* Inputs: driver demand, engine RPM, engine load, road gradient, brake pressure. Output: shift score -100..+100;
  above +20 = upshift, below -20 = downshift, otherwise maintain.
* Mamdani inference: AND = min, NOT = 1 - mu, min implication, max aggregation, centroid defuzzification.
  The rule base is readable text in `rules.py`; an implicit ELSE rule resolves uncovered inputs to Maintain.
* No upshift under uphill + heavy load, and no upshift while braking (every upshift rule requires `brake is low`).
* Membership functions are the specification's starting values.

### Safety layer (`src/hybrid/safety.py`)

Every fuzzy request is checked before it reaches the gearbox: engine running -> standstill reset (below 5 km/h
select 1st) -> shift in progress -> gear bounds -> projected RPM (no over-rev on downshift, at least 900 RPM after
an upshift) -> throttle-off downshift pacing -> 1.2 s cooldown -> 3 s reversal lockout (anti-hunting).

### Driving modes

Each mode adds a shift-score bias (Eco +15, Normal 0, Sport -15) and has its own character
(`hybrid.json -> mode_character`):

| | Eco | Normal | Sport |
|---|---|---|---|
| 40 % pedal opens the engine | 48 % | 58 % | 72 % |
| Upshift at half pedal | ~3,000 rpm | ~4,150 rpm | ~5,100 rpm |
| Gear change time | 0.50 s | 0.40 s | 0.20 s |
| 0-100 km/h at a constant 40 % pedal | 33.9 s | 17.7 s | 11.2 s |

+/-15 was chosen from a sweep of 8-22: larger biases made Sport hunt or stop upshifting.
`tests/test_evaluation.py::ModeCalibrationTests` guards the ordering and spread of the modes.

### Neural network (`src/neural_network/`, NumPy only)

* Architecture 6 -> 16 -> 12 -> 2 (ReLU hidden layers, sigmoid outputs), mini-batch SGD with momentum, early
  stopping. Inputs (fixed order): throttle, throttle rate, speed, acceleration, brake, gradient.
* **Output 1, demand** (0..100 %): the fuzzy controller's `driver_demand` input.
* **Output 2, style** (0 calm .. 1 aggressive): used only for per-profile learning and Adaptive mode.
* Training data: `generate_dataset.py` drives the real simulation with scripted Calm / Normal / Aggressive
  drivers whose pedal follows a hidden intent `D` with a class-specific foot lag and pedal-speed limit. Labels:
  `demand = D` (0 while braking), `style = 0 / 0.5 / 1`. 300 episodes x 60 s per class at 10 Hz (540,000
  samples), episode-based 70/15/15 split.
* Training: batch 128 (instead of the specification's 32, because small NumPy operations are slow), learning
  rate 0.01, momentum 0.9, best epoch 95.

### Adaptive mode and per-profile learning

* Every driver profile has its own network (`data/profiles/<id>/model.json`), starting as a copy of the base
  network.
* **After each drive** (never while driving) a background job fine-tunes the profile's network on that driver:
  labels come from what the driver did (hindsight demand = mean throttle over the next 1 s; style from a rolling
  aggressiveness index), a replay buffer keeps the last 10 drives, and an L2 pull towards the base weights keeps
  it a sensible demand estimator. Drives with less than 30 s of active driving are ignored.
* The **style score** (0-100) measures four habits over 10 s windows: pedal depth 50 %, braking force 25 %,
  pedal speed 15 %, acceleration 10 %.
* In **Adaptive** the smoothed style (8 s moving average) picks the calibration: style <= 0.15 -> Eco,
  0.5 -> Normal, >= 0.85 -> Sport, interpolated in between, so the car never leaves the envelope the three modes
  were tuned and tested for. The badge shows the band (below 35 Eco, below 65 Normal, otherwise Sport).

## Evaluation scenarios

| Scenario | Script | Tests |
|---|---|---|
| `gentle_acceleration` | from rest, throttle 8 -> 40 % over 20 s, then 25 % | normal upshifts |
| `aggressive_acceleration` | cruise 60 km/h in 5th, throttle jumps to 100 % | kick-down response |
| `steady_cruise` | PI holds 60 km/h for 90 s | stable gear, no hunting |
| `uphill_climb` | +6 deg, 70 % throttle from rest | no premature upshift under load |
| `downhill` | -6 deg from 40 km/h, brake keeps ~55 km/h | stability without engine braking |
| `deceleration_braking` | 100 km/h, then brake 20 % / coast / 50 % / 80 % to a stop | no upshift while braking |

Runs are deterministic for a fixed seed; seeds add a small filtered throttle jitter. Output per run in
`outputs/evaluation/neural_network/`: `summary.csv/.json`, raw telemetry, accepted/rejected shifts and plots.

## Results with the neural network

Every number below is copied from one of three files, rounded to the decimals shown:
`outputs/neural_network/evaluation.json` (test split and per-profile demo, from `evaluate_nn.py`),
`outputs/evaluation/neural_network/summary.json` (6 scenarios x 3 modes, seed 0, from `run_automated_evaluation.py`)
and `outputs/evaluation/estimator_comparison.json` (NN vs heuristic, seeds 0-4, from `compare_estimators.py`).

### Demand accuracy on unseen drivers

Test split: 135 unseen episodes, 81,000 samples (`evaluation.json -> test`).

| Demand estimate | MAE | RMSE | R^2 |
|---|---|---|---|
| Neural network | **1.99 %** | **3.15 %** | **0.989** |
| Heuristic (`throttle + 0.25 * rate`, scaled by brake) | 3.16 % | 5.99 % | 0.959 |
| "demand = throttle" | 3.44 % | 6.67 % | 0.949 |

The network's mean absolute error is about 37 % lower than the heuristic's, and its RMSE is about half. The second
output, the driving style, puts **96.3 %** of the test episodes in the right driver class when averaged over the
episode (mean style 0.16 / 0.48 / 0.86 for Calm / Normal / Aggressive); the heuristic has no such output.

### Fixed modes: Eco / Normal / Sport

Network demand, style bias off, seed 0 (`outputs/evaluation/neural_network/summary.json`). Each cell is
Eco / Normal / Sport.

| Scenario | Fuel (L/100 km) | Shifts | Average RPM |
|---|---|---|---|
| Gentle acceleration | 7.70 / 11.93 / 14.78 | 4 / 4 / 4 | 1,260 / 2,866 / 3,942 |
| Aggressive acceleration (kick-down) | 17.99 / 18.07 / 19.18 | 2 / 2 / 4 | 3,185 / 3,238 / 3,721 |
| Steady cruise 60 km/h | 4.04 / 4.04 / 4.30 | 1 / 1 / 0 | 1,540 / 1,542 / 2,093 |
| Uphill climb +6 deg | 21.94 / 23.11 / 24.24 | 3 / 3 / 3 | 3,108 / 3,613 / 4,367 |
| Downhill -6 deg | 1.75 / 1.81 / 2.08 | 1 / 1 / 0 | 1,522 / 1,574 / 2,069 |
| Deceleration / braking | 5.51 / 5.84 / 6.50 | 4 / 4 / 6 | 1,293 / 1,306 / 1,388 |

In every scenario Eco uses the least fuel and Sport the most. The biggest gap is in gentle acceleration (7.70 vs
14.78 L/100 km), where Eco shifts at much lower RPM. In steady cruise and downhill Sport stays in the lower gear
(0 shifts, about 2,100 RPM), and in the kick-down and braking scenarios it makes extra shifts. No run had shift
hunting or an RPM-limit violation. `summary.json` records one upshift while braking (downhill, Normal).

### Neural network vs heuristic in the fixed modes

`compare_estimators.py` ran each scenario x mode with seeds 0-4 twice, changing only the demand estimator. The
table shows means over all 90 runs per estimator (`estimator_comparison.json -> overall`; response time is the mean
over the gentle and aggressive acceleration runs, the only scenarios that define one):

| Estimator | Fuel (L/100 km) | Shifts | Hunting events | Rejected requests | Response time | Time in RPM range |
|---|---|---|---|---|---|---|
| Neural network | 10.83 | 2.61 | 0.00 | 0.50 | 2.79 s | 95.37 % |
| Heuristic | 10.83 | 2.61 | 0.00 | 0.50 | 2.79 s | 95.39 % |

**In these scripted scenarios the two estimators give practically the same results.** Across all 18 scenario x mode
cases, the mean shifts, hunting events, rejected requests and response time are identical. Fuel differs by at most
0.005 L/100 km and time in the RPM range by at most 0.45 percentage points (per-case values in
`estimator_comparison.csv`). The scenario pedal inputs are smooth scripts (ramps, steps and a PI cruise control), so
the driver's demand is close to the pedal position and both estimators return nearly the same number. The fuzzy
controller only requests a shift when its score crosses +/-20, so a demand difference of a few percent almost never
moves the score across a threshold, and the gearbox makes the same decisions.

### Where the network adds value

* **More accurate demand on varied drivers.** On the 135 unseen test episodes, with calm, normal and aggressive
  drivers whose pedal lags their intent, the network's MAE is 1.99 % against the heuristic's 3.16 %, and its R^2 is
  0.989 against 0.959 (see above). The scripted scenarios do not test this, because their pedal inputs are smooth.
* **A driving-style output the heuristic does not have.** It classifies 96.3 % of the test episodes correctly
  and drives per-profile learning and Adaptive mode.
* **Adaptive mode follows the driver.** In the per-profile demo (`evaluation.json -> personalization_demo`) two new
  profiles were fine-tuned on five Calm and five Aggressive test drives. Their learned styles moved to 0.14 and
  0.89. Both then drove the same scripted scenarios in Adaptive mode with **identical pedal inputs**:

| Scenario | Calm driver's car: mean upshift RPM / fuel | Aggressive driver's car: mean upshift RPM / fuel |
|---|---|---|
| Gentle acceleration | 1,383 rpm / 7.74 L/100 km | 4,744 rpm / 12.51 L/100 km |
| Steady cruise | 2,085 rpm (1 upshift) / 4.04 L/100 km | no upshift, holds the lower gear / 4.30 L/100 km |
| Uphill climb | 4,731 rpm / 24.30 L/100 km | 5,584 rpm / 24.24 L/100 km |
| Aggressive acceleration | 5,098 rpm / 18.76 L/100 km | 5,096 rpm / 19.18 L/100 km |

With the same pedal inputs, the calm driver's car shifts about 3,400 RPM earlier in gentle acceleration and uses
38 % less fuel there. On the climb the aggressive car holds gears to higher RPM, but the fuel figures are almost
equal. In the kick-down scenario both cars end up sporty, because the live style reacts to the full-throttle input.

## Driving application

`python src/main.py` (Pygame; `--headless --frames N` runs it without a window).

* Screens: main menu, driver profiles (up to 8), pre-drive setup (road, mode Eco / Normal / Sport / Adaptive,
  duration 1-30 min), driving, results (speed / RPM / gear graphs, style score, before -> after of the learned
  score), settings (volume, fullscreen, km/h-mph).
* Dashboard: speedometer, tachometer with the current upshift RPM, gear, pedal and engine throttle, load, fuel,
  gradient, consumption, mode badge (in Adaptive the live style score), the NN demand estimate and the live fuzzy
  shift score with the +/-20 thresholds.
* Side-view world with parallax scenery; the road is drawn with its real elevation.
* Audio: a real-time simulated V8 through exhaust impulse responses from engine-sim (MIT, see
  `assets/audio/exhaust/CREDITS.md`), with a procedural fallback synth and a hard-braking tyre sound.
* Controls: mouse for pedals and buttons; **I** / **O** ignition on / off, **Esc** pause menu, **F11**
  fullscreen. Every session starts at 0 km/h in 1st gear with the ignition off.

## Design decisions and deviations from the specification

1. **Gradual downshift while braking.** The specification says high brake pressure normally means Maintain. To
   behave like a real automatic, braking suppresses upshifts and the gearbox steps down one gear at a time as
   speed falls. Fuzzy rules D05/D06 (`brake is medium|high AND rpm is low -> downshift`) request the downshift;
   since the fuzzy controller has no gear input, the safety layer defers a throttle-off downshift until the lower
   gear would run at or below 2,200 RPM. Kick-downs under throttle are unaffected. A pure rule-base solution was
   rejected because even a weakly firing downshift rule crosses -20 and would have shifted 2 -> 1 at ~35 km/h.
2. **Standstill rule.** Below 5 km/h with the engine running, the safety layer selects 1st gear directly.
3. **Per-profile learning and a 4th mode, Adaptive** (team decisions, beyond the specification; see above).
4. **Heuristic only as a fallback.** It is used when no trained model exists, and by the offline data generator,
   which cannot use the NN before the NN exists.

## Limitations

* Generic illustrative vehicle; no claim of Nissan accuracy.
* The base NN is trained on synthetic scripted drivers. A profile's network adapts only through labels computed
  from observable driving; there is no ground truth for a human's intent, so what it learns is a behavioural fit.
* In the smooth scripted scenarios the NN and the heuristic make the same shift decisions (see results).
* A profile learns only between drives.
* Longitudinal dynamics only; no engine braking, tyre slip, ABS or traffic.
