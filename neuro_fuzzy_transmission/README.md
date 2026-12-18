# Neuro-Fuzzy Automatic Transmission Simulator

Educational, Nissan-inspired simulation of a generic five-speed automatic sedan. A custom
NumPy neural network estimates **driver acceleration demand**; a **Mamdani fuzzy controller**
uses that estimate plus vehicle conditions to decide upshift / maintain / downshift.

> This is **not** a reproduction of any Nissan ECU or factory calibration. All vehicle
> parameters are generic illustrative values.

## Status

| Track | Step | Content | State |
|---|---|---|---|
| A | 1 | Skeleton, configuration, config tests | **done** |
| A | 2 | Vehicle core (engine, transmission, road, physics) | **done** |
| A | 3 | Mamdani fuzzy controller | **done** |
| A | 4 | Hybrid layer + safety layer (placeholder demand estimator) | **done** |
| A | 5 | Headless loop, automated evaluation, mode tuning | **done** |
| A | 6 | Pygame app, visuals, audio, settings, results screen | **done** |
| B | 7-9 | Dataset generation, custom NN (demand + driving style), training, evaluation, swap-in | **done** |
| B+ | - | Per-profile learning: each driver profile fine-tunes its own copy of the NN after every drive | **done** |

The demand estimator is the trained network (`config/hybrid.json` -> `estimator.type = "neural_network"`,
model in `data/models/demand_nn.json`) in **all four modes**. The fixed Eco / Normal / Sport modes use the shared
base network for the demand only (style bias off), so they behave the same for every driver; **Adaptive** uses the
active profile's own network, demand and style (see "Adaptive driving mode"). If the model file is missing, every
mode falls back to the pedal formula, with a warning; results produced that way are development-only.

> **Beyond the specification.** The specification says the NN must not learn an individual driver, must not be
> updated between attempts, and that there are no user profiles. This project deliberately goes further: every
> driver profile has its **own network that keeps learning from that driver across sessions**, so a driver who
> accelerates aggressively ends up with a car that behaves differently from a calm driver's car. The shared base
> network is still trained, evaluated and reported exactly as the specification describes; see
> [Neural network and per-profile learning](#neural-network-and-per-profile-learning-track-b).

## Setup (Windows)

```bat
py -3 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Running the tests

Tests use `unittest`-style classes, so they run with or without pytest:

```bat
python -m unittest discover -s tests -t .
python -m pytest
```

## Command order

```bat
python scripts/generate_dataset.py
python scripts/train_nn.py
python scripts/evaluate_nn.py
python src/main.py
python scripts/run_automated_evaluation.py
```

`python src/main.py` launches the driving application (step A.6; `--headless --frames N` runs it without a window for smoke tests).
The trained base model is committed, so the game runs without the first three steps; re-run them after changing the
simulation, the driver generator or `config/neural_network.json`. `generate_dataset.py` uses all CPU cores
(about 15 minutes for 900 episodes on 8 cores; `--episodes-per-class 30` for a quick run).
`python scripts/plot_fuzzy.py` (already implemented) writes membership/surface plots and the rule list to `outputs/fuzzy/`.

## Project layout

```
config/       vehicle.json, fuzzy_controller.json, hybrid.json, neural_network.json, app_settings.json
assets/       images/, audio/, fonts/ (exhaust responses, see audio/exhaust/CREDITS.md)
data/         generated/ (dataset, git-ignored .npz), models/ (trained base NN), profiles.json + profiles/<id>/ (driver
              profiles and their personal networks, git-ignored)
src/          app/ ui/ simulation/ neural_network/ fuzzy/ hybrid/ audio/ evaluation/ utils/
scripts/      generate_dataset.py train_nn.py evaluate_nn.py run_automated_evaluation.py
tests/        unit and integration tests
outputs/      evaluation reports and plots
```

## Configuration

All tunable values live in `config/` and are loaded by `src/utils/config.py` into typed,
validated dataclasses. Simulation configs are **strict**: a typo, missing key, unknown key or
out-of-range value raises `ConfigError` at start-up. `app_settings.json` is **forgiving**: a
missing or corrupt file falls back to defaults.

| File | Holds |
|---|---|
| `vehicle.json` | Mass, wheel radius, ratios, shift timing, post-shift RPM limits (`min_post_shift_rpm`, `coast_downshift_max_rpm`), torque curve, brakes, pedal return rate, pedal response curve (`throttle_response_exponent`), fuel model, physics/telemetry rates |
| `fuzzy_controller.json` | Membership functions, output terms, shift thresholds (+/-20), Eco/Normal/Sport score biases (+15 / 0 / -15) |
| `hybrid.json` | Demand-estimator type (`heuristic` or `neural_network`), model path, heuristic pedal-rate gain, the six NN input features (fixed order) and clip ranges, safety layer (reversal lockout, history size), `style` (shift-score bias gain of the learned driving style, its smoothing time constant, full-effect range), `mode_character` (pedal map, upshift RPM and gear-change time per mode) |
| `neural_network.json` | Architecture, synthetic dataset size/split/seed, base training hyperparameters, per-profile fine-tuning (`personalization`: epochs, learning rate, L2 pull to the base model, label horizons, replay buffer size, minimum active driving) |
| `app_settings.json` | `user`: volume, mute, fullscreen, speed unit. `app`: window size, session limits (default 5 min, range 1-30), default road/mode |

Values marked FIXED in the specification (gear ratios, mass, idle/max RPM, 60 Hz physics, +/-20
thresholds, feature order, ...) are asserted by the tests. The rule base lives in `src/fuzzy/rules.py` (step A.3).

### Added assumptions (not in the specification)

Air density 1.225 kg/m3, Cd 0.28, frontal area 2.0 m2, Crr 0.012, brake force 9,000 N, torque
curve peaking at 217 N·m near 3,500 RPM, 45 L tank (display only), minimum post-shift RPM 900,
standstill threshold 5 km/h, throttle-off downshift RPM limit 2,200 (gradual downshift while braking, see design
decision 1), shift cooldown 1.2 s, shift duration 0.4 s, torque-converter stall
2,200 RPM with lock-up at 15 km/h, full torque cut during shifts, Eco/Sport score bias of +/-15 (tuned in A.5, see below),
telemetry at 20 Hz. Fuel coefficients: 0.8 L/h idle, 0.3 L/h per 1,000 RPM above idle, 0.3 L per
kWh of engine work. These are illustrative, not calibrated to any real car.

## Vehicle model (step A.2)

Code lives in `src/simulation/` and runs headless (no Pygame needed).

* `road.py` - deterministic City / Highway / Mountain gradient profiles (seeded, lazily
  generated, smooth blends between segments, always level for the first 300 m, range +/-10 deg).
  `ConstantGradientRoad` is provided for tests and evaluation scenarios.
* `engine.py` - ignition OFF -> STARTING -> RUNNING; torque lookup with linear interpolation;
  throttle scales torque linearly (the vehicle applies the progressive pedal map
  `throttle = pedal ** throttle_response_exponent` first); **no negative torque** (no engine braking); rev limiter at
  the maximum safe RPM.
  * Engine load % = 100 x engine torque / peak torque (depends on throttle *and* RPM).
  * Fuel flow (L/h) = idle flow + friction x (RPM - idle)/1000 + L-per-kWh x engine power (kW).
* `transmission.py` - five gears (ratios 2.8 / 1.8 / 1.3 / 0.95 / 0.7); a shift takes `shift_duration_s`, during which the overall
  ratio blends old -> new and engine torque to the wheels is cut (`shift_torque_factor`).
  `gear` changes when the shift completes. The minimum time between shifts is measured from
  the start of the previous shift. Any gear 1-5 can be requested (needed for the standstill
  reset); the safety layer (step A.4) decides which requests are allowed.
* `vehicle.py` - fixed-step force model `F_net = F_traction - F_aero - F_rolling - F_grade - F_brake`.
  * Brake above 5 % pressure suppresses engine torque (pedal conflict policy).
  * Engine RPM is wheel-coupled through the engaged ratio, floored at idle; below the lock-up
    speed a torque-converter approximation lets the engine rev above the coupled speed under
    throttle (launch).
  * Speed is clamped at 0 (no reverse). A stopped car stays stopped unless the driving force
    beats rolling resistance, so on a steep downhill (> ~0.7 deg) with no brake it rolls
    forward; full brake holds it.
  * RPM may exceed the limit when coasting downhill because no engine braking exists; the
    evaluation metrics will count such events. Distance uses `distance += v * dt` as specified.

## Fuzzy controller (step A.3)

Code lives in `src/fuzzy/` (pure NumPy, no fuzzy library):

* `membership.py` - vectorised triangle / trapezoid functions (vertical shoulders supported).
* `rules.py` - the rule base as readable text (`IF demand is low AND rpm is high ... THEN upshift`),
  parsed into `Rule` objects and validated against the configured terms. Supports `not`.
* `inference.py` - `FuzzyController`: fuzzify -> rules (AND = min, NOT = 1-mu) -> implication
  (min/clip) -> aggregation (max) -> centroid over 401 samples. Also `ShiftRequest`
  (DOWNSHIFT -1 / MAINTAIN 0 / UPSHIFT +1) and `classify(score)` using the +/-20 thresholds.

```python
fc = FuzzyController(mode="normal")             # or driving_mode=... per call
score = fc.evaluate(driver_demand=demand, engine_rpm=rpm, engine_load=load,
                    road_gradient=grade_deg, brake_pressure=brake_pct)   # -100..+100
request = fc.classify(score)                    # ShiftRequest
detail = fc.evaluate_detailed(...)              # memberships, rule strengths, aggregated set
```

Behaviour and decisions:

* Inputs are clamped to their documented ranges; NaN/inf raises `ValueError`.
* **Driving mode** adds `shift_score_bias` (Eco +15, Normal 0, Sport -15 after the A.5 tuning) to the defuzzified score,
  then clips to +/-100. Inference is identical in all modes.
* **Zero area** returns exactly 0 (Maintain, no bias). An implicit **ELSE** rule adds Maintain with
  strength `1 - max(other rule strengths)`, so uncovered inputs resolve to Maintain.
* **Uphill + heavy load** inhibits upshifts: each upshift rule carries `@NUH`, which expands to
  `load is not heavy` / `gradient is not uphill` variants (= NOT(uphill AND heavy) under max).
  Limitation: on a steep, heavily loaded climb the rule base never asks for an upshift, even at the
  rev limiter; the engine's rev limiter and the safety layer are the only protection there.
* **High RPM, high demand** requests an upshift (rule U04) so the engine is not held at the limit;
  the safety layer (step A.4) still rejects it if the post-shift RPM would be too low.
* **Braking** never upshifts: every upshift rule requires `brake is low` (fully true up to 5 % pedal,
  fully false from 20 %; tested over the whole input grid from 20 % brake). With the brake applied
  (`medium` or `high`) and the engine at low RPM the rule base **requests a downshift** (rules D05/D06):
  this is what produces the gradual 5-4-3-2-1 downshift while braking (design decision 1). There is no
  engine-braking force; the safety layer paces these downshifts gear by gear. **Downhill alone** never
  causes a downshift (only a low-demand upshift rule).
* Shift cooldown, shift duration and rejection of unsafe shifts belong to the safety layer (A.4),
  not to the fuzzy controller.
* `python scripts/plot_fuzzy.py` regenerates `outputs/fuzzy/` (membership plots, shift-score
  surfaces for four operating situations, `rules.txt`). Membership shapes are unchanged from the
  specification's starting values.

## Hybrid layer and shift safety (step A.4)

Code lives in `src/hybrid/` (headless, no Pygame):

* `features.py` - `FeatureExtractor` builds the six ordered NN features (throttle, throttle rate,
  speed km/h, acceleration, brake, gradient) from the pedals and `VehicleState`, clipped to the
  ranges in `hybrid.json`. Throttle rate is the finite difference between calls (0 after a reset).
* `estimators.py` - `predict(features) -> 0..100`. `NeuralDemandEstimator` wraps the trained network and also
  offers `predict_full(features) -> (demand, style)`. `HeuristicDemandEstimator` (fallback):
  `(throttle + gain * max(rate, 0)) * (1 - brake/100)`, gain 0.25. `create_estimator()` loads the model named in
  `hybrid.json`; `allow_fallback=True` returns the heuristic (with a warning) when the file is missing.
* `safety.py` - `ShiftSafetyLayer.decide(request, state)` -> `ShiftDecision`; `register(...)`
  records the outcome. Check order: engine running -> standstill reset -> shift in progress ->
  gear bounds -> projected RPM (downshift above max safe RPM = `over_rev`; upshift below the
  minimum post-shift RPM = `low_post_shift_rpm`) -> throttle-off downshift pacing (a downshift
  requested with the throttle released is *deferred*, reason `downshift_deferred`, while the lower
  gear would run above `coast_downshift_max_rpm`; counted as ignored, not rejected) -> minimum time
  between shifts (`cooldown`) -> reversal lockout.
* `controller.py` - `HybridController.control(vehicle, throttle, brake)`: features -> estimator ->
  fuzzy (demand is the `driver_demand` input; the learned style adds a score bias) -> request -> safety ->
  `vehicle.request_shift`. Call it once per physics step *before* `vehicle.step(...)`. The same pipeline runs in all modes.

```python
hc = HybridController(vehicle_cfg, mode="normal")
out = hc.control(vehicle, throttle_pct, brake_pct)   # HybridOutput: demand, score, request, decision
vehicle.step(throttle_pct, brake_pct)
hc.safety.stats()                                    # accepted / rejected / ignored counters
```

Decisions made in A.4 (all configurable or documented):

* **Reversal lockout (anti-hunting):** after a shift, a shift in the *opposite* direction is
  rejected for `safety.reversal_lockout_s` (default 3.0 s). Same-direction follow-ups only need
  the normal 1.2 s cooldown. The standstill reset bypasses both.
* **Ignored vs rejected:** requests that are simply no-ops (engine not running, a shift already in
  progress, upshift in 5th / downshift in 1st) are *ignored* and only counted in
  `ignored_counts`. *Rejected* means a real safety refusal (`over_rev`, `low_post_shift_rpm`,
  `cooldown`, `reversal_lockout`, `transmission_refused`). A rejection that repeats with the same
  reason on consecutive steps is counted once (`rejected_counts`); the per-step total is
  `rejected_steps`. Evaluation (A.5) should report the episode counts.
* **Engine not running:** the fuzzy controller is skipped (score 0, Maintain) and no shift happens.
* **Tuning item (resolved in A.5, see below):** with the starting +/-8 biases the three modes were
  almost indistinguishable at medium and high throttle.

## Headless loop, automated evaluation and mode tuning (step A.5)

Code lives in `src/evaluation/` (headless, no Pygame needed):

* `session.py` - `run_session(vehicle, controller, driver, duration_s, recorder, ...)`: the fixed-step (1/60 s)
  loop `driver -> HybridController.control -> Vehicle.step -> recorder`. The Pygame session (A.6) reuses
  the same recorder and controller, with the mouse pedals as the driver.
* `telemetry.py` - `SessionRecorder` / `SessionResult`. Logs a sample every 3rd physics step (20 Hz, columns in
  `TELEMETRY_COLUMNS`), always includes the final state, logs every accepted shift as a `ShiftEvent`
  (operating point that triggered it) and keeps exact per-physics-step counters for time near the RPM limit
  and RPM-limit violations. Timestamps are simulation time.
* `metrics.py` - all metrics are computed from the recorded data (definitions in the module docstring):
  fuel, L/100 km (`N/A` below the configured minimum distance), time-weighted average speed, average RPM
  (engine running), up/downshifts, standstill resets, rejected requests by reason, direction reversals,
  shift hunting, rapid repeated shifts, time near the RPM limit, RPM-limit violations, share of moving time
  in a reasonable RPM window, upshifts under heavy uphill load, upshifts while braking, and the response time
  (scripted demand change -> first accepted shift in the expected direction). Thresholds are fields of
  `EvalSettings`.
* `scenarios.py` - the six required scenarios (below). Drivers are deterministic scripts of time and vehicle
  state; an optional seeded, low-pass filtered throttle jitter (`--noise`, default 1 %) makes repeats with
  different seeds differ slightly while a fixed seed reproduces a run bit-for-bit.
* `runner.py` - runs scenarios x modes x seeds and exports everything (layout below).
* `tuning.py` - `probe_modes(...)` accelerates the car at constant throttle with a given set of mode biases
  (style-neutral: the learned driving-style bias is switched off so only the mode calibration is measured).

| Scenario | Script | Tests |
|---|---|---|
| `gentle_acceleration` | from rest, throttle 8 -> 40 % over 20 s, then settles at 25 % | normal upshifts, smooth acceleration |
| `aggressive_acceleration` | cruise 60 km/h in 5th, at t = 8 s throttle jumps to 100 % | kick-down response, high load |
| `steady_cruise` | PI holds 60 km/h for 90 s (starts in 3rd) | stable gear, no hunting |
| `uphill_climb` | constant +6 deg, 70 % throttle from rest | no premature upshift under load |
| `downhill` | constant -6 deg from 40 km/h, light throttle, brake keeps ~55 km/h | stability without engine braking |
| `deceleration_braking` | cruise 100 km/h, release, brake 20 % / coast / 50 % / 80 % to a stop | no upshift while braking |

```bat
python scripts/run_automated_evaluation.py                      # 6 scenarios x Eco/Normal/Sport, seed 0, plots
python scripts/run_automated_evaluation.py --seeds 0 1 2 3 4 --no-plots --out outputs/evaluation/my_run
python scripts/run_automated_evaluation.py --scenarios uphill_climb --modes sport
python scripts/tune_modes.py --bias 8 15 20                     # how a bias magnitude moves the upshift points
```

Output (`outputs/evaluation/<heuristic_dev | neural_network>/`): `run_metadata.json` (estimator, seeds,
settings, SHA-256 prefixes of the three config files, library versions), `summary.csv/.json` (one row per run),
`summary_stats.csv` (mean/std over seeds, only with more than one seed), `telemetry/<run>.csv` (raw 20 Hz
telemetry), `runs/<run>.json` (metadata, metrics, every accepted shift, every rejected request) and `plots/`
(speed, RPM, gear, throttle/brake/demand and fuzzy score per run, plus an Eco-vs-Normal-vs-Sport overlay per
scenario). The folder name, the plot titles and `run_metadata.json` say **DEVELOPMENT ONLY** while the heuristic
estimator is configured. Re-run after Track B swaps in the trained NN; the results then go to
`outputs/evaluation/neural_network/`. The committed `heuristic_dev*` folders are real runs of this code but must
not be quoted as Neuro-Fuzzy results.

### Mode tuning decision (Eco / Normal / Sport)

Only the per-mode `shift_score_bias` was changed; the membership functions are still exactly the starting
values of the specification. Measured with `scripts/tune_modes.py` (constant-throttle acceleration from rest,
speed in km/h at which the upshift happens, Eco / Normal / Sport):

| Throttle | +/-8 (old) 1->2 | +/-15 (new) 1->2 | +/-8 (old) 2->3 | +/-15 (new) 2->3 |
|---|---|---|---|---|
| 15 % | 18.7 / 20.0 / 21.6 | 18.0 / 20.0 / 23.3 | 33.7 / 36.0 / 39.0 | 32.4 / 36.0 / 42.0 |
| 40 % | 39.8 / 40.5 / 41.5 | 39.4 / 40.5 / 42.4 | 71.8 / 73.0 / 74.7 | 71.0 / 73.0 / 76.4 |
| 100 % | 40.0 / 40.8 / 41.6 | 39.6 / 40.8 / 42.5 | 71.9 / 73.1 / 74.9 | 71.1 / 73.1 / 76.5 |

(Values copied from `python scripts/tune_modes.py --bias 8 15`; rerun it to reproduce them.)

A sweep of 8-22 showed that biases up to about 18 stay stable and ordered. At +/-20 and above Sport starts to
hunt (8-19 shifts in a minute at some throttle levels) or stops upshifting at all (0 shifts at 70 % throttle),
and Eco shifts erratically early. **+/-15** was chosen: clear spread at light/medium throttle, with a safety
margin below the unstable region. `tests/test_evaluation.py::ModeCalibrationTests` guards the ordering, the
minimum spread and "Sport still upshifts at every throttle level".

The table above was measured before the stronger engine and the mode characters below; it only documents how
+/-15 was chosen.

### Mode character: what makes the modes feel different

A score bias alone moves the shift points by only a few km/h, so every mode also has a *character*
(`config/hybrid.json -> mode_character`, factors relative to `vehicle.json`; Normal is 1.0 everywhere):

| | Eco | Normal | Sport |
|---|---|---|---|
| Pedal map (`throttle_exponent_factor`): 40 % pedal opens the engine | 48 % | 58 % | 72 % |
| Upshift at half pedal (`rpm_scale` + bias) | ~3,000 rpm | ~4,150 rpm | ~5,100 rpm |
| Gear change time (`shift_duration_factor`) | 0.50 s | 0.40 s | 0.20 s |
| 0-50 km/h at a constant 40 % pedal, level road | 8.8 s | 5.6 s | 3.7 s |
| 0-100 km/h at a constant 40 % pedal, level road | 33.9 s | 17.7 s | 11.2 s |

`rpm_scale` multiplies the RPM the fuzzy rules see; the specification's membership functions are unchanged. While
braking the rules see the real RPM, so the gradual downshift is the same in every mode. Eco gives up its early
shifting as the demand goes from 60 to 90 % or the climb from 2 to 5 degrees; otherwise it would not kick down at full
pedal. Full pedal is full
power in every mode. The setup screen shows these numbers for the selected mode, the tachometer has a marker at the
current upshift RPM, and the throttle row shows pedal and resulting engine throttle.

### Findings from the A.5 scenarios (heuristic estimator, development only)

Recorded before the stronger engine and the mode characters; the committed `heuristic_dev*` runs have not been regenerated.

These are observations from the real runs in `outputs/evaluation/heuristic_dev/`; re-check them after the NN
is swapped in.

* All six scenarios run without manual input, are bit-identical for a fixed seed, and had no RPM-limit
  violations, no shift hunting and no upshift while braking in any mode.
* Kick-down responds within a frame or two after the throttle step in all modes. Sport additionally drops to
  2nd and then climbs back (one direction reversal, not counted as hunting).
* Steady cruise at 60 km/h: Eco/Normal settle in 4th (one initial 3->4 shift), Sport stays in 3rd with a higher
  consumption, as intended for the three calibrations.
* **Braking to a stop (after the gradual-downshift change, see design decision 1):** braking from 100 km/h the
  gearbox now steps 4 -> 3 at about 60 km/h, 3 -> 2 at about 39 km/h and 2 -> 1 at about 21 km/h in all three
  modes (each shift lands the engine at about 2,200 RPM), with no standstill reset, no hunting and no upshift
  while braking. Under the light 20 % brake phase Eco does not request a downshift at all (its +15 bias keeps
  the score above -20), Normal/Sport request one but it stays deferred until the lower gear is comfortable.
  Before the change the car stayed in 4th down to 5 km/h and then jumped to 1st.
* Uphill: the single 1st -> 2nd upshift happens at about 4,100 RPM, when engine load is just below the fuzzy
  "heavy" region; no upshift occurs at load >= 70 % on a >= 3 degree gradient.

## Driving application (step A.6)

`python src/main.py` (needs `pygame`; `pip install -r requirements.txt`). Code lives in `src/app/`, `src/ui/` and
`src/audio/`. Everything is drawn procedurally - no image or font assets are required (system fonts are used when
available, pygame's bundled font otherwise).

* `app/session.py` - `DrivingSession`: the headless core of the driving screen (no Pygame import). Owns the
  `Vehicle` on the selected seeded `Road`, the `HybridController` in the selected mode, the two spring-return
  `Pedal`s and the same `SessionRecorder` the evaluation uses. `advance(real_dt)` runs the fixed 1/60 s physics
  with a wall-clock accumulator (at most 6 catch-up steps per frame). Pause freezes physics, pedals, timer and
  statistics; `end()` finalises the recorder and computes the results with `evaluation.metrics.compute_metrics`,
  from the *actual* elapsed time. `reset()` restarts the same setup.
* `app/application.py` - `App`: window, fixed 1280 x 720 canvas scaled/letter-boxed to the window or fullscreen
  (mouse coordinates are mapped back), scene switching, settings persistence, audio manager, main loop.
  `App(headless=True)` uses SDL's dummy drivers (tests, `--headless`).
* `app/scenes.py`, `app/driving_scene.py` - Main menu (Start Driving / Profiles / Settings / Exit, shows the active
  driver), Driver Profiles, Pre-Drive Setup (road, driving mode Eco / Normal / Sport / Adaptive, duration 1-30 min with
  validation, the driver's previous selections prefilled; with Adaptive it shows the mode the network learned), Driving, Results (Drive Again -> setup, Main Menu; shows the driver), Settings (volume,
  mute, fullscreen, km/h-mph; saved to `config/app_settings.json`, invalid file -> defaults).
* `app/profiles.py` - `ProfileStore`: multiple named driver profiles (up to 8; names 1-20 characters, unique
  ignoring case). Each profile keeps its own last pre-drive setup and lifetime totals (drives, distance, fuel,
  driving time), credited when a session ends. Stored in `data/profiles.json` (atomic writes; a missing/corrupt
  file starts empty, invalid entries are skipped). Start Driving without a profile opens the Profiles screen first.
  On the Profiles screen: type a name and CREATE (or Enter), click a row to make it the active driver, RENAME
  SELECTED, DELETE SELECTED (click twice to confirm). Audio/display settings stay global, not per profile.
* `ui/scenery.py`, `ui/car.py` - side-view world: sky, two pre-rendered parallax layers per environment (city
  skyline/buildings/streetlights/signs, highway hills/trees/guardrail/km signs, mountain peaks/forest/pines/rocks),
  the road drawn with its **real elevation** (gradient integrated along the distance; the car tilts with the slope),
  lane markings, rotating wheels, brake lights, headlights when the engine runs.
* `ui/dashboard.py` - speedometer (unit from settings) and tachometer with redline, gear with pending-shift arrow,
  throttle / engine load / fuel level bars, road gradient, instantaneous consumption (L/h and L/100 km when moving),
  the mode badge (in Adaptive: e.g. `SPORT 72` with a purple ring, the mode the network picked and the live style
  score), the NN demand
  estimate, the live fuzzy shift score with the +/-20 thresholds and the resulting request, remaining
  time, engine state pill, PAUSED badge, IGNITION and red END SESSION buttons, and the two independent pedal sliders
  (drag right; spring return at 250 %/s on release; brake above 5 % cuts engine torque in the vehicle model).
* `ui/graphs.py` - Speed / RPM / Gear vs time rendered with matplotlib (Agg) into Pygame surfaces for the results screen.
* `audio/engine_v8.py` - `V8Engine` (the default sound): simulated V8. Each of 8 cylinders releases its own exhaust
  pulse (cross-plane firing order, every combustion slightly different), convolved with real exhaust impulse responses
  from `assets/audio/exhaust/` (open on throttle, muffled off throttle). Adds intake roar, turbo whistle, blow-off
  valve, ignition cut + bang + driveline thump on shifts, overrun crackle, gear whine, rev limiter, road/wind noise.
* `audio/render_process.py` - `V8Process`: renders the V8 in a separate process, because the game loop's use of the
  interpreter lock made in-process rendering drop out; falls back to in-process rendering if the child fails.
* `audio/engine_samples.py` - `SampleEngine`: racing-game style playback of real recordings placed in `assets/audio/`
  (`on_<rpm>.wav|ogg` on-load loops, optional `off_<rpm>.wav|ogg` off-load loops). Each loop is resampled
  continuously by RPM / recorded RPM, neighbouring loops are equal-power cross-faded, on/off banks are blended by
  throttle and load, loop seams are cross-faded automatically.
* `audio/engine_synth.py` - `EngineSynth` (fallback if the exhaust responses are missing; also the starter motor): procedural turbo-4.
  A crank-angle accumulator fires one exhaust-pulse grain per 180 deg (pitch = RPM/30 Hz, gliding continuously);
  pulse strength, brightness and exhaust saturation follow throttle and load; turbo spool whistle, blow-off valve on
  lift, overrun crackles, intake roar, valve noise, tyre/wind noise, starter, start flare, idle hunting, rev limiter,
  shift torque dip and spin-down after switch-off.
* `audio/brake_synth.py` - `BrakeSynth`: tyre sound of hard braking, mixed on top of the engine sound. Starts above 55 %
  brake, full at 95 %, and fades out between 35 and 6 km/h: rubber scrub noise, a quiet unsteady squeal and ABS pulsing, with
  a short bite when the pedal is stabbed. Normal braking stays silent. `LEVEL` in that file sets its loudness.
* `audio/engine_audio.py` - `AudioManager`: picks recordings (if any), the V8 or the fallback synth, streams it to the mixer from a background
  thread (~70 ms blocks, gapless queueing), global volume/mute, pause/unpause. If the mixer cannot be opened the app
  runs silently.

Controls: mouse for the pedals and buttons; **I** ignition on, **O** ignition off, **Esc** pause/resume (pause menu:
Resume, Reset Session, End Session -> Results), **F11** fullscreen toggle. Every session starts at 0 km/h in 1st gear with
the ignition OFF.

Tests: `tests/test_app.py` runs headless (dummy SDL drivers) and covers the pedals, the session rules (ignition, pause,
timer expiry, End button, reset, N/A consumption, gradual braking downshift in-game), units, settings persistence, the
audio synthesis and a scripted walk through every screen of the real `App` with synthetic mouse/keyboard events.

## Neural network and per-profile learning (Track B)

Code lives in `src/neural_network/` (NumPy only, no ML libraries):

| Module | Content |
|---|---|
| `activations.py`, `layers.py`, `losses.py`, `optimizers.py` | ReLU / sigmoid and derivatives, `Dense` layer (He init for ReLU, small Xavier init for the sigmoid output; forward + backprop), MSE + gradient, mini-batch SGD with momentum and optional L2 pull towards reference weights |
| `model.py` | `NeuralNetwork`: 6 -> 16 -> 12 -> 2, input standardisation with training-split statistics, JSON save/load (feature order and normalisation are stored with the weights and checked on load) |
| `trainer.py` | Mini-batch training loop, validation history, early stopping (best weights restored), MAE / MSE / RMSE / R^2 |
| `dataset.py` | Scripted Calm / Normal / Aggressive drivers with a hidden intent, episode generation in the real simulation (parallel), episode-based stratified 70/15/15 split |
| `labels.py` | Labels computed from *observable* driving (hindsight demand, style index) for per-profile learning, and the style calibration |
| `personalization.py` | Per-profile model files, replay buffer, fine-tuning, background `LearningWorker` |

### Two outputs

1. **Demand** (0..100 %) - the driver's current acceleration demand; it is the fuzzy controller's `driver_demand`
   input, exactly as in the specification.
2. **Style** (0 calm .. 1 aggressive) - added for per-profile behaviour. The hybrid controller smooths it
   (exponential moving average, `hybrid.json -> style.ema_time_constant_s`, 8 s, updated only while actually driving)
   and adds `style_bias = score_bias_gain * (1 - 2 * style)` (gain 12) to the fuzzy shift score, on top of the
   Eco/Normal/Sport bias. A calm style (+12) upshifts earlier; an aggressive style (-12) holds gears longer and
   downshifts sooner. The fuzzy controller still makes every shift decision and the safety layer still applies.
   **Mode + style is clipped to the calibrated mode range (-15 .. +15).** Without the clip, Sport (-15) plus an
   aggressive style (-12) held 3rd gear up to the 6,000 RPM limit and hunted 2-3 in the scenario tests. With it,
   the style moves the car inside the envelope that was tuned and tested for the modes: in Normal it has its
   full +/-12 effect, an aggressive driver in Sport gets Sport, a calm driver in Sport gets a softer Sport.

### Adaptive driving mode (the 4th mode)

The driver picks one of four modes on the Pre-Drive Setup screen:

| | Eco / Normal / Sport | Adaptive (session mode `"auto"`) |
|---|---|---|
| Demand (fuzzy input 1) | the **shared base network** (same for every driver) | the **profile's own network** |
| Mode bias | the selected preset (+15 / 0 / -15) | from the driver's learned style (below) |
| Style bias during the drive | **off** (pure preset) | decides the mode |
| Network learns after the drive | yes | yes |

So a fixed mode is driven only by the selected mode, the current conditions (pedals, RPM, load, gradient, brake)
and the shared base network's demand estimate, and behaves the same whoever drives it; Adaptive is the only mode
that uses a profile's personal network and its learned style, and the only one in which the car follows one driver.
The dashboard labels the demand "(NN est.)", or "(pedals)" when the heuristic fallback is in use.
After every drive, whichever mode was used, the profile's network still learns from it (and the results screen
shows this drive's style score, measured after the drive). (The controller can still add the style nudge to a fixed mode, as described above; the offline per-profile
demo uses that, the game does not.) In Adaptive the profile's network chooses between Eco / Normal / Sport itself:

* The fuzzy controller runs its neutral (Normal) calibration and the whole mode bias comes from the smoothed style,
  interpolated through the calibrated mode biases: style <= 0.15 -> Eco (+15), 0.5 -> Normal (0), >= 0.85 -> Sport (-15). The
  car therefore never leaves the envelope the three modes were tuned and safety-tested for.
* The same position also blends the whole mode character (pedal map, upshift RPM, gear-change time), so two drivers
  with the same pedal input get visibly different cars. The full Eco / Sport character is reached at style 0.15 /
  0.85 (`style.full_effect`).
* The mode shown to the driver is the band the style is in (`hybrid.json -> style.auto_mode_thresholds`,
  0.35 / 0.65: below 35 Eco, below 65 Normal, otherwise Sport), with a hysteresis of 0.03 so the badge does not
  flicker on a boundary. The **style score** shown everywhere is `round(style * 100)`.
* Each drive starts in the profile's learned mode (a new profile: Normal 50); during the drive the style keeps
  updating (8 s moving average), so the mode can change live. After the drive the profile's network is fine-tuned
  and the learned score moves (results screen: `<name>'s car: Normal 58 -> Sport 67`).
* Where it is shown: Pre-Drive Setup (with Adaptive selected: learned mode, score, number of drives), dashboard
  badge (live, purple ring + "ADAPTIVE"), results (this drive's score and the before -> after of the learned score;
  shown after every drive, whichever mode was used, because the profile learns from every drive), Profiles screen
  (learned mode, score and eco-sport meter).
* Without a trained network (heuristic estimator) Adaptive drives as Normal.

### Base network (shared starting point)

`generate_dataset.py` drives the real simulation with scripted drivers. Each driver has a hidden intent `D`
that follows random accelerate / cruise / coast / brake / stop segments; the pedal follows
`D * (1 + 0.04 * uphill_deg) + jitter` with a class-specific foot lag and pedal-speed limit (calm 0.7 s / 35 %/s,
normal 0.35 s / 80 %/s, aggressive 0.12 s / 220 %/s). Labels: `demand = D` (0 while braking) and
`style = 0 / 0.5 / 1` for the class. The classes exist only in the training data. 300 episodes x 60 s per class,
recorded at 10 Hz (540,000 samples).

`train_nn.py` trains the network and fits the **style calibration**: the median of a rolling aggressiveness index
(pedal speed, pedal depth, |acceleration|, brake force over a 10 s window) for each synthetic class is mapped to
0 / 0.5 / 1. This is how a real driver's style is put on the same scale later. `evaluate_nn.py` reports the test-split
metrics against the heuristic and against "demand = throttle", plus the per-profile demo below.

Results (`outputs/neural_network/`; test split = 135 unseen episodes, 81,000 samples):

| | MAE | RMSE | R^2 |
|---|---|---|---|
| NN demand | **1.99 %** | **3.15 %** | **0.989** |
| Heuristic placeholder | 3.16 % | 5.99 % | 0.959 |
| "demand = throttle" | 3.44 % | 6.67 % | 0.949 |
| NN style (per sample) | 0.158 | 0.222 | 0.705 |

Averaged over an episode, the style output puts 96.3 % of the test episodes in the right driver class (mean
0.16 / 0.48 / 0.86 for Calm / Normal / Aggressive). Training: batch 128, SGD + momentum 0.9, learning rate 0.01,
best epoch 95 (about 7 min on the development laptop). Batch 128 instead of the specification's 32
because small NumPy operations are slow there; all values are in `config/neural_network.json`. Plots:
`loss_curve.png`, `test_predictions.png`, `test_episodes.png`.

**Per-profile demo** (`evaluate_nn.py`): two new profiles are fine-tuned exactly as in the game, one on five
Calm test drives, one on five Aggressive test drives. Their learned styles move to 0.14 and 0.89. Then both drive
the same scripted scenarios in Adaptive mode with identical pedal inputs:

| Scenario | Calm driver's car | Aggressive driver's car |
|---|---|---|
| Gentle acceleration - mean upshift RPM | 1,383 | 4,744 |
| Steady cruise - average RPM | 1,540 (upshifts to cruise gear) | 2,093 (holds the lower gear) |
| Uphill climb - mean upshift RPM | 4,731 | 5,584 |
| Aggressive acceleration - mean upshift RPM | 5,098 | 5,096 (the calm car turns sporty too: the style updates live) |

### What the style score measures

Four habits over a rolling 10 s window (`labels.py -> style_components`), shown as bars on the results screen:

| Habit | Weight | Calm | Aggressive |
|---|---|---|---|
| Pedal depth | 50 % | light pedal | pedal near the floor |
| Braking force | 25 % | light, early braking | hard, late braking |
| Pedal speed | 15 % | rolls onto the pedal | stabs it |
| Acceleration | 10 % | gentle speed changes | strong speed changes |

Pedal speed is weighted by pedal travel, so a one-frame mouse click counts as a fast press. Acceleration has the
smallest weight because it also depends on the car's mode: the same driver scores nearly the same in every mode.

### Per-profile learning (each driver gets their own car)

* Every profile has its own network in `data/profiles/<profile id>/model.json`. A new profile starts as a copy of
  the base network; its learned style is "not learned yet" and the car behaves neutrally.
* During a drive the session keeps the six features of every physics step. **After the drive** (never while
  driving) the app queues a background job (`LearningWorker`; the results screen stays responsive):
  1. **Labels from what the driver did.** *Hindsight demand*: the mean throttle over the next 1 s (0 while
     braking). A driver who stabs the pedal teaches the network that a small but fast-rising throttle already
     means high demand; a smooth driver teaches the opposite. *Style*: the rolling aggressiveness index, put
     through the base model's calibration. Idle windows fall back to the profile's current style.
  2. Active samples (subsampled to 20 Hz) are appended to the profile's **replay buffer**
     (`replay.npz`, last 10 drives, at most 24,000 samples), so one unusual drive cannot overwrite everything.
  3. The profile network is **fine-tuned** (10 epochs, SGD + momentum) with an **L2 pull towards the base
     weights** (`anchor_lambda`), which keeps it a sensible demand estimator while it adapts.
  4. The profile's **learned style** = the network's mean style output over its replay buffer. It is shown as a
     0-100 score with its automatic mode ("Sport 72") on the Profiles and Pre-Drive Setup screens and on the
     results screen ("This drive: ...", "<name>'s car: before -> after"), and it is the starting style (and so the
     starting mode) of the profile's next drive.
* If the base network is retrained, every profile's network is rebuilt on it from its stored drives at the next
  start (`base_id` in the model file); the number of learned drives does not change.
* Drives with less than 30 s of active driving are not learned from. Deleting a profile deletes its network.
* Without a trained base model (or with `personalization.enabled = false`) nothing is learned.

## Documented design decisions and deviations from the specification

1. **Gradual downshift while braking (team decision, implemented in A.6).** The specification says high
   brake pressure normally means Maintain. To behave like a real automatic, braking suppresses *upshifts*
   (all upshift rules need `brake is low`) and the gearbox steps down one gear at a time as speed falls, so
   the car is in a suitable gear when it stops or re-accelerates. Mechanism: the fuzzy rules D05/D06
   (`brake is medium|high AND rpm is low -> downshift`) request the downshift; because the fuzzy controller
   has no gear input, the safety layer paces it: a downshift requested with the throttle released is deferred
   until the projected RPM in the lower gear is at or below `coast_downshift_max_rpm` (2,200, `vehicle.json`).
   Kick-downs under throttle are unaffected (limited only by the maximum safe RPM). Cooldown (1.2 s) and the
   standstill rule still apply. No engine-braking force is added to the physics; the downshift exists only to
   select the right gear. A pure rule-base solution was rejected because the wide downshift output set makes
   even a weakly firing downshift rule cross the -20 threshold, which would have shifted 2 -> 1 at ~35 km/h
   near 3,600 RPM.
2. **Standstill rule.** Below the standstill speed (5 km/h) with the engine running, the safety
   layer selects 1st gear directly. This is a safety rule, not a fuzzy decision.
3. **Network demand in every mode.** All four game modes take the demand from the trained network. Eco / Normal /
   Sport use the shared base model with the style bias off (`use_style=False`), so they are the same for every
   driver; Adaptive uses the active profile's own network together with its learned style. The pedal heuristic
   (same interface, `predict(features) -> 0..100`, demand
   `(throttle + 0.25 * max(throttle rate, 0)) * (1 - brake/100)`) is only a fallback when no trained model file
   exists. The automated evaluation (`run_automated_evaluation.py`) runs the same way: network demand, style only
   in `"auto"`.
4. **Training-data gearbox.** The offline data generator drives the real vehicle with the hybrid controller
   using the heuristic estimator (it cannot use the NN before the NN exists). It is not a game mode.
5. **Audio.** The engine sound is a real-time simulated V8 played through exhaust impulse responses from engine-sim
   (MIT, see `assets/audio/exhaust/CREDITS.md`). The earlier Honda S2000 loops (CC BY 3.0) are kept in
   `assets/audio/recordings_s2000/`, unused; copy `on_<rpm>.wav` / `off_<rpm>.wav` files into `assets/audio/` to use
   recordings instead of the V8. Use recordings you have the rights to, not audio ripped from commercial games.
6. **Tests** use `unittest` classes (pytest-compatible).
7. **Adaptive driving mode (team decision).** In addition to the specification's Eco / Normal / Sport the driver
   can choose a 4th mode, Adaptive, in which the profile's network picks the mode from the learned driving style
   (see "Adaptive driving mode" above).

## Limitations

* Generic illustrative vehicle; no claim of Nissan accuracy.
* The base NN is trained on synthetic scripted drivers. A profile's network adapts to its driver only through
  the observable-signal labels described above (hindsight demand, style index); there is no ground truth for a
  human's intent, so "what the network learned" is a behavioural fit, not a measured truth.
* A profile learns only between drives; the next drive started while a profile is still training uses its
  previous network.
* Longitudinal dynamics only; no engine braking, tyre slip, ABS or traffic.
