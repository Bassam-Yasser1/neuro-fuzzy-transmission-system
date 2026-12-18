"""Longitudinal vehicle model: forces, speed, distance, RPM, engine load and fuel.

One call to :meth:`Vehicle.step` advances the physics by one fixed timestep:

    F_net = F_traction - F_aero - F_rolling - F_grade - F_brake
    a     = F_net / mass
    v     = max(0, v + a*dt)         distance += v_old*dt

Modelling decisions (all documented in the README):

* NO engine braking: with the throttle released the engine delivers zero torque, so
  deceleration comes only from aerodynamic drag, rolling resistance, the service brake
  and (uphill) the grade force.
* Pedal conflict policy: positive engine torque is suppressed while brake pressure is
  above ``torque_cut_brake_percent`` (5 %).
* Engine RPM is coupled to wheel speed through the engaged ratio. At low speed a simple
  torque-converter approximation keeps the engine at idle and lets it rev above the
  coupled speed under throttle until the lock-up speed.
* Speed is clamped at zero (no reverse gear in scope); a stopped car stays stopped
  unless the driving force exceeds rolling resistance (a steep downhill can roll it).
* Gradient is looked up from the road at the distance travelled at the start of the step.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from src.simulation.engine import Engine, IgnitionState
from src.simulation.road import Road
from src.simulation.transmission import Transmission, wheel_rpm
from src.utils.config import VehicleConfig

_STOPPED_EPS_MPS = 1e-6


def _clamp(value: float, low: float, high: float) -> float:
    return min(high, max(low, value))


def _finite(value: float, name: str) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return value


@dataclass(frozen=True, slots=True)
class VehicleState:
    """Immutable snapshot of the vehicle after a physics step."""

    time_s: float
    speed_mps: float
    distance_m: float
    accel_mps2: float
    engine_rpm: float
    engine_load_pct: float
    engine_torque_nm: float
    throttle_request_pct: float   # what the pedal asked for
    throttle_effective_pct: float  # after ignition / brake suppression
    brake_pct: float
    gear: int
    pending_gear: Optional[int]
    shifting: bool
    ignition: IgnitionState
    road_gradient_deg: float
    fuel_flow_lph: float
    fuel_used_l: float
    fuel_level_l: float
    f_traction_n: float
    f_aero_n: float
    f_rolling_n: float
    f_grade_n: float
    f_brake_n: float

    @property
    def speed_kmh(self) -> float:
        return self.speed_mps * 3.6

    @property
    def distance_km(self) -> float:
        return self.distance_m / 1000.0


class Vehicle:
    """Vehicle, engine, transmission and road combined into one fixed-step simulation."""

    def __init__(self, config: VehicleConfig, road) -> None:
        self.cfg = config
        self.road = road
        self.engine = Engine(config.engine, config.fuel)
        self.transmission = Transmission(config.transmission)
        self.dt = config.simulation.timestep_s
        self.reset()

    # ------------------------------------------------------------------ lifecycle
    def reset(self, initial_speed_kmh: float = 0.0, gear: int = 1, engine_running: bool = False) -> VehicleState:
        """Return to a fresh session state (default: stationary, 1st gear, ignition OFF)."""
        self._time = 0.0
        self._speed = max(0.0, _finite(initial_speed_kmh, "initial_speed_kmh")) / 3.6
        self._distance = 0.0
        self._fuel_used = 0.0
        self._accel = 0.0
        self.engine.reset(running=engine_running)
        self.transmission.reset(gear)
        self.throttle_exponent = self.cfg.controls.throttle_response_exponent
        self._state = self._idle_snapshot()
        return self._state

    def _idle_snapshot(self) -> VehicleState:
        running = self.engine.is_running
        rpm = self.cfg.engine.idle_rpm if running else 0.0
        return VehicleState(
            time_s=0.0, speed_mps=self._speed, distance_m=0.0, accel_mps2=0.0,
            engine_rpm=rpm, engine_load_pct=0.0, engine_torque_nm=0.0,
            throttle_request_pct=0.0, throttle_effective_pct=0.0, brake_pct=0.0,
            gear=self.transmission.gear, pending_gear=None, shifting=False,
            ignition=self.engine.state, road_gradient_deg=self.road.gradient_deg_at(0.0),
            fuel_flow_lph=0.0, fuel_used_l=0.0, fuel_level_l=self.cfg.fuel.initial_fuel_l,
            f_traction_n=0.0, f_aero_n=0.0, f_rolling_n=0.0, f_grade_n=0.0, f_brake_n=0.0,
        )

    @property
    def state(self) -> VehicleState:
        return self._state

    # ------------------------------------------------------------------ commands
    def start_engine(self) -> bool:
        return self.engine.request_start()

    def stop_engine(self) -> bool:
        return self.engine.request_stop()

    def request_shift(self, target_gear: int, bypass_cooldown: bool = False) -> bool:
        return self.transmission.request_shift(target_gear, bypass_cooldown)

    def set_character(self, throttle_exponent_factor: float = 1.0, shift_duration_factor: float = 1.0) -> None:
        """Scale the pedal map and the shift duration of ``vehicle.json`` (driving-mode character).

        A shift already in progress keeps the duration it started with."""
        self.throttle_exponent = self.cfg.controls.throttle_response_exponent * throttle_exponent_factor
        self.transmission.shift_duration_s = self.cfg.transmission.shift_duration_s * shift_duration_factor

    def engine_throttle_pct(self, pedal_pct: float) -> float:
        """Engine throttle opening (0..100 %) the current pedal map gives for a pedal position."""
        return 100.0 * _clamp(pedal_pct / 100.0, 0.0, 1.0) ** self.throttle_exponent

    # ------------------------------------------------------------------ helpers for controllers
    def projected_engine_rpm(self, gear: int) -> float:
        """RPM the engine would have at the current speed in ``gear`` (purely wheel-coupled).

        Used by the shift safety layer to reject shifts that would over-rev or lug the engine.
        """
        ratio = self.transmission.total_ratio(gear)
        return wheel_rpm(self._speed, self.cfg.vehicle.wheel_radius_m) * ratio

    def _engine_rpm(self, throttle_fraction: float) -> float:
        if self.engine.state is IgnitionState.OFF:
            return 0.0
        if self.engine.state is IgnitionState.STARTING:
            return self.engine.cranking_rpm()
        tr = self.cfg.transmission
        idle = self.cfg.engine.idle_rpm
        coupled = wheel_rpm(self._speed, self.cfg.vehicle.wheel_radius_m) * self.transmission.effective_total_ratio()
        # Torque-converter approximation: below the lock-up speed the engine may rev
        # above the wheel-coupled speed in proportion to the throttle.
        slip_weight = _clamp(1.0 - self._speed * 3.6 / tr.converter_lockup_speed_kmh, 0.0, 1.0)
        converter = idle + slip_weight * throttle_fraction * (tr.converter_stall_rpm - idle)
        return max(idle, coupled, converter)

    # ------------------------------------------------------------------ physics step
    def step(self, throttle_pct: float, brake_pct: float, dt: Optional[float] = None) -> VehicleState:
        """Advance the simulation by one timestep and return the new state."""
        dt = self.dt if dt is None else _finite(dt, "dt")
        if dt <= 0:
            raise ValueError("dt must be positive")
        throttle_req = _clamp(_finite(throttle_pct, "throttle_pct"), 0.0, 100.0)
        brake = _clamp(_finite(brake_pct, "brake_pct"), 0.0, 100.0)

        veh, env, brk = self.cfg.vehicle, self.cfg.environment, self.cfg.brakes
        v = self._speed

        # 1) ignition and transmission timers
        self.engine.update(dt)
        self.transmission.update(dt)

        # 2) effective throttle: needs a running engine; brake above the threshold cuts torque
        torque_allowed = self.engine.is_running and brake <= brk.torque_cut_brake_percent
        throttle_eff = throttle_req if torque_allowed else 0.0
        # progressive accelerator map (pedal sensitivity); 100 % pedal is still 100 % throttle
        fraction = self.engine_throttle_pct(throttle_eff) / 100.0

        # 3) engine RPM, torque and load
        rpm = self._engine_rpm(fraction)
        torque = self.engine.torque_nm(fraction, rpm)
        load = self.engine.load_pct(torque)

        # 4) forces
        gradient = self.road.gradient_deg_at(self._distance)
        theta = math.radians(gradient)
        ratio = self.transmission.effective_total_ratio()
        f_trac = (torque * self.transmission.torque_factor * ratio
                  * veh.drivetrain_efficiency / veh.wheel_radius_m)
        f_grade = veh.mass_kg * env.gravity_m_s2 * math.sin(theta)
        f_roll_max = veh.rolling_resistance_coeff * veh.mass_kg * env.gravity_m_s2 * math.cos(theta)
        f_drive = f_trac - f_grade
        f_brake_cmd = brake / 100.0 * brk.max_brake_force_n

        if v > _STOPPED_EPS_MPS:
            f_aero = 0.5 * env.air_density_kg_m3 * veh.drag_coefficient * veh.frontal_area_m2 * v * v
            f_roll = f_roll_max
            f_pre = f_drive - f_aero - f_roll
            # The brake can at most bring the car to rest within this step (never reverse it).
            f_stop = max(0.0, f_pre + veh.mass_kg * v / dt)
            f_brake = _clamp(f_brake_cmd, 0.0, f_stop)
            v_next = max(0.0, v + (f_pre - f_brake) / veh.mass_kg * dt)
        else:
            f_aero = 0.0
            # Static friction: the car only starts moving if the driving force beats rolling resistance.
            f_roll = min(max(f_drive, 0.0), f_roll_max)
            f_pre = max(f_drive - f_roll_max, 0.0)
            f_brake = min(f_brake_cmd, f_pre)
            v_next = (f_pre - f_brake) / veh.mass_kg * dt

        accel = (v_next - v) / dt

        # 5) fuel
        fuel_flow = self.engine.fuel_flow_lph(rpm, torque)
        self._fuel_used += fuel_flow / 3600.0 * dt

        # 6) integrate
        self._distance += v * dt
        self._speed = v_next
        self._accel = accel
        self._time += dt

        self._state = VehicleState(
            time_s=self._time, speed_mps=v_next, distance_m=self._distance, accel_mps2=accel,
            engine_rpm=rpm, engine_load_pct=load, engine_torque_nm=torque,
            throttle_request_pct=throttle_req, throttle_effective_pct=throttle_eff, brake_pct=brake,
            gear=self.transmission.gear, pending_gear=self.transmission.pending_gear,
            shifting=self.transmission.shifting, ignition=self.engine.state,
            road_gradient_deg=gradient, fuel_flow_lph=fuel_flow, fuel_used_l=self._fuel_used,
            fuel_level_l=max(0.0, self.cfg.fuel.initial_fuel_l - self._fuel_used),
            f_traction_n=f_trac, f_aero_n=f_aero, f_rolling_n=f_roll, f_grade_n=f_grade, f_brake_n=f_brake,
        )
        return self._state
