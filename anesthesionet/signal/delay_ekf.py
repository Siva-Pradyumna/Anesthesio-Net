"""
Action-Delay Rollback Extended Kalman Filter (EKF)
Reconstructs true present physiological state under stochastic hospital network
latencies (200 ms - 3000 ms) by rolling back to delayed observation timestamps,
assimilating clean BIS/MAP measurements, and propagating forward along the
recorded infusion action history.
"""

from collections import deque
from dataclasses import dataclass
import numpy as np

from anesthesionet.physiology.patient import PatientProfile
from anesthesionet.physiology.synergy import PharmacodynamicSynergy


@dataclass
class DelayCompensatedState:
    current_time_sec: float
    observation_time_sec: float
    latency_sec: float
    ce_propofol_est: float
    ce_remi_est: float
    estimated_bis: float
    estimated_map: float
    was_rolled_back: bool
    innovation_bis: float
    innovation_map: float


class ActionDelayEKF:
    """
    4-state Extended Kalman Filter with action-delay rollback buffer.
    State x = [Ce_prop (ug/mL), Ce_remi (ng/mL), bis_bias, map_bias]^T
    """

    def __init__(
        self,
        patient: PatientProfile,
        max_buffer_seconds: float = 15.0,
        process_noise_diag: tuple[float, float, float, float] = (0.008, 0.006, 0.25, 0.35),
        meas_noise_diag: tuple[float, float] = (2.25, 4.0),
    ):
        self.patient = patient
        self.synergy = PharmacodynamicSynergy()
        self.max_buffer_seconds = max_buffer_seconds

        # State vector: [Ce_prop, Ce_remi, bis_bias, map_bias]
        self.x = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([0.05, 0.05, 4.0, 9.0]).astype(np.float64)
        self.Q_rate = np.diag(process_noise_diag).astype(np.float64)
        self.R = np.diag(meas_noise_diag).astype(np.float64)

        self.last_time_sec = 0.0
        # Rolling histories for rollback: (time_sec, action_3d) and (time_sec, x, P)
        self.action_history: deque[tuple[float, np.ndarray]] = deque(maxlen=600)
        self.state_history: deque[tuple[float, np.ndarray, np.ndarray]] = deque(maxlen=600)
        self.state_history.append((0.0, self.x.copy(), self.P.copy()))

    def _predict_measurement(self, x: np.ndarray) -> np.ndarray:
        """Maps EKF state x -> predicted [BIS, MAP]."""
        ce_p = float(np.clip(x[0], 0.0, 15.0))
        ce_r = float(np.clip(x[1], 0.0, 20.0))
        bis_raw = self.synergy.compute_bis(ce_p, ce_r)
        bis_pred = float(np.clip(bis_raw + x[2], 0.0, 100.0))

        # Simplified coupled MAP prediction around patient baseline
        prop_drop = 22.0 * (ce_p ** 1.6) / (2.8 ** 1.6 + ce_p ** 1.6 + 1e-6)
        remi_drop = 6.0 * (ce_r ** 1.4) / (3.0 ** 1.4 + ce_r ** 1.4 + 1e-6)
        map_pred = float(np.clip(self.patient.baseline_map - prop_drop - remi_drop + x[3], 25.0, 175.0))
        return np.array([bis_pred, map_pred], dtype=np.float64)

    def _compute_jacobian_H(self, x: np.ndarray) -> np.ndarray:
        """Finite-difference observation Jacobian H (2 x 4)."""
        eps = 1e-3
        h0 = self._predict_measurement(x)
        H = np.zeros((2, 4), dtype=np.float64)
        for i in range(4):
            xp = x.copy()
            xp[i] += eps
            H[:, i] = (self._predict_measurement(xp) - h0) / eps
        return H

    def _step_dynamics(
        self,
        x: np.ndarray,
        P: np.ndarray,
        action: np.ndarray,
        dt: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Advances state x and covariance P by dt seconds under action u."""
        if dt <= 1e-6:
            return x, P

        prop_rate = float(max(0.0, action[0]))
        remi_rate = float(max(0.0, action[1]))
        norepi_rate = float(max(0.0, action[2]))

        # First-order biophase + equilibration dynamics calibrated to steady-state gains
        # 4.0 mg/kg/h prop -> ~2.2 ug/mL Ce; 0.15 ug/kg/min remi -> ~1.5 ng/mL Ce
        tau_p = 42.0
        tau_r = 30.0
        target_ce_p = 0.55 * prop_rate
        target_ce_r = 10.0 * remi_rate

        alpha_p = 1.0 - np.exp(-dt / tau_p)
        alpha_r = 1.0 - np.exp(-dt / tau_r)

        x_next = x.copy()
        x_next[0] = np.clip(x[0] + alpha_p * (target_ce_p - x[0]), 0.0, 15.0)
        x_next[1] = np.clip(x[1] + alpha_r * (target_ce_r - x[1]), 0.0, 20.0)
        # MAP bias nudged upward slowly when vasopressor is infusing, biases gently mean-revert
        x_next[2] = np.clip(x[2] * np.exp(-dt / 120.0), -25.0, 25.0)
        x_next[3] = np.clip((x[3] + 25.0 * norepi_rate * (dt / 60.0)) * np.exp(-dt / 90.0), -35.0, 35.0)

        F = np.diag([
            1.0 - alpha_p,
            1.0 - alpha_r,
            float(np.exp(-dt / 120.0)),
            float(np.exp(-dt / 90.0)),
        ])
        P_next = F @ P @ F.T + self.Q_rate * dt
        return x_next, P_next

    def record_action(self, time_sec: float, action: np.ndarray) -> None:
        """Stores dispatched pump control command and advances state snapshot."""
        u = np.array(action, dtype=np.float64).copy()
        self.action_history.append((float(time_sec), u))

        dt = max(0.0, float(time_sec) - self.last_time_sec)
        if dt > 0.0:
            self.x, self.P = self._step_dynamics(self.x, self.P, u, dt)
            self.last_time_sec = float(time_sec)
            self.state_history.append((float(time_sec), self.x.copy(), self.P.copy()))

    def _lookup_action_at(self, t_sec: float) -> np.ndarray:
        """Finds most recent action active at or before t_sec."""
        best = np.zeros(3, dtype=np.float64)
        for ts, u in self.action_history:
            if ts <= t_sec + 1e-6:
                best = u
            else:
                break
        return best

    def _find_nearest_snapshot(self, obs_time_sec: float) -> tuple[float, np.ndarray, np.ndarray]:
        """Finds stored snapshot at or just before obs_time_sec."""
        best = self.state_history[0]
        for snap in self.state_history:
            if snap[0] <= obs_time_sec + 1e-6:
                best = snap
            else:
                break
        return best[0], best[1].copy(), best[2].copy()

    def ingest_observation(
        self,
        obs_time_sec: float,
        current_time_sec: float,
        observed_bis: float,
        observed_map: float,
        is_artifact: bool = False,
    ) -> DelayCompensatedState:
        """
        Assimilates a potentially delayed observation (obs_time_sec <= current_time_sec).
        Performs rollback to obs_time_sec, EKF measurement update, and forward
        ODE propagation to current_time_sec along recorded action history.
        """
        obs_t = float(obs_time_sec)
        curr_t = max(float(current_time_sec), obs_t)
        latency = max(0.0, curr_t - obs_t)
        was_rolled_back = latency > 0.05

        # 1. Rollback to snapshot near obs_time_sec
        snap_t, x_roll, P_roll = self._find_nearest_snapshot(obs_t)
        if obs_t > snap_t:
            u_mid = self._lookup_action_at(snap_t)
            x_roll, P_roll = self._step_dynamics(x_roll, P_roll, u_mid, obs_t - snap_t)

        # 2. EKF Measurement Update at obs_time_sec (skip if signal is corrupted artifact)
        z = np.array([float(observed_bis), float(observed_map)], dtype=np.float64)
        y_pred_at_obs = self._predict_measurement(x_roll)
        innovation = z - y_pred_at_obs

        if not is_artifact:
            H = self._compute_jacobian_H(x_roll)
            S = H @ P_roll @ H.T + self.R
            K = P_roll @ H.T @ np.linalg.inv(S)
            x_roll = x_roll + K @ innovation
            x_roll[0] = np.clip(x_roll[0], 0.0, 15.0)
            x_roll[1] = np.clip(x_roll[1], 0.0, 20.0)
            x_roll[2] = np.clip(x_roll[2], -25.0, 25.0)
            x_roll[3] = np.clip(x_roll[3], -35.0, 35.0)
            I_KH = np.eye(4) - K @ H
            P_roll = I_KH @ P_roll @ I_KH.T + K @ self.R @ K.T

        # 3. Forward ODE propagation from obs_time_sec -> current_time_sec
        x_fwd, P_fwd = x_roll.copy(), P_roll.copy()
        t_cursor = obs_t

        # Step through actions between obs_t and curr_t
        subsequent_actions = [(ts, u) for ts, u in self.action_history if obs_t < ts <= curr_t]
        for ts, u in subsequent_actions:
            dt_seg = ts - t_cursor
            if dt_seg > 1e-6:
                u_active = self._lookup_action_at(t_cursor)
                x_fwd, P_fwd = self._step_dynamics(x_fwd, P_fwd, u_active, dt_seg)
                t_cursor = ts

        if curr_t > t_cursor + 1e-6:
            u_tail = self._lookup_action_at(t_cursor)
            x_fwd, P_fwd = self._step_dynamics(x_fwd, P_fwd, u_tail, curr_t - t_cursor)

        self.x = x_fwd
        self.P = P_fwd
        self.last_time_sec = curr_t
        self.state_history.append((curr_t, self.x.copy(), self.P.copy()))

        y_now = self._predict_measurement(self.x)
        return DelayCompensatedState(
            current_time_sec=curr_t,
            observation_time_sec=obs_t,
            latency_sec=round(latency, 3),
            ce_propofol_est=round(float(self.x[0]), 3),
            ce_remi_est=round(float(self.x[1]), 3),
            estimated_bis=round(float(y_now[0]), 2),
            estimated_map=round(float(y_now[1]), 2),
            was_rolled_back=was_rolled_back,
            innovation_bis=round(float(innovation[0]), 2),
            innovation_map=round(float(innovation[1]), 2),
        )

    def reset(self) -> None:
        """Resets filter state and delay history."""
        self.x = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([0.05, 0.05, 4.0, 9.0]).astype(np.float64)
        self.last_time_sec = 0.0
        self.action_history.clear()
        self.state_history.clear()
        self.state_history.append((0.0, self.x.copy(), self.P.copy()))
