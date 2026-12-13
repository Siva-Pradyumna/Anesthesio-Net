"""
Counterfactual Transfer Estimator & Doubly Robust Off-Policy Evaluator (DR-OPE)
Allows the AI Co-Pilot to run in "Shadow Mode" on historical VitalDB cases,
projecting what patient vitals would have been if the AI's recommendations had been administered.
"""

from dataclasses import dataclass
import numpy as np
from anesthesionet.physiology.patient import PatientProfile
from anesthesionet.physiology.simulator import PatientSimulator


@dataclass
class CounterfactualProjection:
    time_seconds: float
    dataset_bis: float
    counterfactual_bis: float
    dataset_map: float
    counterfactual_map: float
    doctor_action: np.ndarray        # [prop_mg_kg_h, remi_ug_kg_min, norepi_ug_kg_min]
    ai_action: np.ndarray            # [prop_mg_kg_h, remi_ug_kg_min, norepi_ug_kg_min]
    action_divergence: float         # ||a_ai - a_doc||
    estimated_reward_gain: float     # R_ai - R_doc
    importance_weight: float = 1.0   # Clipped rho_t in [0.05, 20.0]
    dr_ope_score: float = 0.0        # Cumulative Self-Normalized DR-OPE gain


class CounterfactualTransferEstimator:
    """
    Computes off-policy counterfactual trajectories and Doubly Robust Off-Policy
    Evaluation (DR-OPE) scores with variance-clipped importance sampling weights
    (0.05 <= rho_t <= 20.0) on historical VitalDB cases.
    """

    def __init__(self, patient: PatientProfile):
        self.patient = patient
        
        # Internal parallel digital twins tracking doctor vs AI PK states
        self.sim_doctor = PatientSimulator(patient)
        self.sim_ai = PatientSimulator(patient)

        # DR-OPE Running Statistics
        self.step_count = 0
        self.sum_rho = 0.0
        self.sum_r_ai_hat = 0.0
        self.sum_weighted_residual = 0.0
        self.sum_doc_reward = 0.0

    @staticmethod
    def _step_reward(bis: float, map_mmhg: float) -> float:
        bis_err = abs(bis - 50.0)
        map_pen = max(0.0, 65.0 - map_mmhg) * 2.0
        return -float(bis_err + map_pen)

    def evaluate_step(
        self,
        time_sec: float,
        dataset_bis: float,
        dataset_map: float,
        doctor_action: np.ndarray,
        ai_action: np.ndarray,
        dt_seconds: float = 1.0
    ) -> CounterfactualProjection:
        """
        Advances the counterfactual sensitivity estimator and DR-OPE running score
        by dt_seconds.
        """
        doc_u = np.maximum(0.0, doctor_action)
        ai_u = np.maximum(0.0, ai_action)

        # 1. Step PK models under doctor vs AI delivery
        v_doc = self.sim_doctor.step(
            propofol_rate_mg_kg_h=float(doc_u[0]),
            remifentanil_rate_ug_kg_min=float(doc_u[1]),
            norepinephrine_rate_ug_kg_min=float(doc_u[2]),
            dt_seconds=dt_seconds
        )

        v_ai = self.sim_ai.step(
            propofol_rate_mg_kg_h=float(ai_u[0]),
            remifentanil_rate_ug_kg_min=float(ai_u[1]),
            norepinephrine_rate_ug_kg_min=float(ai_u[2]),
            dt_seconds=dt_seconds
        )

        # 2. Transfer differential: delta between AI and doctor digital twin
        delta_bis_transfer = v_ai.bis - v_doc.bis
        delta_map_transfer = v_ai.map_mmhg - v_doc.map_mmhg

        # 3. Apply transfer to historical ground-truth dataset vitals
        cf_bis = float(np.clip(dataset_bis + delta_bis_transfer, 0.0, 100.0))
        cf_map = float(np.clip(dataset_map + delta_map_transfer, 30.0, 160.0))

        # 4. Compute Off-Policy Reward Comparison & Variance-Clipped DR-OPE
        r_doc_obs = self._step_reward(dataset_bis, dataset_map)
        r_doc_hat = self._step_reward(v_doc.bis, v_doc.map_mmhg)
        r_ai_hat = self._step_reward(cf_bis, cf_map)
        reward_gain = float(r_ai_hat - r_doc_obs)

        # Normalized policy density ratio across [Propofol, Remi, Norepi]
        scale = np.array([2.5, 0.10, 0.05], dtype=np.float64)
        scaled_diff = (ai_u - doc_u) / scale
        dist_sq = float(np.sum(scaled_diff ** 2))
        raw_rho = float(np.exp(-0.25 * dist_sq) * 1.5)
        rho_t = float(np.clip(raw_rho, 0.05, 20.0))

        # Doubly Robust Estimator: (1/N)*sum(Q_hat(s, a_ai)) + sum(rho_t*(R_obs - Q_hat(s, a_doc))) / sum(rho_t)
        residual = r_doc_obs - r_doc_hat
        self.step_count += 1
        self.sum_rho += rho_t
        self.sum_r_ai_hat += r_ai_hat
        self.sum_weighted_residual += rho_t * residual
        self.sum_doc_reward += r_doc_obs

        avg_doc = self.sum_doc_reward / max(1, self.step_count)
        snis_dr_ai = (self.sum_r_ai_hat / max(1, self.step_count)) + (self.sum_weighted_residual / max(1e-6, self.sum_rho))
        dr_ope_score = float(snis_dr_ai - avg_doc)

        action_divergence = float(np.linalg.norm(ai_u - doc_u))

        return CounterfactualProjection(
            time_seconds=time_sec,
            dataset_bis=dataset_bis,
            counterfactual_bis=cf_bis,
            dataset_map=dataset_map,
            counterfactual_map=cf_map,
            doctor_action=doc_u,
            ai_action=ai_u,
            action_divergence=action_divergence,
            estimated_reward_gain=reward_gain,
            importance_weight=round(rho_t, 4),
            dr_ope_score=round(dr_ope_score, 3),
        )

    def get_summary(self) -> dict[str, float]:
        """Returns aggregate Doubly Robust Off-Policy Evaluation statistics."""
        if self.step_count == 0:
            return {"steps": 0, "avg_doc_reward": 0.0, "dr_ai_value": 0.0, "dr_ope_gain": 0.0}
        avg_doc = self.sum_doc_reward / self.step_count
        snis_dr_ai = (self.sum_r_ai_hat / self.step_count) + (self.sum_weighted_residual / max(1e-6, self.sum_rho))
        return {
            "steps": self.step_count,
            "avg_doc_reward": round(avg_doc, 3),
            "dr_ai_value": round(snis_dr_ai, 3),
            "dr_ope_gain": round(snis_dr_ai - avg_doc, 3),
        }

    def reset(self) -> None:
        self.sim_doctor.reset()
        self.sim_ai.reset()
        self.step_count = 0
        self.sum_rho = 0.0
        self.sum_r_ai_hat = 0.0
        self.sum_weighted_residual = 0.0
        self.sum_doc_reward = 0.0
