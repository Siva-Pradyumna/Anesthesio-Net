"""
Continuous MIMO Neural Actor Policy (MIMO-SAC / Policy Gradient Equivalent)
Pure NumPy 2-hidden-layer MLP actor (8 -> 48 -> 48 -> 3) trained on
AnesthesiaClosedLoopEnv rollouts across diverse allometric patient profiles.
Maintains zero external DL runtime overhead (< 0.15 ms per inference).
"""

from pathlib import Path
import numpy as np
from anesthesionet.physiology.simulator import PatientVitals


DEFAULT_ACTOR_PATH = Path(__file__).resolve().parent.parent / "models" / "mimo_actor.npz"


class ContinuousMIMOActor:
    """
    8-input -> [48, 48] tanh MLP -> 3-drug continuous infusion rate vector:
    [Propofol (mg/kg/h), Remifentanil (ug/kg/min), Norepinephrine (ug/kg/min)]
    """

    OBS_MEAN = np.array([50.0, 80.0, 72.0, 9.0, 2.2, 1.5, 0.02, 0.25], dtype=np.float64)
    OBS_STD = np.array([15.0, 15.0, 12.0, 4.0, 1.2, 1.0, 0.04, 0.35], dtype=np.float64)
    ACT_MAX = np.array([10.0, 0.5, 0.2], dtype=np.float64)

    def __init__(self, weights_path: str | Path | None = None, hidden_dim: int = 48, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.hidden_dim = hidden_dim
        self.weights_path = Path(weights_path) if weights_path else DEFAULT_ACTOR_PATH

        # Xavier initialization
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / 8.0), (8, hidden_dim))
        self.b1 = np.zeros(hidden_dim)
        self.W2 = rng.normal(0.0, np.sqrt(2.0 / hidden_dim), (hidden_dim, hidden_dim))
        self.b2 = np.zeros(hidden_dim)
        self.W3 = rng.normal(0.0, 0.05, (hidden_dim, 3))
        self.b3 = np.array([-0.5, -0.9, -2.2], dtype=np.float64)

        self.is_trained = False
        if self.weights_path.exists():
            self.load(self.weights_path)

    def get_param_vector(self) -> np.ndarray:
        return np.concatenate([
            self.W1.ravel(), self.b1.ravel(),
            self.W2.ravel(), self.b2.ravel(),
            self.W3.ravel(), self.b3.ravel(),
        ])

    def set_param_vector(self, vec: np.ndarray) -> None:
        idx = 0
        for arr_name, shape in [
            ("W1", (8, self.hidden_dim)),
            ("b1", (self.hidden_dim,)),
            ("W2", (self.hidden_dim, self.hidden_dim)),
            ("b2", (self.hidden_dim,)),
            ("W3", (self.hidden_dim, 3)),
            ("b3", (3,)),
        ]:
            size = int(np.prod(shape))
            setattr(self, arr_name, vec[idx : idx + size].reshape(shape).copy())
            idx += size

    def forward(self, obs: np.ndarray) -> np.ndarray:
        """Maps 8D observation vector -> continuous 3-drug rates."""
        x = (np.asarray(obs, dtype=np.float64) - self.OBS_MEAN) / self.OBS_STD
        x = np.clip(x, -4.0, 4.0)
        h1 = np.tanh(x @ self.W1 + self.b1)
        h2 = np.tanh(h1 @ self.W2 + self.b2)
        logits = h2 @ self.W3 + self.b3
        # Smooth sigmoid projection to [0, ACT_MAX]
        sig = 1.0 / (1.0 + np.exp(-np.clip(logits, -10.0, 10.0)))
        return (sig * self.ACT_MAX).astype(np.float32)

    def act(self, vitals: PatientVitals, surgical_stimulus: float = 0.0) -> np.ndarray:
        """Inference entrypoint compatible with FullLifecycleController."""
        obs = np.array([
            float(vitals.bis),
            float(vitals.map_mmhg),
            float(vitals.hr_bpm),
            float(getattr(vitals, "ppv_percent", 9.0)),
            float(vitals.ce_propofol_ug_ml),
            float(vitals.ce_remi_ng_ml),
            float(getattr(vitals, "ce_norepi_ug_kg_min", 0.0)),
            float(surgical_stimulus),
        ], dtype=np.float64)
        return self.forward(obs)

    def save(self, path: str | Path | None = None) -> Path:
        out_path = Path(path) if path else self.weights_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            out_path,
            W1=self.W1, b1=self.b1,
            W2=self.W2, b2=self.b2,
            W3=self.W3, b3=self.b3,
            is_trained=np.array([1]),
        )
        return out_path

    def load(self, path: str | Path | None = None) -> None:
        in_path = Path(path) if path else self.weights_path
        data = np.load(in_path)
        self.W1 = data["W1"]
        self.b1 = data["b1"]
        self.W2 = data["W2"]
        self.b2 = data["b2"]
        self.W3 = data["W3"]
        self.b3 = data["b3"]
        self.is_trained = bool(int(data["is_trained"][0])) if "is_trained" in data else True
