"""
Unit & Integration Tests for Step 5 Production Completion:
- Action-Delay Rollback Extended Kalman Filter
- Real VitalDB Cached Loader & Clipped DR-OPE
- Trained Continuous MIMO Neural Actor & Online Conformal Calibration
- SQLite / JSONL Audit Storage & Mode B / Export Endpoints
"""

import sys
from pathlib import Path
import tempfile
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from fastapi.testclient import TestClient

from anesthesionet.physiology import PatientProfile
from anesthesionet.physiology.simulator import PatientVitals
from anesthesionet.signal import ActionDelayEKF
from anesthesionet.replay import fetch_and_cache_vitaldb_case, CounterfactualTransferEstimator
from anesthesionet.controllers import ContinuousMIMOActor
from anesthesionet.forecasting import ConformalPredictiveForecaster
from anesthesionet.storage import CaseAuditStore
from anesthesionet.server import create_app


def test_action_delay_ekf():
    patient = PatientProfile(age_years=48, weight_kg=72, height_cm=176, sex="male")
    ekf = ActionDelayEKF(patient)
    for t in range(1, 21):
        ekf.record_action(float(t), np.array([4.0, 0.12, 0.0], dtype=np.float32))
        if t >= 3 and t % 2 == 0:
            ekf.ingest_observation(obs_time_sec=float(t - 1.5), current_time_sec=float(t), observed_bis=52.0, observed_map=79.0)
    out = ekf.ingest_observation(obs_time_sec=17.5, current_time_sec=20.0, observed_bis=52.0, observed_map=79.0)
    assert out.was_rolled_back
    assert abs(out.latency_sec - 2.5) < 1e-6
    # Artifact rejection should preserve plausible BIS rather than jumping to 99
    art = ekf.ingest_observation(obs_time_sec=18.5, current_time_sec=21.0, observed_bis=99.0, observed_map=79.0, is_artifact=True)
    assert art.estimated_bis < 75.0


def test_vitaldb_cache_and_drope():
    case = fetch_and_cache_vitaldb_case(13, max_seconds=300)
    assert len(case) == 300
    est = CounterfactualTransferEstimator(PatientProfile(case.age, case.weight_kg, case.height_cm, "female"))
    for i in range(30):
        fr = case.get_frame(i)
        proj = est.evaluate_step(
            fr.time_seconds, fr.bis, fr.map_mmhg,
            np.array([fr.propofol_rate_doctor, fr.remi_rate_doctor, fr.norepi_rate_doctor]),
            np.array([3.6, 0.11, 0.02]),
        )
        assert 0.05 <= proj.importance_weight <= 20.0
    assert est.get_summary()["steps"] == 30


def test_trained_mimo_actor_and_online_conformal():
    actor = ContinuousMIMOActor()
    assert actor.is_trained
    v = PatientVitals(
        time_seconds=60.0,
        bis=50.0,
        map_mmhg=78.0,
        hr_bpm=70.0,
        ppv_percent=9.0,
        cp_propofol_ug_ml=2.3,
        ce_propofol_ug_ml=2.2,
        cp_remi_ng_ml=1.4,
        ce_remi_ng_ml=1.3,
        propofol_rate_mg_kg_h=3.5,
        remifentanil_rate_ug_kg_min=0.12,
        norepinephrine_rate_ug_kg_min=0.0,
    )
    act = actor.act(v, surgical_stimulus=0.3)
    assert act.shape == (3,)
    assert 0.0 <= act[0] <= 10.0

    fc = ConformalPredictiveForecaster()
    for t in range(100):
        fc.record_frame(float(t), 50.0, 76.0, 70.0, 3.5, 0.12, 0.0)
        if t % 5 == 0:
            fc.forecast()
    assert fc.online_updates_count > 0


def test_storage_and_server_endpoints():
    with tempfile.TemporaryDirectory() as tmpdir:
        store = CaseAuditStore(db_path=Path(tmpdir) / "cases.db", log_dir=Path(tmpdir) / "logs")
        store.append_telemetry_jsonl("OR-1", {"time_seconds": 2.0, "phase": "STAGE_2_MAINTENANCE"})
        cid = store.archive_case(
            suite_id="OR-1",
            surgery_meta={"patient_name": "Test", "procedure_name": "Demo"},
            patient_age=48, patient_weight=72, patient_sex="male",
            payload={"mode": "MODE_A_SIMULATOR", "autonomy_level": "LEVEL_4_CLOSED_LOOP", "timers": {}, "vitals": {}},
            event_log=[],
            challenge_history=[],
        )
        assert store.get_case(cid) is not None

    client = TestClient(create_app())
    assert client.get("/api/cases").status_code == 200
    assert client.get("/api/export/OR-1").status_code == 200
    resp = client.post("/api/replay/load", json={"suite_id": "OR-2", "case_id": 16})
    assert resp.status_code == 200
    assert resp.json()["case"]["case_id"] == 16


if __name__ == "__main__":
    test_action_delay_ekf()
    test_vitaldb_cache_and_drope()
    test_trained_mimo_actor_and_online_conformal()
    test_storage_and_server_endpoints()
    print("All Step 5 advanced module unit tests passed successfully!")
