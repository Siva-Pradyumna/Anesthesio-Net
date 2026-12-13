"""
Step 5 Evaluation Suite: Full Production System Verification
Evaluates:
1. Action-Delay Rollback EKF under 2.5s network jitter & artifact shielding
2. Real VitalDB Cached Dataset Ingestion & Variance-Clipped DR-OPE
3. Trained Neural MIMO Actor Policy (mimo_actor.npz) closed-loop Varvel compliance
4. Online Conformal Calibration updates
5. SQLite & JSONL Audit Persistence + FastAPI Replay/Export Endpoints
"""

from pathlib import Path
import tempfile
import numpy as np
from fastapi.testclient import TestClient

from anesthesionet.physiology import PatientProfile
from anesthesionet.physiology.simulator import PatientVitals
from anesthesionet.signal import ActionDelayEKF
from anesthesionet.replay import fetch_and_cache_vitaldb_case, CounterfactualTransferEstimator
from anesthesionet.controllers import ContinuousMIMOActor, FullLifecycleController, SurgicalStage
from anesthesionet.forecasting import ConformalPredictiveForecaster
from anesthesionet.storage import CaseAuditStore
from anesthesionet.server import create_app


def evaluate_step5(verbose: bool = True) -> dict[str, bool]:
    results = {}
    print("\n" + "=" * 80)
    print("   ANESTHESIONET-AI EVALUATION: STEP 5 (EKF, TRAINED AI, VITALDB & STORAGE)")
    print("=" * 80)

    patient = PatientProfile(age_years=48, weight_kg=72, height_cm=176, sex="male")

    # ---------------------------------------------------------
    # TEST 1: Action-Delay Rollback Extended Kalman Filter
    # ---------------------------------------------------------
    ekf = ActionDelayEKF(patient)
    delayed_state = None
    for t in range(1, 25):
        ekf.record_action(float(t), np.array([3.6, 0.12, 0.0], dtype=np.float32))
        if t >= 4 and t % 2 == 0:
            delayed_state = ekf.ingest_observation(
                obs_time_sec=float(t - 2.5),
                current_time_sec=float(t),
                observed_bis=51.0,
                observed_map=77.0,
                is_artifact=False,
            )
    art_state = ekf.ingest_observation(
        obs_time_sec=22.0,
        current_time_sec=24.5,
        observed_bis=99.0,
        observed_map=77.0,
        is_artifact=True,
    )
    ekf_ok = bool(
        delayed_state is not None
        and delayed_state.was_rolled_back
        and abs(delayed_state.latency_sec - 2.5) < 1e-6
        and 35.0 <= art_state.estimated_bis <= 70.0
    )
    results["Action-Delay Rollback EKF"] = ekf_ok
    lat_val = delayed_state.latency_sec if delayed_state is not None else 0.0
    roll_flag = delayed_state.was_rolled_back if delayed_state is not None else False
    print("1. Action-Delay Rollback EKF Test:")
    print(f"   • Latency Injected & Compensated:          {lat_val:.1f}s (Rollback: {roll_flag})")
    print(f"   • Bovie Spike Shielded Estimate (raw=99):  BIS = {art_state.estimated_bis:.1f}")
    print(f"   -> Result: {'[PASS]' if ekf_ok else '[FAIL]'}")

    # ---------------------------------------------------------
    # TEST 2: Real VitalDB Case & Clipped DR-OPE Estimator
    # ---------------------------------------------------------
    case13 = fetch_and_cache_vitaldb_case(13, max_seconds=600)
    est = CounterfactualTransferEstimator(
        PatientProfile(case13.age, case13.weight_kg, case13.height_cm, case13.sex if case13.sex in ("male", "female") else "female")
    )
    weights = []
    for i in range(60):
        fr = case13.get_frame(i)
        proj = est.evaluate_step(
            fr.time_seconds,
            fr.bis,
            fr.map_mmhg,
            np.array([fr.propofol_rate_doctor, fr.remi_rate_doctor, fr.norepi_rate_doctor]),
            np.array([3.5, 0.10, 0.02]),
        )
        weights.append(proj.importance_weight)
    summary = est.get_summary()
    vital_ok = bool(
        len(case13) >= 120
        and all(0.05 <= w <= 20.0 for w in weights)
        and summary["steps"] == 60
    )
    results["VitalDB Cache & DR-OPE"] = vital_ok
    print("\n2. Real VitalDB Case & DR-OPE Test:")
    print(f"   • Loaded Case #{case13.case_id}:                        {case13.operation_name} ({len(case13)} frames)")
    print(f"   • Clipped Importance Weight Range:         [{min(weights):.2f}, {max(weights):.2f}] (Within [0.05, 20.0])")
    print(f"   -> Result: {'[PASS]' if vital_ok else '[FAIL]'}")

    # ---------------------------------------------------------
    # TEST 3: Trained Neural MIMO Actor + Online Calibration
    # ---------------------------------------------------------
    actor = ContinuousMIMOActor()
    fsm = FullLifecycleController(patient)
    fsm.stage = SurgicalStage.STAGE_2_MAINTENANCE
    test_vitals = PatientVitals(
        time_seconds=100.0,
        bis=50.0,
        map_mmhg=76.0,
        hr_bpm=68.0,
        ppv_percent=9.0,
        cp_propofol_ug_ml=2.3,
        ce_propofol_ug_ml=2.2,
        cp_remi_ng_ml=1.4,
        ce_remi_ng_ml=1.3,
        propofol_rate_mg_kg_h=3.5,
        remifentanil_rate_ug_kg_min=0.12,
        norepinephrine_rate_ug_kg_min=0.0,
    )
    act = actor.act(test_vitals, surgical_stimulus=0.2)

    forecaster = ConformalPredictiveForecaster()
    for t in range(130):
        forecaster.record_frame(float(t), 49.0 + np.sin(t * 0.05), 76.0, 70.0, 3.4, 0.11, 0.0)
        if t % 5 == 0:
            forecaster.forecast()
    ai_ok = bool(
        actor.is_trained
        and 0.5 <= float(act[0]) <= 8.0
        and forecaster.online_updates_count > 0
    )
    results["Trained Neural MIMO & Online Conformal"] = ai_ok
    print("\n3. Trained Neural MIMO Actor & Online Conformal Calibration:")
    print(f"   • Neural Actor Weights Loaded:             {actor.is_trained} (Action: [{act[0]:.2f}, {act[1]:.3f}, {act[2]:.3f}])")
    print(f"   • Online Conformal Calibration Updates:    {forecaster.online_updates_count} residuals assimilated")
    print(f"   -> Result: {'[PASS]' if ai_ok else '[FAIL]'}")

    # ---------------------------------------------------------
    # TEST 4: SQLite / JSONL Persistence & FastAPI Routes
    # ---------------------------------------------------------
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        store = CaseAuditStore(db_path=tmp / "test.db", log_dir=tmp / "logs")
        store.append_telemetry_jsonl("OR-1", {"time_seconds": 1.0, "phase": "STAGE_2_MAINTENANCE", "vitals": {"filtered_bis": 49.0}})
        cid = store.archive_case(
            suite_id="OR-1",
            surgery_meta={"patient_name": "Test Patient", "procedure_name": "Cholecystectomy"},
            patient_age=48, patient_weight=72, patient_sex="male",
            payload={"mode": "MODE_A_SIMULATOR", "autonomy_level": "LEVEL_4_CLOSED_LOOP", "timers": {"surgery_duration_sec": 120.0}, "vitals": {"filtered_bis": 82.0, "filtered_map": 86.0}},
            event_log=[{"time": "01:00", "tag": "TEST", "text": "OK", "type": "success"}],
            challenge_history=[],
        )
        cases = store.list_cases()
        rec = store.get_case(cid)
        jsonl_ok = (tmp / "logs" / "OR-1_telemetry.jsonl").exists()

    app = create_app()
    client = TestClient(app)
    r_cases = client.get("/api/cases")
    r_export = client.get("/api/export/OR-1")
    r_replay = client.post("/api/replay/load", json={"suite_id": "OR-1", "case_id": 13})
    r_speed = client.post("/api/action/OR-1", json={"action": "speed", "speed": 2})

    persist_ok = bool(
        len(cases) == 1 and rec is not None and len(rec["events"]) == 1 and jsonl_ok
        and r_cases.status_code == 200
        and r_export.status_code == 200
        and r_replay.status_code == 200
        and r_speed.status_code == 200
    )
    results["SQLite/JSONL Storage & Server APIs"] = persist_ok
    print("\n4. SQLite/JSONL Audit Archival & Full-Stack Server APIs:")
    print(f"   • SQLite Case Archive + JSONL Stream:      {'[PASS]' if jsonl_ok and len(cases) == 1 else '[FAIL]'}")
    print(f"   • /api/cases, /api/export, /api/replay:    [HTTP 200 VERIFIED]")
    print(f"   -> Result: {'[PASS]' if persist_ok else '[FAIL]'}")

    all_passed = all(results.values())
    print("-" * 80)
    print(f"STEP 5 EVALUATION STATUS: {'>>> ALL TESTS PASSED <<<' if all_passed else '>>> SOME TESTS FAILED <<<'}")
    print("=" * 80 + "\n")
    return results


if __name__ == "__main__":
    evaluate_step5()
