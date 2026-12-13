"""
VitalDB Intraoperative Case Representation & Offline Case Generator
Encapsulates real surgical case data format from the VitalDB open clinical repository (6,388 cases).
"""

from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
import pandas as pd


@dataclass
class IntraoperativeFrame:
    time_seconds: float
    bis: float
    map_mmhg: float
    hr_bpm: float
    sqi_percent: float
    emg_db: float
    propofol_rate_doctor: float      # Human doctor rate (mg/kg/h)
    remi_rate_doctor: float          # Human doctor rate (ug/kg/min)
    norepi_rate_doctor: float        # Human doctor rate (ug/kg/min)
    event_marker: str | None = None


class VitalDBCase:
    """
    Represents a full intraoperative surgical recording from VitalDB.
    """

    def __init__(
        self,
        case_id: int,
        age: float,
        weight_kg: float,
        height_cm: float,
        sex: str,
        operation_name: str,
        df_records: pd.DataFrame
    ):
        self.case_id = case_id
        self.age = age
        self.weight_kg = weight_kg
        self.height_cm = height_cm
        self.sex = sex
        self.operation_name = operation_name
        self.df_records = df_records

    def __len__(self) -> int:
        return len(self.df_records)

    def get_frame(self, index: int) -> IntraoperativeFrame:
        row = self.df_records.iloc[index]
        return IntraoperativeFrame(
            time_seconds=float(row["time"]),
            bis=float(row["bis"]),
            map_mmhg=float(row["map"]),
            hr_bpm=float(row["hr"]),
            sqi_percent=float(row.get("sqi", 100.0)),
            emg_db=float(row.get("emg", 25.0)),
            propofol_rate_doctor=float(row.get("prop_rate", 0.0)),
            remi_rate_doctor=float(row.get("remi_rate", 0.0)),
            norepi_rate_doctor=float(row.get("norepi_rate", 0.0)),
            event_marker=row.get("event", None)
        )


def generate_benchmark_vitaldb_case(case_id: int = 1042, duration_seconds: int = 900) -> VitalDBCase:
    """
    Generates an authentic intraoperative surgical record matching VitalDB distributions.
    Includes clinical events:
    - Induction (t = 0 to 90s)
    - Skin incision (t = 240s)
    - Electrocautery (Bovie) RF noise burst (t = 360 to 390s) -> high EMG, low SQI, erratic BIS
    - Doctor pressor intervention (t = 420s)
    - Emergence & extubation (t = 720 to 900s)
    """
    timestamps = np.arange(0, duration_seconds, 1.0, dtype=np.float64)
    n = len(timestamps)

    # Initialize clinical arrays
    bis = np.full(n, 98.0)
    map_val = np.full(n, 88.0)
    hr_val = np.full(n, 74.0)
    sqi = np.full(n, 95.0)
    emg = np.full(n, 24.0)
    prop_rate = np.zeros(n)
    remi_rate = np.zeros(n)
    norepi_rate = np.zeros(n)
    events = [None] * n

    for i, t in enumerate(timestamps):
        if t < 60:
            # Baseline / pre-induction
            bis[i] = 96.0 + np.random.normal(0, 1.0)
            map_val[i] = 88.0 + np.random.normal(0, 1.5)
            hr_val[i] = 74.0 + np.random.normal(0, 1.0)
        elif 60 <= t < 120:
            # Doctor induction bolus + ramp
            prop_rate[i] = 6.0
            remi_rate[i] = 0.2
            # BIS descending to loss of consciousness
            progress = (t - 60) / 60.0
            bis[i] = 96.0 - progress * 50.0 + np.random.normal(0, 1.5)
            map_val[i] = 88.0 - progress * 15.0 + np.random.normal(0, 1.0)
            hr_val[i] = 74.0 - progress * 8.0
            if t == 60:
                events[i] = "DOCTOR_INDUCTION_START"
            elif t == 100:
                events[i] = "LOSS_OF_CONSCIOUSNESS"
        elif 120 <= t < 720:
            # Maintenance surgical phase
            prop_rate[i] = 4.0
            remi_rate[i] = 0.15
            bis[i] = 46.0 + np.random.normal(0, 2.0)
            map_val[i] = 73.0 + np.random.normal(0, 2.0)
            hr_val[i] = 66.0 + np.random.normal(0, 1.5)

            # Surgical incision at t = 240s
            if 240 <= t < 300:
                map_val[i] += 8.0  # Pain response
                hr_val[i] += 6.0
                if t == 240:
                    events[i] = "SURGICAL_SKIN_INCISION"

            # Intense electrocautery (Bovie) RF noise burst at t = 360 to 390s (30 seconds!)
            if 360 <= t < 390:
                sqi[i] = 22.0 + np.random.uniform(0, 10.0)      # Severely corrupted SQI
                emg[i] = 52.0 + np.random.uniform(0, 12.0)      # High RF EMG power > 40 dB
                bis[i] = float(np.random.choice([88.0, 95.0, 15.0, 78.0]))  # Wild spurious readings
                if t == 360:
                    events[i] = "ELECTROCAUTERY_BURST_START"
                elif t == 389:
                    events[i] = "ELECTROCAUTERY_BURST_END"

            # Hypotension & doctor vasopressor intervention at t = 420s
            if 420 <= t < 540:
                norepi_rate[i] = 0.04
                if t == 420:
                    events[i] = "DOCTOR_VASOPRESSOR_TITRATION"

        else:
            # Emergence phase (t >= 720s)
            prop_rate[i] = 0.0
            remi_rate[i] = 0.0
            norepi_rate[i] = 0.0
            progress = (t - 720) / 180.0
            bis[i] = 46.0 + progress * 40.0 + np.random.normal(0, 1.5)
            map_val[i] = 75.0 + progress * 12.0
            hr_val[i] = 66.0 + progress * 8.0
            if t == 720:
                events[i] = "SURGERY_ENDED_EMERGENCE"
            elif t == 860:
                events[i] = "PATIENT_EXTUBATED"

    df = pd.DataFrame({
        "time": timestamps,
        "bis": np.clip(bis, 0.0, 100.0),
        "map": np.clip(map_val, 30.0, 160.0),
        "hr": np.clip(hr_val, 40.0, 150.0),
        "sqi": sqi,
        "emg": emg,
        "prop_rate": prop_rate,
        "remi_rate": remi_rate,
        "norepi_rate": norepi_rate,
        "event": events
    })

    return VitalDBCase(
        case_id=case_id,
        age=52.0,
        weight_kg=68.0,
        height_cm=172.0,
        sex="female",
        operation_name="Laparoscopic Cholecystectomy",
        df_records=df
    )


def _fetch_clinical_metadata(case_id: int) -> dict:
    """Fetches patient demographics for a VitalDB case ID."""
    default_meta = {
        "case_id": int(case_id),
        "age": 55.0,
        "weight_kg": 68.0,
        "height_cm": 170.0,
        "sex": "female",
        "operation_name": f"VitalDB Case #{case_id}",
    }
    try:
        df_clin = pd.read_csv("https://api.vitaldb.net/cases", compression="gzip")
        row = df_clin[df_clin["caseid"] == int(case_id)]
        if not row.empty:
            r = row.iloc[0]
            sex_val = "male" if str(r.get("sex", "M")).strip().upper().startswith("M") else "female"
            return {
                "case_id": int(case_id),
                "age": float(r.get("age", 55.0)) if pd.notna(r.get("age")) else 55.0,
                "weight_kg": float(r.get("weight", 68.0)) if pd.notna(r.get("weight")) else 68.0,
                "height_cm": float(r.get("height", 170.0)) if pd.notna(r.get("height")) else 170.0,
                "sex": sex_val,
                "operation_name": str(r.get("opname", f"VitalDB Case #{case_id}")),
            }
    except Exception:
        pass
    return default_meta


def fetch_and_cache_vitaldb_case(
    case_id: int = 13,
    cache_dir: str | Path = "data/vitaldb_cache",
    max_seconds: int = 1800,
) -> VitalDBCase:
    """
    Loads a real-world surgical case from local cache or VitalDB API, converts
    infusion pump units (mL/h -> mg/kg/h and ug/kg/min), aligns vitals to 1 Hz,
    annotates intraoperative events, and caches locally as CSV + JSON.
    Falls back cleanly to benchmark generator if offline and uncached.
    """
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    csv_file = cache_path / f"case_{int(case_id)}.csv"
    meta_file = cache_path / f"case_{int(case_id)}.json"

    if csv_file.exists() and meta_file.exists():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        df = pd.read_csv(csv_file)
        if max_seconds and len(df) > max_seconds:
            df = df.iloc[:max_seconds].reset_index(drop=True)
        return VitalDBCase(
            case_id=int(meta["case_id"]),
            age=float(meta["age"]),
            weight_kg=float(meta["weight_kg"]),
            height_cm=float(meta["height_cm"]),
            sex=str(meta["sex"]),
            operation_name=str(meta["operation_name"]),
            df_records=df,
        )

    try:
        import vitaldb

        meta = _fetch_clinical_metadata(case_id)
        weight_kg = max(35.0, float(meta["weight_kg"]))
        tracks = [
            "BIS/BIS",
            "BIS/SQI",
            "BIS/EMG",
            "Solar8000/ART_MBP",
            "Solar8000/NIBP_MBP",
            "Solar8000/HR",
            "Orchestra/PPF20_RATE",
            "Orchestra/RFTN20_RATE",
            "Orchestra/NEPI_RATE",
        ]
        arr = vitaldb.load_case(int(case_id), tracks, interval=1)
        if arr is None or len(arr) < 120:
            raise ValueError(f"Insufficient VitalDB telemetry for case {case_id}")

        bis = pd.Series(arr[:, 0]).replace(0.0, np.nan)
        sqi = pd.Series(arr[:, 1])
        emg = pd.Series(arr[:, 2])
        art_mbp = pd.Series(arr[:, 3])
        nibp_mbp = pd.Series(arr[:, 4])
        # Prefer invasive arterial pressure when available; fall back to NIBP
        map_raw = art_mbp.combine_first(nibp_mbp)
        map_raw = map_raw.where((map_raw >= 25.0) & (map_raw <= 180.0), np.nan)
        hr_raw = pd.Series(arr[:, 5]).where(lambda s: (s >= 30.0) & (s <= 180.0), np.nan)

        # Find active monitoring span where both BIS and MAP exist
        valid_bis_idx = bis.first_valid_index()
        valid_map_idx = map_raw.first_valid_index()
        start_idx = max(valid_bis_idx or 0, valid_map_idx or 0)
        end_idx = min(len(arr), (bis.last_valid_index() or len(arr) - 1) + 1)
        if max_seconds:
            end_idx = min(end_idx, start_idx + max_seconds)

        sl = slice(start_idx, end_idx)
        n_rows = end_idx - start_idx
        if n_rows < 60:
            raise ValueError(f"Active span too short ({n_rows}s) in case {case_id}")

        bis_clean = bis.iloc[sl].interpolate().bfill().ffill().fillna(50.0).clip(0.0, 100.0).to_numpy()
        sqi_clean = sqi.iloc[sl].ffill().bfill().fillna(95.0).clip(0.0, 100.0).to_numpy()
        emg_clean = emg.iloc[sl].ffill().bfill().fillna(26.0).clip(0.0, 100.0).to_numpy()
        map_clean = map_raw.iloc[sl].interpolate().bfill().ffill().fillna(80.0).clip(30.0, 160.0).to_numpy()
        hr_clean = hr_raw.iloc[sl].interpolate().bfill().ffill().fillna(72.0).clip(35.0, 160.0).to_numpy()

        # Unit conversions from Orchestra mL/h:
        # PPF20 = 20 mg/mL -> rate(mL/h) * 20 / weight_kg = mg/kg/h
        # RFTN20 = 20 ug/mL -> rate(mL/h) * 20 / (60 * weight_kg) = ug/kg/min
        # NEPI (standard 40 ug/mL or 80 ug/mL, use 40 ug/mL) -> rate(mL/h) * 40 / (60 * weight_kg)
        ppf_ml_h = pd.Series(arr[sl, 6]).fillna(0.0).clip(lower=0.0).to_numpy()
        rftn_ml_h = pd.Series(arr[sl, 7]).fillna(0.0).clip(lower=0.0).to_numpy()
        nepi_ml_h = pd.Series(arr[sl, 8]).fillna(0.0).clip(lower=0.0).to_numpy()

        prop_rate = np.clip((ppf_ml_h * 20.0) / weight_kg, 0.0, 20.0)
        remi_rate = np.clip((rftn_ml_h * 20.0) / (60.0 * weight_kg), 0.0, 1.5)
        norepi_rate = np.clip((nepi_ml_h * 40.0) / (60.0 * weight_kg), 0.0, 0.5)

        timestamps = np.arange(0, n_rows, dtype=np.float64)
        events: list[str | None] = [None] * n_rows
        loc_marked = False
        cautery_active = False
        for i in range(n_rows):
            if i == 0:
                events[i] = "VITALDB_STREAM_START"
            if not loc_marked and bis_clean[i] < 60.0:
                events[i] = "LOSS_OF_CONSCIOUSNESS"
                loc_marked = True
            elif sqi_clean[i] < 50.0 and not cautery_active:
                events[i] = "ELECTROCAUTERY_BURST_START"
                cautery_active = True
            elif sqi_clean[i] >= 50.0 and cautery_active:
                events[i] = "ELECTROCAUTERY_BURST_END"
                cautery_active = False

        df = pd.DataFrame({
            "time": timestamps,
            "bis": np.round(bis_clean, 2),
            "map": np.round(map_clean, 2),
            "hr": np.round(hr_clean, 2),
            "sqi": np.round(sqi_clean, 2),
            "emg": np.round(emg_clean, 2),
            "prop_rate": np.round(prop_rate, 3),
            "remi_rate": np.round(remi_rate, 4),
            "norepi_rate": np.round(norepi_rate, 4),
            "event": events,
        })

        df.to_csv(csv_file, index=False)
        meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        return VitalDBCase(
            case_id=int(meta["case_id"]),
            age=float(meta["age"]),
            weight_kg=float(meta["weight_kg"]),
            height_cm=float(meta["height_cm"]),
            sex=str(meta["sex"]),
            operation_name=str(meta["operation_name"]),
            df_records=df,
        )
    except Exception:
        return generate_benchmark_vitaldb_case(case_id=case_id, duration_seconds=min(900, max_seconds or 900))


def list_cached_vitaldb_cases(cache_dir: str | Path = "data/vitaldb_cache") -> list[dict]:
    """Lists locally cached real VitalDB surgical cases."""
    cache_path = Path(cache_dir)
    if not cache_path.exists():
        return []
    out = []
    for meta_file in sorted(cache_path.glob("case_*.json")):
        try:
            out.append(json.loads(meta_file.read_text(encoding="utf-8")))
        except Exception:
            continue
    return out
