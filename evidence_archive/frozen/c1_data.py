"""Build the isolated C1 training view under the registered delay assumption."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "outputs" / "mainline" / "sp_holdout" / "dataset_sp.npz"
CLEAN = ROOT / "outputs" / "stage1" / "cleaned"
DEFAULT_OUT = ROOT / "outputs" / "c1_round1" / "data.npz"
HOLDOUT = {"PS_001", "PS_009", "PS_017", "PS_029", "PS_034", "PS_036"}
STEP_NS = 15 * 60 * 10**9
DELAY_STEPS = 8
STEPS = 96
OBS = ("p_ac_raw_kw", "poa_raw", "ghi_raw", "t_amb_raw", "wind_speed_raw")
AUDIT_ONLY = ("is_day", "flag_data_gap")
SOURCE_COLUMNS = ("datetime_utc", "capacity_mw", *OBS, *AUDIT_ONLY)
CALENDAR_NAMES = ("sin_hour", "cos_hour", "sin_year", "cos_year", "positive_cos_zenith")
X_NAMES = (*OBS, *(f"available_{name}" for name in OBS), *CALENDAR_NAMES)


def calendar_and_reference(grid_ns):
    """Time and P8 solar geometry using UTC centers, without recorded light data."""
    dates = pd.DatetimeIndex(pd.to_datetime(grid_ns.ravel(), unit="ns", utc=True))
    local = dates.tz_convert("America/Sao_Paulo")
    local_hour = (local.hour.to_numpy() + local.minute.to_numpy() / 60) / 24
    year = (local.day_of_year.to_numpy() - 1 + local_hour) / 365.25
    utc_hour = dates.hour.to_numpy() + dates.minute.to_numpy() / 60.0
    radians = 2 * np.pi * (dates.day_of_year.to_numpy() - 1 + (utc_hour - 12) / 24) / 365.25
    equation_of_time = 229.18 * (
        0.000075
        + 0.001868 * np.cos(radians)
        - 0.032077 * np.sin(radians)
        - 0.014615 * np.cos(2 * radians)
        - 0.040849 * np.sin(2 * radians)
    )
    declination = (
        0.006918
        - 0.399912 * np.cos(radians)
        + 0.070257 * np.sin(radians)
        - 0.006758 * np.cos(2 * radians)
        + 0.000907 * np.sin(2 * radians)
        - 0.002697 * np.cos(3 * radians)
        + 0.001480 * np.sin(3 * radians)
    )
    # The P8 state proxy is at 22.5 S, 48 W.
    latitude = np.deg2rad(-22.5)
    hour_angle = np.deg2rad((60 * utc_hour + equation_of_time - 4 * 48) / 4 - 180)
    daylight = np.clip(
        np.sin(latitude) * np.sin(declination)
        + np.cos(latitude) * np.cos(declination) * np.cos(hour_angle),
        0,
        1,
    )
    calendar = np.stack(
        (
            np.sin(2 * np.pi * local_hour),
            np.cos(2 * np.pi * local_hour),
            np.sin(2 * np.pi * year),
            np.cos(2 * np.pi * year),
            daylight,
        ),
        axis=-1,
    ).astype(np.float32)
    return calendar.reshape(*grid_ns.shape, 5), (0.01 + 0.98 * daylight).astype(
        np.float32
    ).reshape(grid_ns.shape)


def delayed_inputs(frame, issue_ns, cap):
    # Last included center is issue minus two hours. Missing/suspect values
    # are masked and zero-filled without consulting another row.
    history_ns = issue_ns[:, None] + STEP_NS * (
        np.arange(1 - STEPS, 1, dtype=np.int64) - DELAY_STEPS
    )
    future_ns = issue_ns[:, None] + STEP_NS * np.arange(STEPS, dtype=np.int64)
    if np.any(history_ns > issue_ns[:, None] - DELAY_STEPS * STEP_NS):
        raise AssertionError("observation center exceeds the delay cutoff")
    aligned = frame.loc[:, list(OBS)].reindex(history_ns.ravel()).to_numpy(
        dtype=np.float64, copy=True
    )
    p, poa, ghi, temp, wind = aligned.T
    valid = np.stack(
        (
            np.isfinite(p),
            np.isfinite(poa) & (poa >= -1.0) & (poa <= 1500.0),
            np.isfinite(ghi) & (ghi >= -1.0) & (ghi <= 1500.0),
            np.isfinite(temp) & (temp >= -20.0) & (temp <= 60.0),
            np.isfinite(wind) & (wind >= -0.5) & (wind <= 50.0),
        ),
        axis=-1,
    )
    normalized = np.stack(
        (
            np.clip(p / cap, 0.0, 1.05),
            np.maximum(poa, 0.0) / 1000,
            np.maximum(ghi, 0.0) / 1000,
            (temp - 20.0) / 20.0,
            np.maximum(wind, 0.0) / 10.0,
        ),
        axis=-1,
    )
    values = np.where(valid, normalized, 0.0).reshape(*history_ns.shape, len(OBS))
    flags = valid.reshape(*history_ns.shape, len(OBS))
    history_calendar, _ = calendar_and_reference(history_ns)
    future_calendar, reference = calendar_and_reference(future_ns)
    x = np.concatenate((values.astype(np.float32), flags, history_calendar), axis=-1)
    return x, future_calendar, reference


def load_station(station):
    if station in HOLDOUT:
        raise ValueError(f"access to the held-out station {station} was blocked")
    # Filters are applied at the parquet read. Unrequested columns never
    # enter either the feature view or its perturbation tests.
    frame = pd.read_parquet(
        CLEAN / f"{station}.parquet",
        engine="pyarrow",
        columns=list(SOURCE_COLUMNS),
        filters=[("split", "==", "train")],
    )
    times = pd.DatetimeIndex(pd.to_datetime(frame.pop("datetime_utc"), utc=True))
    frame.index = times.as_unit("ns").asi8
    if not frame.index.is_unique:
        raise ValueError(f"duplicate training center for {station}")
    capacities = np.unique(frame["capacity_mw"])
    if len(capacities) != 1 or not np.isfinite(capacities[0]) or capacities[0] <= 0:
        raise ValueError(f"ambiguous training metadata capacity for {station}")
    return frame, float(capacities[0]) * 1000


def verify_perturbation(frame, issue_ns, cap):
    """Each probe tests future and delay-withheld source fields independently."""
    checked = 0
    changed_target = 0
    for single in np.unique(issue_ns[[0, len(issue_ns) // 2, -1]]):
        issue = np.array([single], dtype=np.int64)
        prior_cutoff = single - DELAY_STEPS * STEP_NS
        expected = delayed_inputs(frame, issue, cap)
        unavailable = frame.index > prior_cutoff
        target = (frame.index >= single) & (frame.index < single + STEPS * STEP_NS)
        if not target.any() or prior_cutoff not in frame.index:
            raise AssertionError("perturbation must cover real target and cutoff centers")

        for field in (*OBS, *AUDIT_ONLY):
            altered = frame.copy(deep=True)
            if field in AUDIT_ONLY:
                altered.loc[unavailable, field] = 1 - altered.loc[unavailable, field]
            else:
                replacement = np.where(altered.loc[unavailable, field] == 0, 1.0, 0.0)
                altered.loc[unavailable, field] = replacement
            rebuilt = delayed_inputs(altered, issue, cap)
            if not all(np.array_equal(a, b) for a, b in zip(expected, rebuilt)):
                raise AssertionError(f"unavailable source perturbation reached inputs: {field}")
            if field == OBS[0] and not np.array_equal(
                altered.loc[target, field].to_numpy(), frame.loc[target, field].to_numpy()
            ):
                changed_target += 1
            checked += 1

        # Demonstrate sensitivity to an eligible sensor value at the exact
        # center boundary, independently of the negative controls above.
        altered = frame.copy(deep=True)
        old = altered.loc[prior_cutoff, OBS[0]]
        altered.loc[prior_cutoff, OBS[0]] = 0 if old == cap else cap
        rebuilt = delayed_inputs(altered, issue, cap)
        if expected[0][0, -1, 0] == rebuilt[0][0, -1, 0]:
            raise AssertionError("eligible cutoff positive-control input failed to change")
    return checked, changed_target


def build(path):
    # Explicit whitelist for the original archive. The old model features
    # are discarded, except channel 6 of train_F as the historic score mask.
    with np.load(SOURCE, allow_pickle=False) as source:
        names = source["sites"]
        site = source["train_site"]
        issue = source["train_t"].astype("datetime64[ns]")
        y = source["train_Y"]
        day = (source["train_F"][..., 6] > 0.5).astype(np.bool_)
    station_codes = np.unique(site)
    if len(issue) != 14656 or len(station_codes) != 24:
        raise AssertionError("unexpected source training population")
    if HOLDOUT.intersection(names[station_codes]):
        raise AssertionError("held-out site appears in source training rows")
    if len(np.unique(np.rec.fromarrays((site, issue)))) != len(issue):
        raise AssertionError("duplicate station/issue source row")

    issue_ns = issue.astype(np.int64)
    x = np.empty((len(issue), STEPS, len(X_NAMES)), dtype=np.float32)
    f = np.empty((len(issue), STEPS, len(CALENDAR_NAMES)), dtype=np.float32)
    reference = np.empty(y.shape, dtype=np.float32)
    cap = np.empty(site.shape, dtype=np.float32)
    tests = 0
    target_tests = 0
    for code in station_codes:
        selection = np.flatnonzero(site == code)
        station = str(names[code])
        frame, rating = load_station(station)
        times = issue_ns[selection]
        audited, target_changed = verify_perturbation(frame, np.sort(times), rating)
        if target_changed * (len(OBS) + len(AUDIT_ONLY)) != audited:
            raise AssertionError("AC target-side perturbation did not exercise claimed rows")
        tests += audited
        target_tests += target_changed
        x[selection], f[selection], reference[selection] = delayed_inputs(frame, times, rating)
        cap[selection] = rating

    for key, array in (("x", x), ("f", f), ("reference", reference), ("y", y), ("cap", cap)):
        if not np.all(np.isfinite(array)):
            raise AssertionError(f"nonfinite data in {key}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        np.savez(
            handle,
            x=x,
            f=f,
            reference=reference,
            y=y,
            day=day,
            site=site,
            issue=issue,
            cap=cap,
            kt=np.full((len(issue), 6), np.nan, dtype=np.float32),
        )
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    audit = {
        "n_issues": len(issue),
        "n_sites": len(station_codes),
        "history_center_delay_minutes": 120,
        "perturbation_tests_bitwise_equal": tests,
        "ac_target_changes": target_tests,
        "eligible_boundary_positive_controls": target_tests,
        "observation_available_fractions": {
            field: float(x[:, :, idx + len(OBS)].mean()) for idx, field in enumerate(OBS)
        },
        "x_channels": X_NAMES,
        "f_channels": CALENDAR_NAMES,
        "dc_inputs": "none in the source view or model",
        "nwp_inputs": "none; weather strata supplied separately if available",
        "sha256": digest,
    }
    with path.with_suffix(".audit.json").open("x", encoding="utf-8") as handle:
        json.dump(audit, handle, indent=2)
        handle.write("\n")
    print(json.dumps(audit), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    build(parser.parse_args().out)
