#!/usr/bin/env python3
"""Classify and correct vehicle roles in the released Ultra-AV step3 tables."""

import argparse
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd


ARGO = "Argoverse 2"
MOTION = "Waymo Motion"
PERCEPTION = "Waymo Perception"
SOURCE_FILES = {
    ARGO: "Argoverse/step3.csv",
    MOTION: "Waymo/step3_motion.csv",
    PERCEPTION: "Waymo/step3_perception.csv",
    "CATS ACC": "CATS/step3_ACC.csv",
    "CATS Platoon": "CATS/step3_platoon.csv",
    "CATS UWM": "CATS/step3_UWM.csv",
    "MicroSimACC": "MicroSimACC/step3.csv",
    "Ohio Single": "Ohio/step3_single_vehicle.csv",
    "Ohio Two": "Ohio/step3_two_vehicle.csv",
    "OpenACC ASta": "OpenACC/step3_ASta.csv",
    "OpenACC Casale": "OpenACC/step3_Casale.csv",
    "OpenACC Vicolungo": "OpenACC/step3_Vicolungo.csv",
    "OpenACC ZalaZone": "OpenACC/step3_ZalaZone.csv",
    "Vanderbilt ACC": "Vanderbilt/step3_two_vehicle_ACC.csv",
}
ROLE_FILES = {
    ARGO: "ultraav_argoverse2_roles.csv",
    MOTION: "ultraav_waymo_motion_roles.csv",
}
SIGN_FILE = "other_sources_sign_check.csv"
KEY = "Trajectory_ID"
SCHEMA = [
    KEY, "Time_Index", "ID_LV", "Type_LV", "Pos_LV", "Speed_LV",
    "Acc_LV", "ID_FAV", "Pos_FAV", "Speed_FAV", "Acc_FAV",
    "Spatial_Gap", "Spatial_Headway", "Speed_Diff",
]
KINEMATICS = ["Time_Index", "Speed_FAV", "Speed_LV", "Spatial_Gap"]
POSITION = ["Pos_FAV", "Pos_LV"]
STATS = [
    "category", "k", "r2", "integral_range_m", "jump_count", "rmse_original_m",
    "rmse_reversed_m", "hf_fav", "hf_lv", "fav_smoother", "direction",
    "positions_nonnegative", "repair_candidate", "repair_accepted", "post_k",
    "post_rmse_m", "source_p95_rmse_m",
]
ROLE_COLUMNS = [
    KEY, "n_frames", *("stat_" + name for name in STATS),
    "class", "reason", "type_released", "type_corrected", "action",
]
SIGN_COLUMNS = ["source", "trajectories", "share_opposite_sign"]
ROLE_CLASS = ("consistent", "interchanged", "undetermined")
TYPE = {0: "HV", 1: "AV"}


def source_file(root, source):
    relative = Path(SOURCE_FILES[source])
    direct = root / relative
    if direct.is_file():
        return direct
    nested = direct.parent / "output" / direct.name
    if nested.is_file():
        return nested
    raise FileNotFoundError(f"Missing released table {relative}")


def read_trajectories(path, columns, chunksize=100_000):
    """Keep contiguous trajectories together across read boundaries."""
    seen = set()
    carry = None
    for chunk in pd.read_csv(path, usecols=columns, dtype={KEY: "int64"}, chunksize=chunksize):
        if carry is not None:
            chunk = pd.concat([carry, chunk], ignore_index=True)
        if chunk.empty:
            continue
        ids = chunk[KEY].to_numpy()
        starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
        for start, end in zip(starts[:-1], starts[1:]):
            key = int(ids[start])
            if key in seen:
                raise ValueError(f"{path.name} repeats trajectory {key} in disjoint groups")
            seen.add(key)
            yield key, chunk.iloc[start:end]
        carry = chunk.iloc[starts[-1]:].copy()
    if carry is not None:
        key = int(carry[KEY].iloc[0])
        if key in seen:
            raise ValueError(f"{path.name} repeats trajectory {key} in disjoint groups")
        yield key, carry


def measure(trajectory, position=None):
    time, follower, leader, gap = trajectory.T
    dt = np.diff(time)
    speed_diff = leader - follower
    edge = 0.5 * (speed_diff[:-1] + speed_diff[1:]) * dt
    integral = np.r_[0.0, np.cumsum(edge)]
    spacing = gap - gap[0]
    denominator = np.sum(integral ** 2)
    k = np.sum(integral * spacing) / denominator if denominator > 1e-12 else np.nan
    variance = np.sum((spacing - spacing.mean()) ** 2)
    r2 = 1 - np.sum((spacing - k * integral) ** 2) / variance if variance > 1e-12 else np.nan
    excitation = np.ptp(integral)
    jumps = int((np.abs(np.diff(gap) - edge) > 2).sum())
    valid_fit = np.isfinite(k) and np.isfinite(r2) and r2 >= 0.8
    if excitation < 1:
        category = "UNDETERMINED"
    elif jumps:
        category = "JUMP"
    elif valid_fit and not (0.8 <= k <= 1.2 or -1.2 <= k <= -0.8):
        category = "SCALE_MISMATCH"
    elif valid_fit and k <= -0.8:
        category = "SIGN_REVERSED"
    elif valid_fit and 0.8 <= k <= 1.2:
        category = "CONSISTENT"
    else:
        category = "NOISY"
    result = {
        "category": category, "k": k, "r2": r2, "integral_range_m": excitation,
        "jump_count": jumps, "rmse_original_m": np.sqrt(np.mean((spacing - integral) ** 2)),
        "rmse_reversed_m": np.sqrt(np.mean((spacing + integral) ** 2)),
    }
    if position is None:
        return result
    hf_fav = np.mean(np.diff(follower, n=2) ** 2) if len(follower) > 2 else np.nan
    hf_lv = np.mean(np.diff(leader, n=2) ** 2) if len(leader) > 2 else np.nan
    dt_positive = dt > 0
    derivatives = np.diff(position, axis=0)[dt_positive] / dt[dt_positive, None]
    direction = "AMBIGUOUS"
    nonnegative = False
    if len(derivatives):
        nonnegative = bool((np.median(derivatives, axis=0) >= 0).all())
        if ((derivatives < 0).mean(axis=0) >= 0.9).all():
            direction = "REVERSED"
        elif ((derivatives >= 0).mean(axis=0) >= 0.9).all():
            direction = "NORMAL"
    return dict(result, hf_fav=hf_fav, hf_lv=hf_lv, fav_smoother=hf_fav < hf_lv,
                positions_nonnegative=nonnegative, direction=direction)


def measure_frame(key, frame, explicit_types=False):
    result = measure(frame[KINEMATICS].to_numpy(dtype=float), frame[POSITION].to_numpy(dtype=float))
    types = frame[["Type_LV", "Type_FAV"] if explicit_types else ["Type_LV"]]
    if len(types.drop_duplicates()) != 1:
        raise ValueError(f"Trajectory {key} has changing vehicle types")
    leader_type = TYPE.get(types["Type_LV"].iloc[0])
    follower_type = TYPE.get(types["Type_FAV"].iloc[0]) if explicit_types else "AV"
    pair = f"{follower_type}-{leader_type}" if follower_type and leader_type else ""
    return dict(result, Trajectory_ID=key, n_frames=len(frame), type_released=pair,
                frame_key_duplicates=int(frame["Time_Index"].duplicated().sum()))


def measure_file(path):
    explicit_types = "Type_FAV" in pd.read_csv(path, nrows=0).columns
    columns = [KEY, *KINEMATICS, *POSITION, "Type_LV"]
    if explicit_types:
        columns.append("Type_FAV")
    rows = [measure_frame(key, frame, explicit_types) for key, frame in read_trajectories(path, columns)]
    if not rows:
        empty = pd.DataFrame(columns=[
            KEY, "n_frames", *STATS[:12], "type_released", "frame_key_duplicates",
        ]).astype({"k": float, "r2": float, "rmse_original_m": float, "rmse_reversed_m": float})
        return empty, explicit_types
    return pd.DataFrame(rows).sort_values(KEY, ignore_index=True), explicit_types


def source_decision(measures):
    consistent = measures[measures["category"].eq("CONSISTENT")]
    reversed_ = measures[measures["category"].eq("SIGN_REVERSED")]
    p95 = float(consistent["rmse_original_m"].quantile(0.95))
    pass_fraction = float(reversed_["rmse_reversed_m"].le(p95).mean())
    normal_fraction = float(measures["positions_nonnegative"].mean())
    unavailable = normal_fraction >= 0.95
    qualified = measures[measures["category"].isin(["CONSISTENT", "SIGN_REVERSED"])
                         & measures["direction"].isin(["NORMAL", "REVERSED"])]
    agreement = float(qualified["direction"].eq("REVERSED").eq(
        qualified["category"].eq("SIGN_REVERSED")).mean())
    smooth_consistent = float(consistent["fav_smoother"].mean())
    smooth_reversed = float(reversed_["fav_smoother"].mean())
    difference = abs(smooth_consistent - smooth_reversed)
    failed = []
    if not unavailable and agreement < 0.9:
        failed.append("direction_kinematics_agreement_below_90_percent")
    if not np.isfinite(pass_fraction) or pass_fraction < 0.85:
        failed.append("swapped_RMSE_acceptance_below_85_percent")
    if not np.isfinite(difference) or difference >= 0.15:
        failed.append("smoothness_difference_at_least_15_percentage_points")
    return {
        "action": "EXCLUDE" if failed else "SWAP", "failed_conditions": failed,
        "direction_unavailable": unavailable,
        "published_both_median_position_derivatives_nonnegative_fraction": normal_fraction,
        "direction_kinematics_agreement": agreement, "direction_comparison_episodes": len(qualified),
        "consistent_P95_RMSE_m": p95, "reversed_swapped_RMSE_pass_fraction": pass_fraction,
        "consistent_FAV_smoother_fraction": smooth_consistent,
        "reversed_FAV_smoother_fraction": smooth_reversed,
        "smoothness_difference_percentage_points": 100 * difference,
        "published_episodes": len(measures), "reversed_episodes": len(reversed_),
        "consistent_episodes": len(consistent),
        "original_RMSE_reversed_P50_m": float(reversed_["rmse_original_m"].quantile(0.5)),
        "swapped_RMSE_reversed_P50_m": float(reversed_["rmse_reversed_m"].quantile(0.5)),
        "swapped_RMSE_reversed_P95_m": float(reversed_["rmse_reversed_m"].quantile(0.95)),
    }


def disposition(measures, source, decision, explicit_types=False):
    result = measures.copy()
    p95 = decision["consistent_P95_RMSE_m"]
    direction_available = not decision["direction_unavailable"]
    valid = np.isfinite(result["k"] + result["r2"].astype(float)) & result["r2"].ge(0.8)
    reversed_kin = valid & result["k"].le(-0.8)
    direction_reversed = result["direction"].eq("REVERSED")
    direction_normal = result["direction"].eq("NORMAL")
    contradiction = direction_available & (
        (direction_normal & reversed_kin)
        | (direction_reversed & result["category"].eq("CONSISTENT"))
    )
    jump = result["jump_count"].gt(0)
    source_failed = (decision["action"] == "EXCLUDE") & reversed_kin
    weak = (not direction_available) & result["category"].eq("UNDETERMINED")
    candidate = ~(jump | contradiction | source_failed | weak) & (
        (not direction_available) & reversed_kin
        | (direction_available & direction_reversed
           & result["category"].isin(["CONSISTENT", "UNDETERMINED", "SIGN_REVERSED"]))
    )
    swap_k = -result["k"]
    accepted = candidate & (
        (valid & swap_k.between(0.8, 1.2)) | result["rmse_reversed_m"].le(p95)
    )
    result["repair_candidate"] = candidate
    result["repair_accepted"] = accepted
    result["source_p95_rmse_m"] = p95
    result["post_k"] = result["k"].where(~candidate, swap_k)
    result["post_rmse_m"] = result["rmse_original_m"].where(~candidate, result["rmse_reversed_m"])
    result["legacy_action"] = np.select(
        [jump | contradiction | source_failed | weak, accepted, candidate],
        ["EXCLUDE", "SWAP", "EXCLUDE"], default="KEEP",
    )
    result["legacy_reason"] = np.select(
        [jump, contradiction, source_failed, weak, accepted, candidate],
        ["JUMP_entire_episode", "direction_kinematics_contradiction", "source_H1_gate_failed",
         "UNDETERMINED_direction_unavailable", "REVERSED_accepted",
         "post_swap_kinematics_acceptance_failed"],
        default="kinematics_not_reversed",
    )
    reasons = {
        "JUMP_entire_episode": "edge-jump",
        "direction_kinematics_contradiction": "direction-kinematics-contradiction",
        "source_H1_gate_failed": "source-swap-test-failed",
        "UNDETERMINED_direction_unavailable": "low-excitation-direction-unavailable",
        "REVERSED_accepted": "swap-accepted",
        "post_swap_kinematics_acceptance_failed": "post-swap-test-failed",
        "kinematics_not_reversed": "retain-channels",
    }
    # Apply the Argoverse type rule after the disposition. A legacy exclusion takes precedence.
    argo_positive = result["k"].gt(0) & result["r2"].ge(0.8) & result["category"].isin(
        ["CONSISTENT", "SCALE_MISMATCH"])
    keep = result["legacy_action"].eq("KEEP")
    argo_unknown = keep & ~argo_positive if source == ARGO else keep & False
    keep = keep & ~argo_unknown
    result["reason"] = result["legacy_reason"].map(reasons)
    result.loc[argo_unknown, "reason"] = (
        "argo-" + result.loc[argo_unknown, "category"].str.lower().str.replace("_", "-", regex=False)
    )
    result["class"] = np.select([accepted, keep], ["interchanged", "consistent"], default="undetermined")
    result["action"] = np.select([accepted, keep], ["swap", "keep"], default="exclude")
    if explicit_types:
        pair = result["type_released"].str.split("-")
        corrected = pair.str[::-1].str.join("-")
        result["type_corrected"] = np.select([accepted, keep], [corrected, result["type_released"]], default="excluded")
    elif source == ARGO:
        result["type_corrected"] = np.select([accepted, keep], ["AV-HV", "HV-AV"], default="excluded")
    else:
        result["type_corrected"] = np.select([accepted, keep], ["HV-AV", "AV-HV"], default="excluded")
    return result


def write_csv(frame, path, float_format="%.12e"):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        frame.to_csv(temporary, index=False, float_format=float_format, lineterminator="\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def affected_roles(paths):
    argo, argo_explicit = measure_file(paths[ARGO])
    motion, motion_explicit = measure_file(paths[MOTION])
    perception, _ = measure_file(paths[PERCEPTION])
    decision_argo = source_decision(argo)
    # The published Waymo baseline pooled its Motion and Perception tables.
    # Only Motion receives the decision.
    decision_waymo = source_decision(pd.concat([motion, perception], ignore_index=True))
    return {
        ARGO: disposition(argo, ARGO, decision_argo, argo_explicit),
        MOTION: disposition(motion, MOTION, decision_waymo, motion_explicit),
    }, {ARGO: decision_argo, MOTION: decision_waymo}, perception


def roles(data, out):
    paths = {source: source_file(data, source) for source in SOURCE_FILES}
    tables, decisions, perception = affected_roles(paths)
    for source, table in tables.items():
        columns = table.rename(columns={key: "stat_" + key for key in STATS})
        write_csv(columns[ROLE_COLUMNS], out / ROLE_FILES[source])

    sign_check = []
    ids_by_source = {source: table[KEY].tolist() for source, table in tables.items()}
    for source in sorted(paths.keys() - ROLE_FILES.keys()):
        if source == PERCEPTION:
            ids = perception[KEY].tolist()
            reversed_count = int(perception["category"].eq("SIGN_REVERSED").sum())
        else:
            ids = []
            reversed_count = 0
            for key, frame in read_trajectories(paths[source], [KEY, *KINEMATICS]):
                ids.append(key)
                stats = measure(frame[KINEMATICS].to_numpy(dtype=float))
                reversed_count += stats["category"] == "SIGN_REVERSED"
        share = reversed_count / len(ids) if ids else np.nan
        sign_check.append({"source": source, "trajectories": len(ids), "share_opposite_sign": share})
        ids_by_source[source] = ids
    sign_check = pd.DataFrame(sign_check, columns=SIGN_COLUMNS)
    write_csv(sign_check, out / SIGN_FILE)
    return tables, decisions, sign_check, ids_by_source


def correct_frame(frame, table, keep_undetermined):
    lookup = table.set_index(KEY)
    actions = frame[KEY].map(lookup["action"])
    if actions.isna().any():
        raise ValueError("A trajectory is missing its role decision")
    if not keep_undetermined:
        frame = frame.loc[actions.ne("exclude")].copy()
    swap = frame[KEY].map(lookup["action"]).eq("swap")
    for follower, leader in (("Speed_FAV", "Speed_LV"), ("Acc_FAV", "Acc_LV"), ("ID_FAV", "ID_LV")):
        frame.loc[swap, [follower, leader]] = frame.loc[swap, [leader, follower]].to_numpy(copy=True)
    # The upstream cumulative trapezoid followed by subtracting the first position
    # is equivalent to starting a new cumulative sum at zero for each trajectory.
    for _, group in frame.loc[swap].groupby(KEY, sort=False):
        speeds = group["Speed_FAV"].to_numpy()
        position = np.r_[0.0, np.cumsum(0.1 * (speeds[1:] + speeds[:-1]) / 2)]
        frame.loc[group.index, "Pos_FAV"] = position
        frame.loc[group.index, "Pos_LV"] = position + group["Spatial_Headway"].to_numpy()
    frame.loc[swap, "Speed_Diff"] = frame.loc[swap, "Speed_LV"] - frame.loc[swap, "Speed_FAV"]

    types = frame[KEY].map(lookup["type_corrected"])
    type_code = {"AV": 1, "HV": 0}
    frame["Type_LV"] = types.str[-2:].map(type_code).astype("Int64")
    frame["Type_FAV"] = types.str[:2].map(type_code).astype("Int64")
    columns = [*SCHEMA, "Type_FAV"]
    if keep_undetermined:
        frame["role_class"] = frame[KEY].map(lookup["class"])
        columns.append("role_class")
    return frame[columns]


def correct(data, out, keep_undetermined=False):
    paths = {source: source_file(data, source) for source in SOURCE_FILES}
    destinations = {source: out / name for source, name in SOURCE_FILES.items()}
    input_files = {path.resolve() for path in paths.values()}
    if any(path.resolve() in input_files for path in destinations.values()):
        raise ValueError("Select an output folder separate from the input tables")
    tables, _, _ = affected_roles(paths)
    for source, path in paths.items():
        dest = destinations[source]
        if source in tables:
            frame = pd.read_csv(path, float_precision="round_trip")
            fixed = correct_frame(frame, tables[source], keep_undetermined)
            write_csv(fixed, dest, float_format="%.17g")
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("roles", "correct"):
        command = commands.add_parser(name)
        command.add_argument("--data", type=Path, required=True, help="directory with the Ultra-AV step3 tables")
        command.add_argument("--out", type=Path, required=True, help="directory to write")
        if name == "correct":
            command.add_argument("--keep-undetermined", action="store_true")
    args = parser.parse_args()
    try:
        if args.command == "roles":
            roles(args.data, args.out)
        else:
            correct(args.data, args.out, args.keep_undetermined)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
