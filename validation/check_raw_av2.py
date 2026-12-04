#!/usr/bin/env python3
"""Check Ultra-AV's Argoverse extraction against raw public AV2 val scenarios."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import difflib
import hashlib
import importlib
from importlib.util import find_spec
from importlib import metadata
from http.client import HTTPException
import json
import os
from pathlib import Path
import random
import re
import signal
import subprocess
import sys
import tempfile
import time
import warnings
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import urlopen
import xml.etree.ElementTree as ET


HASHES = {
    "CF_extraction.py": "a8f4a694888a420bedcb1a6f2499434911d65dacd3bb103ce16686d6c3a3dbd1",
    "data_transformation.py": "56cdf5a68b2f79965355e4306095e6a2c079055192db94dcdd95456610416ad0",
    "data_cleaning.py": "3c399eb8eb6bf2ecb0a05fcd07c1239007ae5839f0c1dfcde3dfd574e985b9fe",
}
PREFIX = "datasets/av2/motion-forecasting/val/"
SEED = 20261203
BATCH_SIZE = 24
PAIR_TARGET = 300
MAX_SCENARIOS = 12_000
MAX_MINUTES = 150
PAIR_FILE = "raw_av2_check_pairs.csv"
SUMMARY_FILE = "raw_av2_check_summary.csv"
TRUTH = ("channels_correct", "channels_interchanged", "unresolved")
STAGES = ("before_step4", "after_step4")
TRACE_COLUMNS = ("scenario_slot", "raw_timestep", "track_lv", "track_fav", "axis_x", "axis_y")
RAW_STATE = ["position_x", "position_y", "velocity_x", "velocity_y"]
PAIR_COLUMNS = [
    "stage", "pair_id", "segment_id", "n_frames", "av_channel", "truth",
    "leader_projection_sign_share", "partner_median_longitudinal_offset_m",
    "partner_offset_sign_share", "partner_position", "av_direction_frames",
    "follower_direction_frames", "same_travel_direction_share", "axis_orientation",
    "passed_step4", "negative_step4_integral", "rule_class", "rule_reason",
]


class BucketUnavailable(Exception):
    pass


class TimeLimit(Exception):
    pass


def remaining(deadline):
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise TimeLimit("Raw validation time limit reached")
    return seconds


@contextmanager
def enforce_deadline(deadline):
    # Stop an in-progress batch on the runner. Only fully processed batches contribute.
    def alarm(_signum, _frame):
        raise TimeLimit("Raw validation time limit reached")

    previous = signal.signal(signal.SIGALRM, alarm)
    try:
        signal.setitimer(signal.ITIMER_REAL, remaining(deadline))
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


class PublicBucket:
    def __init__(self, deadline):
        self.deadline = deadline
        self.host = "https://argoverse.s3.amazonaws.com"

    def request(self, suffix, read):
        message = "Region redirect could not be resolved"
        for attempt in range(4):
            try:
                with urlopen(self.host + suffix, timeout=min(20, remaining(self.deadline))) as response:
                    return read(response)
            except HTTPError as error:
                region = error.headers.get("x-amz-bucket-region", "")
                if error.code in (301, 307, 400) and re.fullmatch(r"[a-z0-9-]+", region):
                    host = f"https://argoverse.s3.{region}.amazonaws.com"
                    if host != self.host:
                        self.host = host
                        continue
                message = f"HTTP {error.code} {error.reason}"
                if error.code < 500 and error.code not in (408, 429):
                    raise BucketUnavailable(message) from error
            except (URLError, OSError, HTTPException) as error:
                message = f"{type(error).__name__}: {error}"
            if attempt < 3:
                time.sleep(min(2 ** attempt / 2, remaining(self.deadline)))
        raise BucketUnavailable(f"Public Argoverse bucket request failed after retries: {message}")

    def list_ids(self):
        query = {"list-type": "2", "prefix": PREFIX, "delimiter": "/", "max-keys": "1000"}
        ids = set()
        tokens = set()
        while True:
            page = self.request("/?" + urlencode(query), lambda response: response.read())
            try:
                root = ET.fromstring(page)
            except ET.ParseError as error:
                raise BucketUnavailable(f"Invalid S3 ListObjectsV2 XML: {error}") from error
            for entry in root.findall("{*}CommonPrefixes/{*}Prefix"):
                name = (entry.text or "")[len(PREFIX):].rstrip("/")
                if re.fullmatch(r"[a-zA-Z0-9-]+", name):
                    ids.add(name)
            if root.findtext("{*}IsTruncated") != "true":
                break
            token = root.findtext("{*}NextContinuationToken")
            if not token or token in tokens:
                raise BucketUnavailable("Invalid S3 ListObjectsV2 continuation token")
            tokens.add(token)
            query["continuation-token"] = token
        if not ids:
            raise BucketUnavailable("S3 listed no scenario directories in the AV2 val split")
        ordered = sorted(ids)
        random.Random(SEED).shuffle(ordered)
        return ordered

    def download(self, scenario_id, directory):
        key = f"{PREFIX}{scenario_id}/scenario_{scenario_id}.parquet"
        path = directory / f"scenario_{scenario_id}.parquet"

        def copy(response):
            total = 0
            with path.open("wb") as file:
                while True:
                    remaining(self.deadline)
                    block = response.read(64 * 1024)
                    if not block:
                        break
                    file.write(block)
                    total += len(block)
            length = response.headers.get("Content-Length")
            if length is not None and total != int(length):
                raise HTTPException(f"Truncated scenario download ({total} of {length} bytes)")
            return path

        return self.request("/" + quote(key, safe="/"), copy)


def verify_upstream(directory):
    for name, expected in HASHES.items():
        file = directory / name
        actual = hashlib.sha256(file.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"{name} SHA-256 mismatch (expected {expected}, found {actual})")


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Could not locate unique upstream adapter anchor {old.splitlines()[0]!r}")
    return source.replace(old, new, 1)


def prepare_upstream(original, adapted, diff_path):
    """Make I/O-only copies with side observers and an empty-extraction CSV header."""
    verify_upstream(original)
    adapted.mkdir(parents=True, exist_ok=True)
    diffs = []
    for name in HASHES:
        upstream = (original / name).read_text(encoding="utf-8")
        code = upstream
        if name == "CF_extraction.py":
            split = code.index("def Argo2_extract_cf_traj(")
            preceding, code = code[:split], code[split:]
            code = replace_once(code, "                          relative_diff_threshold=0.2):",
                                "                          relative_diff_threshold=0.2,\n"
                                "                          observe_row=None, observe_step4=None):")
            end_rows = "            new_rows.append(new_row)\n\n    # Create DataFrame from the filtered data\n"
            code = replace_once(code, end_rows, "            new_rows.append(new_row)\n"
                                "            if observe_row is not None:\n"
                                "                observe_row(traj_id, row['Time_Index'], row[f'ID_{av_idx}'],\n"
                                "                            row[f'ID_{nearest_idx}'], av_directions[traj_id][1])\n\n"
                                "    # Create DataFrame from the filtered data\n")
            code = replace_once(code, "    df = pd.DataFrame(new_rows)\n    df = df.reset_index(drop=True)",
                                "    df = pd.DataFrame(new_rows, columns=['Trajectory_ID', 'leader_speed',\n"
                                "        'follower_speed', 'leader_x', 'leader_y', 'follower_x', 'follower_y'])\n"
                                "    df = df.reset_index(drop=True)")
            selection = ("    traj_to_remove_relative = grouped[grouped['Relative_Diff'] > "
                         "relative_diff_threshold].index\n\n"
                         "    df = df[~df['Trajectory_ID'].isin(traj_to_remove_relative)]\n\n")
            code = replace_once(code, selection, selection.replace("\n\n    df =", "\n"
                                "    if observe_step4 is not None:\n"
                                "        observe_step4(df.drop(columns=['Space_Gap', 'Speed_Diff']),\n"
                                "                      grouped['Speed_Diff_Mean'].lt(0),\n"
                                "                      traj_to_remove_relative.copy())\n\n    df ="))
            code = preceding + code
        elif name == "data_cleaning.py":
            code = replace_once(code, "fill_end, update_time=True):",
                                "fill_end, update_time=True, observe_rows=None):")
            code = replace_once(code, "    df.drop(indices_to_remove, inplace=True)\n    df = df.reset_index(drop=True)",
                                "    df.drop(indices_to_remove, inplace=True)\n"
                                "    input_rows = df.index.to_numpy(copy=True) if observe_rows is not None else None\n"
                                "    df = df.reset_index(drop=True)")
            csv_anchor = "    df['Trajectory_ID'] = df['Trajectory_ID'].map(Trajectory_ID_mapping)\n\n"
            code = replace_once(code, csv_anchor, csv_anchor + "    if observe_rows is not None:\n"
                                "        observe_rows(input_rows[df.index.get_level_values(-1).to_numpy()])\n\n")
        (adapted / name).write_text(code, encoding="utf-8")
        diffs.extend(difflib.unified_diff(
            upstream.splitlines(keepends=True), code.splitlines(keepends=True),
            fromfile=f"a/Code/{name}", tofile=f"b/Code/{name}",
        ))
    diff_path.parent.mkdir(parents=True, exist_ok=True)
    diff_path.write_text("".join(diffs), encoding="utf-8")


def dependencies(target, deadline, info):
    """Install missing imports and a pandas version with the upstream groupby behavior."""
    target.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(target))
    packages = {
        "numpy": "numpy", "pandas": "pandas>=2.1,<3", "pyarrow": "pyarrow",
        "sklearn": "scikit-learn", "matplotlib": "matplotlib",
        "tensorflow": "tensorflow-cpu", "geopy": "geopy",
    }
    requested = [package for module, package in packages.items() if find_spec(module) is None]
    if packages["pandas"] not in requested:
        version = tuple(map(int, metadata.version("pandas").split(".")[:2]))
        if not (2, 1) <= version < (3, 0):
            requested.append(packages["pandas"])
    info["pip_install_requested"] = requested
    if requested:
        command = [
            sys.executable, "-B", "-m", "pip", "install", "--target", str(target),
            "--upgrade", "--no-cache-dir", "--disable-pip-version-check", "--retries", "2",
            "--timeout", "20", *requested,
        ]
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                timeout=remaining(deadline), check=False)
        if result.returncode:
            raise RuntimeError(f"Runtime dependency installation failed:\n{result.stdout[-3000:]}")
        importlib.invalidate_caches()
    info["pip_installed"] = requested


def load_libraries(adapted):
    global np, pd, correction
    import numpy as np
    import pandas as pd

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import correct_ultraav as correction

    sys.path.insert(0, str(adapted))
    warnings.filterwarnings("ignore", category=FutureWarning,
                            module=r"^(CF_extraction|data_cleaning|data_transformation)$")
    return importlib.import_module("CF_extraction")


def signed_projection(displacement, velocity):
    norm = np.linalg.norm(velocity, axis=1)
    result = np.full(len(norm), np.nan)
    return np.divide(np.sum(displacement * velocity, axis=1), norm, out=result, where=norm > 0)


def raw_projections(trace, paths):
    pieces = []
    for slot, selected in trace.groupby("scenario_slot", sort=False):
        path = paths[slot]
        raw = pd.read_parquet(path, columns=["timestep", "track_id", *RAW_STATE])
        raw = raw.set_index(["timestep", "track_id"], verify_integrity=True)
        part = selected.copy()
        state = {}
        for channel in ("lv", "fav"):
            index = pd.MultiIndex.from_arrays([part["raw_timestep"], part[f"track_{channel}"]])
            state[channel] = raw.reindex(index)[RAW_STATE].to_numpy(dtype=float)
        leader = state["lv"]
        follower = state["fav"]
        av_leads = part["track_lv"].eq("AV").to_numpy()
        av_follows = part["track_fav"].eq("AV").to_numpy()
        av = np.where(av_leads[:, None], leader, follower)
        partner = np.where(av_leads[:, None], follower, leader)
        delta = leader[:, :2] - follower[:, :2]
        part["av_channel"] = np.select(
            [av_leads & ~av_follows, av_follows & ~av_leads], ["leader", "follower"], default="unresolved",
        )
        part["leader_projection"] = signed_projection(delta, follower[:, 2:])
        part["partner_projection"] = signed_projection(partner[:, :2] - av[:, :2], av[:, 2:])
        part["axis_projection"] = np.sum(av[:, 2:] * part[["axis_x", "axis_y"]].to_numpy(), axis=1)
        dot = np.sum(leader[:, 2:] * follower[:, 2:], axis=1)
        part["same_direction"] = np.where(np.isfinite(dot) & (dot != 0), dot > 0, np.nan)
        part["scenario_id"] = path.stem.removeprefix("scenario_")
        pieces.append(part)
    return pd.concat(pieces).sort_index()


def extract(upstream, paths, work, pair_offset):
    raw = upstream.Argo2_extract_df(paths, 0)
    trace_rows = []
    before_filter = []

    def observe_row(slot, timestep, leader, follower, axis):
        def raw_id(value):
            return "AV" if pd.notna(value) and value == 0 else str(value)

        trace_rows.append((int(slot), int(timestep), raw_id(leader), raw_id(follower), *axis))

    step0 = work / "extracted.csv"
    upstream.Argo2_extract_cf_traj(raw, step0, observe_row=observe_row,
                                 observe_step4=lambda *view: before_filter.append(view))
    before, negative, rejected = before_filter[0]
    after = pd.read_csv(step0)
    pass_mask = ~before["Trajectory_ID"].isin(rejected)
    if not np.array_equal(before.loc[pass_mask, "Trajectory_ID"], after["Trajectory_ID"]):
        raise RuntimeError("Step-4 output cannot be aligned to the extraction side table")
    if before.empty:
        return before, after, pd.DataFrame(columns=["pair_id", "passed_step4"])

    trace = pd.DataFrame(trace_rows, columns=TRACE_COLUMNS)
    if len(trace) != len(before):
        raise RuntimeError("Raw track provenance does not cover extracted rows")
    trace["pair_id"] = before["Trajectory_ID"] + pair_offset
    trace["passed_step4"] = pass_mask
    trace["negative_step4_integral"] = before["Trajectory_ID"].map(negative)
    trace = raw_projections(trace, paths)
    before["Trajectory_ID"] += pair_offset
    after["Trajectory_ID"] += pair_offset
    return before, after, trace


def final_rows(upstream, step0, trace, work, stage_name):
    if step0.empty:
        return pd.DataFrame(columns=correction.SCHEMA), trace.iloc[:0]
    first = work / "step0.csv"
    converted = work / "step1.csv"
    step2 = work / "step2.csv"
    step3 = work / "step3.csv"
    step0.to_csv(first, index=False)
    upstream.Argoverse_convert_format(first, converted)

    # These are the Argoverse calls and parameters in the upstream Main.py.
    clean = upstream.fill_and_clean(
        converted, 10, [None, 10, None, 10, 10, None],
        1e10, -1e10, 1e10, -1e10, 1e10, -1e10, 1e10, -1e10, 1e10, -1e10,
    )
    if not clean.groupby("Trajectory_ID").size().ge(70).any():
        return pd.DataFrame(columns=correction.SCHEMA), trace.iloc[:0]
    first_rows = []
    upstream.revise_traj_id(clean, step2, 0.1, 70, 0, 0, observe_rows=first_rows.append)
    clean = upstream.fill_and_clean(
        step2, 10, None, 120, 1e-5, 1e10, 0.1, 1e10, 0.1, 5, -5, 5, -5,
    )
    if not clean.groupby("Trajectory_ID").size().ge(70).any():
        return pd.DataFrame(columns=correction.SCHEMA), trace.iloc[:0]
    second_rows = []
    upstream.revise_traj_id(clean, step3, 0.1, 70, 0, 0, observe_rows=second_rows.append)
    final = pd.read_csv(step3)
    input_rows = first_rows[0][second_rows[0]]
    side = trace.iloc[input_rows].reset_index(drop=True)
    if len(final) != len(side) or not np.array_equal(step0["Trajectory_ID"].iloc[input_rows], side["pair_id"]):
        raise RuntimeError("Cleaning output cannot be aligned to the extraction side table")
    side["segment_id"] = final["Trajectory_ID"]
    side["row_in_final"] = np.arange(len(final))
    side[["row_in_final", "segment_id", "pair_id", "scenario_id", "raw_timestep", "track_lv",
          "track_fav"]].to_csv(work / f"{stage_name}_raw_tracks.csv", index=False)
    return final, side


def sign_summary(values):
    values = np.asarray(values, dtype=float)
    valid = values[np.isfinite(values)]
    if not len(valid):
        return np.nan, np.nan, 0
    median = float(np.median(valid))
    share = float((np.sign(valid) == np.sign(median)).mean()) if median != 0 else np.nan
    return median, share, len(valid)


def describe_stage(final, side, stage_name, decision, report_limit=None):
    stats = pd.DataFrame(
        [correction.measure_frame(key, rows) for key, rows in final.groupby("Trajectory_ID", sort=False)],
    )
    if stats.empty:
        return pd.DataFrame(columns=PAIR_COLUMNS)
    rule = correction.disposition(stats, correction.ARGO, decision).set_index("Trajectory_ID")
    summaries = []
    for segment_id, rows in side.groupby("segment_id", sort=False):
        if report_limit is not None and len(summaries) >= report_limit:
            break
        leader, leader_share, follower_frames = sign_summary(rows["leader_projection"])
        partner, partner_share, av_frames = sign_summary(rows["partner_projection"])
        axis = rows["axis_projection"].mean()
        mixed = (rows[["scenario_id", "track_lv", "track_fav"]].nunique() != 1).any()
        channel = rows["av_channel"].iloc[0] if not mixed else "unresolved"
        truth = "unresolved"
        if not mixed and np.isfinite(leader) and leader != 0:
            truth = "channels_correct" if leader > 0 else "channels_interchanged"
        summaries.append({
            "stage": stage_name, "pair_id": int(rows["pair_id"].iloc[0]),
            "segment_id": int(segment_id), "n_frames": len(rows),
            "av_channel": channel, "truth": truth, "leader_projection_sign_share": leader_share,
            "partner_median_longitudinal_offset_m": partner, "partner_offset_sign_share": partner_share,
            "partner_position": "ahead" if partner > 0 else "behind" if partner < 0 else "unresolved",
            "av_direction_frames": av_frames, "follower_direction_frames": follower_frames,
            "same_travel_direction_share": rows["same_direction"].mean(),
            "axis_orientation": "positive" if axis > 0 else "negative" if axis < 0 else "unresolved",
            "passed_step4": bool(rows["passed_step4"].all()),
            "negative_step4_integral": bool(rows["negative_step4_integral"].all()),
            "rule_class": rule.at[segment_id, "class"], "rule_reason": rule.at[segment_id, "reason"],
        })
    return pd.DataFrame(summaries, columns=PAIR_COLUMNS)


def summaries(pairs):
    counts = []
    result = {}
    for stage_name in STAGES:
        stage = pairs[pairs["stage"].eq(stage_name)]
        for truth in TRUTH:
            for label in correction.ROLE_CLASS:
                matches = stage["truth"].eq(truth) & stage["rule_class"].eq(label)
                counts.append({"stage": stage_name, "truth": truth, "rule_class": label, "pairs": int(matches.sum())})
        resolved = stage[stage["truth"].isin(TRUTH[:2])]
        matches = (
            (resolved["truth"].eq("channels_correct") & resolved["rule_class"].eq("consistent"))
            | (resolved["truth"].eq("channels_interchanged") & resolved["rule_class"].eq("interchanged"))
        )
        axes = {
            sign: {truth: int((stage["axis_orientation"].eq(sign) & stage["truth"].eq(truth)).sum()) for truth in TRUTH}
            for sign in ("positive", "negative", "unresolved")
        }
        result[stage_name] = {
            "pairs": len(stage), "av_in_leader": int(stage["av_channel"].eq("leader").sum()),
            "av_in_follower": int(stage["av_channel"].eq("follower").sum()), "axes": axes,
            "resolved_truth": len(resolved), "rule_decisive": int(resolved["rule_class"].ne("undetermined").sum()),
            "rule_agrees": int(matches.sum()),
            "paired_travel_direction_majority_not_same": int(stage["same_travel_direction_share"].le(0.5).sum()),
        }
    return pd.DataFrame(counts), result


def pool(batches, after_filter):
    column = 1 if after_filter else 0
    rows = pd.concat([batch[column] for batch in batches], ignore_index=True)
    pieces = [batch[2] for batch in batches if len(batch[2])]
    trace = pd.concat(pieces, ignore_index=True) if pieces else batches[0][2]
    if after_filter and len(trace):
        trace = trace.loc[trace["passed_step4"]].reset_index(drop=True)
    return rows, trace


def scan(upstream, bucket, scenario_ids, work, deadline, info, target, limit):
    batches = []
    pair_offset = 0
    stage4_pairs = 0
    final_after = None
    info.update(scenarios_processed=0, step4_before=0, step4_passed=0)
    info["stop"] = "scenario-limit" if len(scenario_ids) >= limit else "bucket-list-exhausted"
    try:
        with enforce_deadline(deadline):
            for start in range(0, min(len(scenario_ids), limit), BATCH_SIZE):
                ids = scenario_ids[start:min(start + BATCH_SIZE, limit)]
                with tempfile.TemporaryDirectory(prefix="batch-", dir=work) as directory:
                    batch_dir = Path(directory)
                    with ThreadPoolExecutor(max_workers=12) as workers:
                        paths = list(workers.map(lambda sid: bucket.download(sid, batch_dir), ids))
                    batch = extract(upstream, paths, batch_dir, pair_offset)
                before, after, _ = batch
                pair_offset += int(before["Trajectory_ID"].nunique())
                stage4_pairs += int(after["Trajectory_ID"].nunique())
                batches.append(batch)
                info.update(scenarios_processed=start + len(ids), step4_before=pair_offset,
                            step4_passed=stage4_pairs)
                if stage4_pairs >= target:
                    candidate = final_rows(upstream, *pool(batches, True), work, STAGES[1])
                    if candidate[0]["Trajectory_ID"].nunique() >= target:
                        final_after = candidate
                        info["stop"] = "pair-target"
                        break
                if len(batches) % 10 == 0:
                    print(f"AV2 validation: {info['scenarios_processed']} scenarios, "
                          f"{stage4_pairs} step-4 survivors", flush=True)
    except TimeLimit:
        info["stop"] = "time-limit"
    if not batches:
        raise RuntimeError("No complete scenario batch was available")
    before, all_trace = pool(batches, False)
    if len(all_trace):
        trace_counts = all_trace.drop_duplicates("pair_id")
        negative = trace_counts["negative_step4_integral"].astype(bool)
        info["step4_negative_integral"] = int(negative.sum())
        info["step4_negative_integral_passed"] = int((negative & trace_counts["passed_step4"]).sum())
    final_before = final_rows(upstream, before, all_trace, work, STAGES[0])
    if final_after is None:
        final_after = final_rows(upstream, *pool(batches, True), work, STAGES[1])
    return final_before, final_after


def run(args, info):
    started = time.monotonic()
    deadline = started + 60 * args.minutes
    args.stage.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("MPLCONFIGDIR", str(args.stage / "matplotlib"))
    os.environ.setdefault("KERAS_HOME", str(args.stage / "keras"))
    with tempfile.TemporaryDirectory(prefix="av2-", dir=args.stage) as directory:
        work = Path(directory)
        adapted = work / "upstream"
        prepare_upstream(args.upstream, adapted, args.adaptation_diff)
        bucket = PublicBucket(deadline)
        scenario_ids = bucket.list_ids()
        info["scenarios_listed"] = len(scenario_ids)
        dependencies(args.stage / "pydeps", deadline, info)
        upstream = load_libraries(adapted)
        info["pandas_version"] = pd.__version__
        argo, _ = correction.measure_file(correction.source_file(args.data, correction.ARGO))
        decision = correction.source_decision(argo)
        info["released_argoverse_p95_m"] = decision["consistent_P95_RMSE_m"]
        before, after = scan(upstream, bucket, scenario_ids, work, deadline, info, args.target, args.limit)
        before_pairs = describe_stage(*before, STAGES[0], decision)
        after_pairs = describe_stage(*after, STAGES[1], decision, report_limit=args.target)
        pairs = pd.concat([before_pairs, after_pairs], ignore_index=True)
        matrix, counts = summaries(pairs)
        info["stages"] = counts
        info["batch_overflow_pairs"] = int(after[0]["Trajectory_ID"].nunique()) - len(after_pairs)
        info["wall_seconds"] = round(time.monotonic() - started, 2)
        if before_pairs.empty or after_pairs.empty:
            raise RuntimeError("No complete before/after comparison survived the released cleaning")
        correction.write_csv(pairs[PAIR_COLUMNS], args.out / PAIR_FILE)
        correction.write_csv(matrix, args.out / SUMMARY_FILE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("upstream", "data", "stage", "out", "adaptation-diff", "status"):
        parser.add_argument("--" + name, required=True, type=lambda s: Path(s).resolve())
    parser.add_argument("--target", type=int, default=PAIR_TARGET, choices=range(1, PAIR_TARGET + 1),
                        metavar=f"1..{PAIR_TARGET}")
    parser.add_argument("--limit", type=int, default=MAX_SCENARIOS, choices=range(1, MAX_SCENARIOS + 1),
                        metavar=f"1..{MAX_SCENARIOS}")
    parser.add_argument("--minutes", type=float, default=MAX_MINUTES)
    args = parser.parse_args()
    if not 0 < args.minutes <= MAX_MINUTES:
        parser.error(f"--minutes must be positive and at most {MAX_MINUTES}")
    info = {"status": "failed", "seed": SEED, "batch_size": BATCH_SIZE}
    for name in (PAIR_FILE, SUMMARY_FILE):
        (args.out / name).unlink(missing_ok=True)
    try:
        run(args, info)
        info.update(status="ok", notes="Public AV2 val extraction and comparison completed.")
    except BucketUnavailable as error:
        info.update(status="unavailable", notes=str(error))
    except Exception as error:
        info.update(status="failed", notes=f"{type(error).__name__}: {error}")
    finally:
        args.status.parent.mkdir(parents=True, exist_ok=True)
        args.status.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Raw AV2 validation {info['status']}: {info['notes']}", flush=True)
    return int(info["status"] == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
