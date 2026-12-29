#!/usr/bin/env python3
"""Cohort-level BIDS event audit and trial-sequence reconstruction candidate."""
from __future__ import annotations
import argparse, bisect, csv, hashlib, json
from collections import Counter
from pathlib import Path

STIMULUS_CODES = {f"{a}{b}" for a in "12345" for b in "12345"}
KNOWN_CODES = STIMULUS_CODES | {"201", "202", "boundary", "1", "221"}
RESPONSE_CODES = {"201", "202"}
LETTER_BY_CODE = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}
CODE_MAPPING_PROVENANCE = "ERP_CORE_task_P3_events_json"
RESPONSE_MIN_S = 0.200
RESPONSE_MAX_S = 1.000


def read_tsv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f, delimiter="\t")
        return r.fieldnames or [], list(r)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def monotonic(xs):
    return all(a <= b for a, b in zip(xs, xs[1:]))


def as_float(row, key):
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return None


def as_int(row, key):
    try:
        return int(row[key])
    except (KeyError, TypeError, ValueError):
        return None


def summarize_events(path, dataset):
    fields, rows = read_tsv(path)
    values = [str(r.get("value", "")).strip() for r in rows]
    counts = Counter(values)
    stim = ([r for r in rows if r.get("trial_type") == "stimulus"]
            if dataset == "erp_core" and "trial_type" in fields
            else [r for r in rows if str(r.get("value", "")).strip() in STIMULUS_CODES])
    stim = sorted(stim, key=lambda r: as_float(r, "onset") if as_float(r, "onset") is not None else float("inf"))
    onsets = [as_float(r, "onset") for r in rows]
    samples = [as_int(r, "sample") for r in rows]
    valid_onsets = [x for x in onsets if x is not None]
    valid_samples = [x for x in samples if x is not None]

    # Consecutive runs in digit 1 are a structural diagnostic, not a decoded
    # target-letter assignment.
    def run_lengths(seq):
        out = []
        last = None
        for v in seq:
            if v != last:
                out.append([v, 1])
                last = v
            else:
                out[-1][1] += 1
        return out

    digits1 = [str(r.get("value", "")).strip()[0] for r in stim
               if len(str(r.get("value", "")).strip()) == 2]
    all_runs = run_lengths(digits1)
    candidate_initial_n = 0
    candidate_initial_digit = ""
    candidate_task_sequence_complete = False
    candidate_initial_pattern = "no_leadin_detected"
    if dataset == "pursue":
        # Full recordings: identify 0-10 leading events only when removing
        # them leaves the documented five-by-40 formal sequence.
        proposed_n = len(stim) - 200
        if 0 <= proposed_n <= 10:
            initial_digits = digits1[:proposed_n]
            initial_constant = proposed_n == 0 or (
                len(initial_digits) == proposed_n and len(set(initial_digits)) == 1
            )
            proposed_task_runs = run_lengths(digits1[proposed_n:])
            if initial_constant and len(proposed_task_runs) == 5 and all(n == 40 for _, n in proposed_task_runs):
                candidate_initial_n = proposed_n
                candidate_initial_digit = initial_digits[0] if initial_digits else ""
                candidate_task_sequence_complete = True
        # In incomplete recordings, recover the same leading-segment signature
        # from the first digit-run: either a separate 3-10 event run before
        # 4-5 partial/full task blocks, or 40 + 3-10 events merged with the
        # first formal block because both use the same target digit.
        if not candidate_task_sequence_complete and all_runs:
            first_run_n = all_runs[0][1]
            remaining_runs = all_runs[1:]
            if 3 <= first_run_n <= 10 and 3 <= len(remaining_runs) <= 5 and all(1 <= n <= 40 for _, n in remaining_runs):
                candidate_initial_n = first_run_n
                candidate_initial_digit = all_runs[0][0]
            elif 43 <= first_run_n <= 50 and 3 <= len(remaining_runs) <= 5 and all(1 <= n <= 40 for _, n in remaining_runs):
                candidate_initial_n = first_run_n - 40
                candidate_initial_digit = all_runs[0][0]
        if candidate_initial_n:
            remaining = run_lengths(digits1[candidate_initial_n:])
            candidate_task_sequence_complete = len(remaining) == 5 and all(n == 40 for _, n in remaining)
            if candidate_task_sequence_complete:
                candidate_initial_pattern = "leadin_plus_5x40"
            elif candidate_initial_n < 10:
                candidate_initial_pattern = "partial_leadin_in_incomplete_recording"
            else:
                candidate_initial_pattern = "10_event_leadin_in_incomplete_recording"
        elif candidate_task_sequence_complete:
            candidate_initial_pattern = "no_leadin_5x40"
        else:
            candidate_initial_pattern = "ambiguous_or_incomplete_sequence"
    elif (dataset == "erp_core" and len(stim) == 200
            and len(all_runs) == 5 and all(n == 40 for _, n in all_runs)):
        candidate_task_sequence_complete = True
    first10_digits = digits1[:10]
    first10_constant = len(first10_digits) == 10 and len(set(first10_digits)) == 1
    first10_digit = first10_digits[0] if first10_constant else ""
    candidate_initial_n = candidate_initial_n
    post_initial = len(stim) - candidate_initial_n
    expected_total = 210 if dataset == "pursue" else 200
    task_runs = run_lengths(digits1[candidate_initial_n:]) if candidate_initial_n else all_runs

    # Match each response to the immediately preceding stimulus only when its
    # latency falls in the published 200-1000 ms response-analysis window.
    stim_onsets = [as_float(r, "onset") for r in stim]
    response_rows = sorted(
        [r for r in rows if str(r.get("value", "")).strip() in RESPONSE_CODES],
        key=lambda r: as_float(r, "onset") if as_float(r, "onset") is not None else float("inf"),
    )
    matched = [[] for _ in stim]
    before_first = 0
    outside_window = 0
    for response in response_rows:
        ro = as_float(response, "onset")
        if ro is None:
            outside_window += 1
            continue
        idx = bisect.bisect_right(stim_onsets, ro) - 1
        if idx < 0:
            before_first += 1
            continue
        so = stim_onsets[idx]
        latency = ro - so if so is not None else None
        if latency is not None and RESPONSE_MIN_S <= latency <= RESPONSE_MAX_S:
            matched[idx].append((response, latency))
        else:
            outside_window += 1

    subject = path.parent.parent.name
    trial_rows = []
    for i, event in enumerate(stim):
        code = str(event.get("value", "")).strip()
        d1, d2 = (code[0], code[1]) if len(code) == 2 else ("", "")
        # ERP CORE's numeric-to-letter mapping is directly documented.
        # PURSUE keeps the two numeric category indices only: its public
        # event dictionary and BDF establish rare/frequent and response
        # classes, but the exact site-specific acquisition PAK is not public.
        if dataset == "erp_core":
            target_letter = LETTER_BY_CODE.get(d1, "")
            physical_stimulus_letter = LETTER_BY_CODE.get(d2, "")
            mapping_provenance = CODE_MAPPING_PROVENANCE if target_letter and physical_stimulus_letter else ""
        else:
            target_letter = ""
            physical_stimulus_letter = ""
            mapping_provenance = ""
        target_category_index = d1 if d1 in "12345" else ""
        physical_category_index = d2 if d2 in "12345" else ""
        category_mapping_provenance = (
            "numeric_category_indices_from_repeated_5x40_structure; literal_A_to_E_unverified"
            if dataset == "pursue" and target_category_index and physical_category_index
            else "ERP_CORE_event_dictionary"
            if dataset == "erp_core" and target_category_index and physical_category_index
            else ""
        )
        if candidate_initial_n and i < candidate_initial_n:
            task_trial = ""
            block_idx = 0
            is_candidate_initial_segment = True
        else:
            task_trial = i - candidate_initial_n + 1
            prior_runs = task_runs[:]
            pos = i - candidate_initial_n
            bidx = 0
            seen = 0
            for value, length in prior_runs:
                if pos < seen + length:
                    break
                seen += length
                bidx += 1
            block_idx = bidx + 1
            is_candidate_initial_segment = False
        ms = matched[i]
        trial_rows.append({
            "dataset": dataset, "subject": subject,
            "raw_stimulus_index": i + 1, "candidate_initial_segment_event": is_candidate_initial_segment,
            "candidate_task_trial_index": task_trial,
            "candidate_block_index_from_digit1_runs": block_idx,
            "stimulus_onset_s": event.get("onset", ""),
            "stimulus_sample": event.get("sample", ""),
            "raw_event_code": code, "code_digit_1": d1, "code_digit_2": d2,
            "designated_target_letter": target_letter,
            "physical_stimulus_letter": physical_stimulus_letter,
            "letter_mapping_provenance": mapping_provenance,
            "designated_target_category_index": target_category_index,
            "physical_stimulus_category_index": physical_category_index,
            "category_mapping_provenance": category_mapping_provenance,
            "diagonal_code_target_status": "rare_target" if d1 and d1 == d2 else "frequent_nontarget",
            "matched_response_code_200_1000ms": ms[0][0].get("value", "") if ms else "",
            "matched_response_latency_s": ms[0][1] if ms else "",
            "valid_response_count_200_1000ms": len(ms),
            "valid_response_codes_200_1000ms": ";".join(str(x[0].get("value", "")) for x in ms),
            "valid_response_latencies_s_200_1000ms": ";".join(str(x[1]) for x in ms),
            "additional_valid_responses_after_first": max(0, len(ms) - 1),
            "multiple_valid_responses_for_stimulus": len(ms) > 1,
        })

    sidecar = path.with_name(path.name.replace("_events.tsv", "_eeg.json"))
    sfreq = None
    if sidecar.exists():
        try:
            sfreq = float(json.loads(sidecar.read_text()).get("SamplingFrequency"))
        except (ValueError, TypeError, json.JSONDecodeError):
            pass
    residuals = []
    if sfreq and sfreq > 0:
        for r in rows:
            onset, sample = as_float(r, "onset"), as_int(r, "sample")
            if onset is not None and sample is not None:
                residuals.append(sample - onset * sfreq)

    task_trials = [t for t in trial_rows if not t["candidate_initial_segment_event"]]
    task_responded = [t for t in task_trials if t["matched_response_code_200_1000ms"]]
    task_correct = sum(t["matched_response_code_200_1000ms"] == "201" for t in task_responded)
    task_incorrect = sum(t["matched_response_code_200_1000ms"] == "202" for t in task_responded)
    target_trials = [t for t in task_trials if t["diagonal_code_target_status"] == "rare_target"]
    nontarget_trials = [t for t in task_trials if t["diagonal_code_target_status"] == "frequent_nontarget"]
    target_responded = [t for t in target_trials if t["matched_response_code_200_1000ms"]]
    nontarget_responded = [t for t in nontarget_trials if t["matched_response_code_200_1000ms"]]
    target_correct = sum(t["matched_response_code_200_1000ms"] == "201" for t in target_responded)
    nontarget_correct = sum(t["matched_response_code_200_1000ms"] == "201" for t in nontarget_responded)
    target_accuracy = target_correct / len(target_responded) if target_responded else ""
    nontarget_accuracy = nontarget_correct / len(nontarget_responded) if nontarget_responded else ""
    below_78_both_conditions = bool(
        target_responded and nontarget_responded
        and target_accuracy < 0.78 and nontarget_accuracy < 0.78
    )

    first_stim_onset = stim_onsets[0] if stim_onsets else None
    unknown_rows = [r for r in rows if str(r.get("value", "")).strip() in {"1", "221"}]
    unknown_pre = sum(as_float(r, "onset") is not None and first_stim_onset is not None
                      and as_float(r, "onset") < first_stim_onset for r in unknown_rows)
    unknown_during = len(unknown_rows) - unknown_pre
    flags = []
    if dataset == "pursue" and not candidate_task_sequence_complete:
        flags.append("candidate_5x40_task_sequence_incomplete_review")
    if dataset == "pursue" and candidate_task_sequence_complete and candidate_initial_n not in (0, 10):
        flags.append("initial_segment_length_not_10_review")
    if dataset == "erp_core" and not candidate_task_sequence_complete:
        flags.append("erp_core_5x40_task_sequence_incomplete_review")
    if len(valid_onsets) != len(rows):
        flags.append("missing_or_invalid_onset_review")
    if len(valid_samples) != len(rows):
        flags.append("missing_or_invalid_sample_review")
    if valid_onsets and not monotonic(valid_onsets):
        flags.append("onset_not_monotonic_review")
    if valid_samples and not monotonic(valid_samples):
        flags.append("sample_not_monotonic_review")
    if len(valid_samples) != len(set(valid_samples)):
        flags.append("duplicate_sample_review")
    if any(v not in KNOWN_CODES for v in values):
        flags.append("unmapped_event_code_review")
    if unknown_during:
        flags.append("unknown_codes_during_task_review")
    if dataset == "pursue" and task_responded and task_correct / len(task_responded) < 0.78:
        flags.append("candidate_task_overall_accuracy_below_78pct_review")
    if dataset == "pursue" and below_78_both_conditions:
        flags.append("candidate_task_accuracy_below_78pct_both_conditions_review")
    if residuals and max(abs(x) for x in residuals) > 2.0:
        flags.append("onset_sample_discrepancy_review")
    if sum(len(x) > 1 for x in matched):
        flags.append("multiple_responses_matched_to_stimulus_review")
    if dataset == "pursue" and candidate_task_sequence_complete:
        if len(task_runs) != 5 or any(n != 40 for _, n in task_runs):
            flags.append("post_initial10_block_structure_not_5x40_review")
    if dataset == "erp_core":
        if len(all_runs) != 5 or any(n != 40 for _, n in all_runs):
            flags.append("erp_core_block_structure_not_5x40_review")

    row = {
        "dataset": dataset, "subject": subject, "event_file": str(path),
        "rows_total": len(rows), "stimulus_rows": len(stim),
        "expected_total_stimulus_rows": expected_total,
        "initial_10_same_first_digit_candidate": first10_constant,
        "initial_10_first_digit_candidate": first10_digit,
        "candidate_initial_segment_length": candidate_initial_n,
        "candidate_initial_segment_pattern": candidate_initial_pattern,
        "candidate_initial_segment_first_digit": candidate_initial_digit,
        "candidate_task_sequence_complete": candidate_task_sequence_complete,
        "post_initial_segment_stimulus_rows_candidate": post_initial,
        "all_first_digit_run_lengths_diagnostic": ";".join(f"{d}:{n}" for d, n in all_runs),
        "post_initial_segment_block_run_lengths_diagnostic": ";".join(f"{d}:{n}" for d, n in task_runs),
        "correct_response_rows": counts["201"], "incorrect_response_rows": counts["202"],
        "responses_matched_200_1000ms": sum(bool(x) for x in matched),
        "additional_valid_responses_after_first": sum(max(0, len(x) - 1) for x in matched),
        "matched_correct_response_trials": sum(bool(x) and str(x[0][0].get("value", "")).strip() == "201" for x in matched),
        "matched_incorrect_response_trials": sum(bool(x) and str(x[0][0].get("value", "")).strip() == "202" for x in matched),
        "candidate_task_trials": len(task_trials), "candidate_task_valid_response_trials": len(task_responded),
        "candidate_task_correct_response_trials": task_correct, "candidate_task_incorrect_response_trials": task_incorrect,
        "candidate_task_accuracy_among_valid_responses": task_correct / len(task_responded) if task_responded else "",
        "candidate_task_target_trials": len(target_trials),
        "candidate_task_target_valid_response_trials": len(target_responded),
        "candidate_task_target_correct_response_trials": target_correct,
        "candidate_task_target_accuracy": target_accuracy,
        "candidate_task_nontarget_trials": len(nontarget_trials),
        "candidate_task_nontarget_valid_response_trials": len(nontarget_responded),
        "candidate_task_nontarget_correct_response_trials": nontarget_correct,
        "candidate_task_nontarget_accuracy": nontarget_accuracy,
        "candidate_task_accuracy_below_78pct_both_conditions": below_78_both_conditions,
        "stimuli_without_valid_response_200_1000ms": sum(not x for x in matched),
        "responses_before_first_stimulus": before_first,
        "responses_outside_200_1000ms_window": outside_window,
        "stimuli_with_multiple_valid_responses": sum(len(x) > 1 for x in matched),
        "boundary_rows": counts["boundary"], "unknown_1_rows": counts["1"],
        "unknown_221_rows": counts["221"], "unknown_codes_before_first_stimulus": unknown_pre,
        "unknown_codes_during_task": unknown_during,
        "other_codes": ";".join(sorted(v for v in counts if v not in KNOWN_CODES)),
        "onset_monotonic": bool(valid_onsets) and monotonic(valid_onsets),
        "sample_monotonic": bool(valid_samples) and monotonic(valid_samples),
        "duplicate_samples": len(valid_samples) - len(set(valid_samples)),
        "sampling_frequency_hz": sfreq,
        "onset_sample_residual_max_abs_samples_diagnostic": max((abs(x) for x in residuals), default=""),
        "review_flags": ";".join(flags), "review_required": bool(flags),
        "sha256_events_tsv": sha256(path), "has_trial_type": "trial_type" in fields,
        "has_stim_file": "stim_file" in fields,
    }
    return row, counts, sidecar if sidecar.exists() else None, trial_rows


def write_tsv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def audit_dataset(root, dataset, task, out):
    files = sorted(root.glob(f"sub-*/eeg/*_task-{task}_events.tsv"))
    summaries, code_rows, checksums, trial_rows = [], [], [], []
    for p in files:
        row, counts, sidecar, trials = summarize_events(p, dataset)
        summaries.append(row)
        trial_rows.extend(trials)
        code_rows.extend({"dataset": dataset, "subject": row["subject"],
                          "raw_event_code": k, "count": v} for k, v in sorted(counts.items()))
        checksums.append("{}  {}".format(row["sha256_events_tsv"], p))
        if sidecar:
            checksums.append("{}  {}".format(sha256(sidecar), sidecar))
    part_file = root / "participants.tsv"
    pids = []
    if part_file.exists():
        _, pr = read_tsv(part_file)
        pids = [r["participant_id"] for r in pr if r.get("participant_id")]
        checksums.append("{}  {}".format(sha256(part_file), part_file))
    dirs = {p.name for p in root.glob("sub-*") if p.is_dir()}
    event_subjects = {r["subject"] for r in summaries}
    inventory = []
    for sid in sorted(set(pids) | dirs | event_subjects):
        eegdir = root / sid / "eeg"
        eeg_entries = list(eegdir.glob(f"{sid}_task-{task}_eeg.*")) if eegdir.exists() else []
        sr = next((r for r in summaries if r["subject"] == sid), {})
        inventory.append({
            "dataset": dataset, "participant_id": sid, "in_participants_tsv": sid in pids,
            "subject_directory_present": sid in dirs, "events_file_present": sid in event_subjects,
            "eeg_file_entry_present": bool(eeg_entries), "events_rows": sr.get("rows_total", ""),
            "stimulus_rows": sr.get("stimulus_rows", ""), "review_required": sr.get("review_required", ""),
        })
    write_tsv(out / f"{dataset}_events_audit.tsv", summaries,
              list(summaries[0]) if summaries else ["dataset", "subject"])
    write_tsv(out / f"{dataset}_event_code_counts.tsv", code_rows,
              ["dataset", "subject", "raw_event_code", "count"])
    for item in inventory:
        sr = next((r for r in summaries if r["subject"] == item["participant_id"]), {})
        item["review_flags"] = sr.get("review_flags", "")
        item["candidate_task_sequence_complete"] = sr.get("candidate_task_sequence_complete", "")
        item["candidate_initial_segment_length"] = sr.get("candidate_initial_segment_length", "")
        item["candidate_task_trials"] = sr.get("candidate_task_trials", "")
        item["candidate_task_valid_response_trials"] = sr.get("candidate_task_valid_response_trials", "")
        item["candidate_task_accuracy_among_valid_responses"] = sr.get("candidate_task_accuracy_among_valid_responses", "")
        item["candidate_task_target_accuracy"] = sr.get("candidate_task_target_accuracy", "")
        item["candidate_task_nontarget_accuracy"] = sr.get("candidate_task_nontarget_accuracy", "")
        item["candidate_task_accuracy_below_78pct_both_conditions"] = sr.get("candidate_task_accuracy_below_78pct_both_conditions", "")
    write_tsv(out / f"{dataset}_participant_inventory.tsv", inventory,
              list(inventory[0]) if inventory else ["dataset", "participant_id"])
    write_tsv(out / f"{dataset}_trial_sequence_candidate.tsv", trial_rows,
              list(trial_rows[0]) if trial_rows else ["dataset", "subject"])
    cells = Counter()
    for t in trial_rows:
        if t["candidate_initial_segment_event"]:
            continue
        key = (t["dataset"], t["subject"], t["candidate_block_index_from_digit1_runs"],
               t["code_digit_1"], t["code_digit_2"], t["diagonal_code_target_status"])
        cells[key] += 1
    cell_rows = [{"dataset": k[0], "subject": k[1], "candidate_block_index": k[2],
                  "code_digit_1": k[3], "code_digit_2": k[4],
                  "diagonal_code_target_status": k[5], "stimulus_count": v}
                 for k, v in sorted(cells.items())]
    write_tsv(out / f"{dataset}_stimulus_cell_counts.tsv", cell_rows,
              ["dataset", "subject", "candidate_block_index", "code_digit_1",
               "code_digit_2", "diagonal_code_target_status", "stimulus_count"])
    cohort_cells = Counter()
    for r in cell_rows:
        cohort_cells[(r["dataset"], r["candidate_block_index"], r["code_digit_1"],
                      r["code_digit_2"], r["diagonal_code_target_status"])] += r["stimulus_count"]
    cohort_rows = [{"dataset": k[0], "candidate_block_index": k[1], "code_digit_1": k[2],
                    "code_digit_2": k[3], "diagonal_code_target_status": k[4],
                    "stimulus_count_across_subjects": v}
                   for k, v in sorted(cohort_cells.items())]
    write_tsv(out / f"{dataset}_cohort_stimulus_cell_counts.tsv", cohort_rows,
              ["dataset", "candidate_block_index", "code_digit_1", "code_digit_2",
               "diagonal_code_target_status", "stimulus_count_across_subjects"])
    (out / f"{dataset}_sha256.txt").write_text("\n".join(checksums) + ("\n" if checksums else ""))
    print("{}: participant rows={}, subject dirs={}, event files={}, review flagged={}".format(
        dataset, len(pids), len(dirs), len(files), sum(bool(r["review_required"]) for r in summaries)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bids-root", type=Path, required=True)
    ap.add_argument("--dataset", choices=("erp_core", "pursue"), required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--output-dir", type=Path, default=Path("results/data_audit"))
    a = ap.parse_args()
    audit_dataset(a.bids_root, a.dataset, a.task, a.output_dir)
    print("PURSUE initial 0-10 event segment is an unexplained candidate segment inferred from sequence structure; practice/familiarization status is unconfirmed.")
    print("Response matching uses a 200-1000 ms latency window and is a metadata reconstruction candidate.")
    print("This audit does not load continuous EEG or verify signal-to-event alignment.")


if __name__ == "__main__":
    main()
