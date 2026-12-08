from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import median
import argparse
import csv
import json
import math
import os
import re
import tempfile


ROOT = Path(r"D:\Brain(Dataset)\Brain\ISLES24_outputs_v7\atlas_batch\20261105_231601")
COHORT = ROOT / "27_23_cohort_management_20261115_041225_647123"
SPLIT = ROOT / "27_25_exploratory_baseline_20261115_042915_671523"
SEG = ROOT / "27_56_multimodal_scratch_20261124_000606_083587" / "patient_split.csv"
SEG_USAGE = ROOT / "27_63_fit_comparison_e8d8d4f5d51b" / "patient_metrics.csv"
CLINICAL = ROOT / "27_20_clinical_outcome_link_20261115_025102_885180" / "27_20_patient_clinical_outcome_link.csv"
TIME_TABLE = ROOT / "27_86_multimodal_inputs_20261129_181342_997500" / "예측조건_시간.csv"
TIME_FIELD = "촬영부터마지막혈관조영_분"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def keyed(rows, key="subject"):
    lookup = {r[key]: r for r in rows}
    if len(lookup) != len(rows) or "" in lookup:
        raise ValueError(f"중복되거나 빈 환자 ID가 있습니다 | {key}")
    return lookup


def minutes(value):
    value = value.strip()
    if not value:
        return None
    match = re.fullmatch(r"(\d+):([0-5]\d):([0-5]\d(?:\.\d+)?)", value)
    if not match:
        raise ValueError(f"시:분:초 형식 확인 필요 | {value}")
    hour, minute, second = map(float, match.groups())
    return 60 * hour + minute + second / 60


def validate():
    splits = keyed(read(SPLIT / "27_25_patient_split.csv"))
    dev = {p for p, r in splits.items() if r["split"] == "개발자료"}
    held = {p for p, r in splits.items() if r["split"] == "보관평가자료"}
    folds = {p: int(r["validation_fold"]) for p, r in keyed(read(SPLIT / "27_25_development_folds.csv")).items()}
    candidates = set(keyed(read(COHORT / "27_23_candidate89_subjects.csv")))
    reasons = keyed(read(COHORT / "27_23_hold_reasons.csv"))
    if (len(dev) != 71 or len(held) != 18 or candidates != dev | held or
            len(splits) != 89 or candidates & reasons.keys() or len(reasons) != 6 or
            set(folds) != dev or set(folds.values()) != set(range(1, 6))):
        raise ValueError("27-23 후보·보류와 27-25 개발·보관·폴드 목록 사이 불일치")

    segmentation = keyed(read(SEG))
    if not candidates <= segmentation.keys():
        raise ValueError("27-56 분할표에 시간 연구 후보 ID가 누락됐습니다.")
    seg_held = {p for p, r in segmentation.items() if r["제안역할"] == "보관평가_18명_변경없음"}
    usage = {}
    for row in read(SEG_USAGE):
        key = row["모델"], row["집단"]
        group = usage.setdefault(key, set())
        if row["환자"] in group:
            raise ValueError(f"27-63 결과의 모델별 환자 중복 | {key}")
        group.add(row["환자"])
    matches = []
    for model in ("SegResNet", "SegFormer3D"):
        for group, role, expected_n in (
            ("학습환자", "학습후보", 102), ("중단판단환자", "중단판단_12명", 12),
        ):
            tracked = usage[model, group]
            expected = {p for p, r in segmentation.items() if r["제안역할"] == role}
            matches.append({
                "모델": model, "기록집단": group, "관측ID수": len(tracked),
                "기대ID수": expected_n, "27_56역할과일치": tracked == expected and len(tracked) == expected_n,
                "시간보관군과중복": len(tracked & held),
            })
    role_rows = [{"환자": p, "시간연구역할": r["split"], "개발폴드": folds.get(p),
                  "분할모델역할": segmentation[p]["제안역할"]} for p, r in sorted(splits.items())]
    split_ok = held == seg_held and all(r["27_56역할과일치"] and r["시간보관군과중복"] == 0 for r in matches)

    # 개발 환자만 시간의 원본 표기와 파생값을 읽습니다.
    clinical = keyed([row for row in read(CLINICAL) if row["subject"] in dev])
    published = keyed(read(TIME_TABLE), "환자")
    if clinical.keys() != folds.keys() or published.keys() != folds.keys():
        raise ValueError("개발 환자의 27-20 또는 27-86 시간행 불일치")
    time_rows = []
    times = {}
    for patient, fold in sorted(folds.items()):
        row = clinical[patient]
        start = row["clinical__Door to imaging"]
        end = row["clinical__Door to recanalization"]
        stored = row["imaging_to_recanalization_min"]
        handoff = published[patient]
        start_min, end_min = minutes(start), minutes(end)
        gap = end_min - start_min if start_min is not None and end_min is not None else None
        same = (gap is not None and gap >= 0 and bool(stored.strip()) and
                bool(handoff[TIME_FIELD].strip()) and int(handoff["개발폴드"]) == fold and
                math.isclose(gap, float(stored), abs_tol=1e-8, rel_tol=0) and
                math.isclose(gap, float(handoff[TIME_FIELD]), abs_tol=1e-8, rel_tol=0))
        flag = ("통과" if same else "시간 결측" if gap is None else
                "시간 역전" if gap < 0 else "파생표 또는 폴드 불일치")
        time_rows.append({
            "환자": patient, "개발폴드": fold, "도착부터초기촬영_원본": start,
            "도착부터마지막혈관조영_원본": end, "재계산_분": gap,
            "기존27_20_분": stored, "기존27_86_분": handoff[TIME_FIELD], "상태": flag,
        })
        if same:
            times[patient] = gap
    ranges = []
    for fold in sorted(set(folds.values())):
        fit = [t for p, t in times.items() if folds[p] != fold]
        test = [t for p, t in times.items() if folds[p] == fold]
        lo, hi = (min(fit), max(fit)) if fit else (None, None)
        for shift in (-30, 0, 30, 60):
            ranges.append({
                "폴드": fold, "시간변경_분": shift, "학습최소_분": lo, "학습최대_분": hi,
                "검증전체환자수": sum(f == fold for f in folds.values()), "유효한검증시간수": len(test),
                "학습범위안_환자수": sum(lo <= t + shift <= hi for t in test) if fit else None,
            })
    summary = {
        "개발수": len(dev), "보관수": len(held), "기존보류수": len(reasons),
        "기존보류사유별수": dict(Counter(r["hold_reason_code"] for r in reasons.values())),
        "두분할표_보관ID일치": held == seg_held,
        "분할검증통과": split_ok,
        "시간상태별환자수": dict(Counter(r["상태"] for r in time_rows)),
        "개발시간_최소_중앙_최대_분": [min(times.values()), median(times.values()), max(times.values())] if times else None,
        "시간정의": "초기 촬영부터 마지막 혈관조영까지의 파생 시간",
        "범위해석": "학습 폴드의 최소·최대 확인",
        "보관군확인범위": "환자 ID와 분할 역할",
    }
    return summary, role_rows, matches, list(reasons.values()), time_rows, ranges


def main(output_root):
    summary, roles, matches, reasons, timings, ranges = validate()
    name = "27_89_split_time_audit_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    with tempfile.TemporaryDirectory(dir=output_root) as temp:
        folder = Path(temp) / name
        folder.mkdir()
        for filename, rows in (
            ("환자별_분할대조.csv", roles), ("분할모델_사용이력대조.csv", matches),
            ("기존보류_6명_사유.csv", reasons), ("개발71명_시간재계산.csv", timings),
            ("폴드별_시간시나리오범위.csv", ranges),
        ):
            write(folder / filename, rows)
        (folder / "검증요약.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(folder, output_root / name)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("저장 위치:", output_root / name)
    if not summary["분할검증통과"] or summary["시간상태별환자수"].get("통과") != summary["개발수"]:
        raise SystemExit("확인이 필요한 항목이 있습니다. 저장된 대조표를 확인하세요.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="27-89 환자 분할과 재관류 관련 시간 검증")
    parser.add_argument("--output-root", type=Path, default=ROOT)
    main(parser.parse_args().output_root)
