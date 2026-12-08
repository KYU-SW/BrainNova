
from pathlib import Path
from datetime import datetime

import ast
import hashlib
import json
import gc
import os
import re
import time
import traceback

import numpy as np
import pandas as pd
import nibabel as nib
import torch

from scipy import ndimage as ndi


# =============================================================================
# 0. 기본 설정
# =============================================================================

STEP = "27-90B-3"

BASE = Path(
    r"D:\Brain(Dataset)\Brain\ISLES24_outputs_v7"
    r"\atlas_batch\20261105_231601"
)

WORK = Path(
    r"C:\Users\konyang\Documents\ChatGPT\3-2 융합설계 (Brain)"
)

PILOT = BASE / (
    "27_90B_brain_domain_reconstruction_pilot_"
    "20261201_002721_112957"
)

SPLIT = BASE / (
    "27_25_exploratory_baseline_"
    "20261115_042915_671523"
) / "27_25_patient_split.csv"

FOLD = (
    SPLIT.parent
    / "27_25_development_folds.csv"
)

SOURCE_FILENAME = (
    "27_90B_2_gpu_20261201_020440_964744.py"
)

# 자동 탐색 실패 시에만 실제 파일 경로 입력
GPU_SOURCE_OVERRIDE = None

# 27-90B-2 결과가 여러 개일 경우 실제 결과 폴더 지정
AUDIT_OVERRIDE = None

STAMP = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

OUT = BASE / (
    "27_90B_3_cpu_gpu_equivalence_audit_" + STAMP
)

OUT.mkdir(
    parents=True,
    exist_ok=False
)

SUBJECTS = [
    "sub-stroke0001",
    "sub-stroke0005",
    "sub-stroke0037",
    "sub-stroke0079",
    "sub-stroke0094",
    "sub-stroke0097",
    "sub-stroke0113",
]

HU_THRESHOLDS = [150, 250, 500, 1000]

DISTANCE_THRESHOLDS = [1, 2, 3, 5]

# 수치적 동등성 검증용 허용 오차
# 임상적 품질 승인 기준은 아님
MAX_ABS_TOL_MM = 1e-4
MEAN_ABS_TOL_MM = 1e-5
RATE_TOL_PCT = 1e-4

# 한 번에 비교할 voxel 수
COMPARE_CHUNK = 2_000_000

ALLOW_MASK_MODIFICATION = False
ALLOW_AUTO_APPROVAL = False
ALLOW_HOLDOUT_ACCESS = False
ALLOW_MODEL_TRAINING = False
ALLOW_NEW_INFERENCE = False

print("=" * 80)
print("STEP 27-90B-3. CPU-GPU DISTANCE EQUIVALENCE")
print("=" * 80)

print("결과 저장 폴더:", OUT)


# =============================================================================
# 1. 공통 함수
# =============================================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def sha256_file(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest()


def read_csv(path):

    return pd.read_csv(
        path,
        encoding="utf-8-sig"
    )


def read_json(path):

    with Path(path).open(
        encoding="utf-8-sig"
    ) as f:

        return json.load(f)


def save_csv(rows, filename, columns=None):

    pd.DataFrame(
        rows,
        columns=columns
    ).to_csv(
        OUT / filename,
        index=False,
        encoding="utf-8-sig"
    )


def save_json(data, filename):

    with (OUT / filename).open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            data,
            f,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        )


def normalize_subject(value):

    s = str(value).strip()

    m = re.fullmatch(
        r"(?:sub-)?stroke(\d+)",
        s
    )

    if m:
        return (
            "sub-stroke"
            + m.group(1).zfill(4)
        )

    return s


def pct(a, b):

    return float(100 * a / b) if b else None


def safe_mean(values):

    values = [
        float(v)
        for v in values
        if v is not None
        and np.isfinite(v)
    ]

    return (
        float(np.mean(values))
        if values else None
    )


def safe_max(values):

    values = [
        float(v)
        for v in values
        if v is not None
        and np.isfinite(v)
    ]

    return max(values) if values else None


# =============================================================================
# 2. CPU 및 GPU 실행 환경 검증
# =============================================================================

print("\n[1] CPU 및 GPU 실행 환경 검증")

require(
    torch.cuda.is_available(),
    "CUDA GPU를 사용할 수 없습니다."
)

DEVICE = torch.device("cuda:0")

GPU_NAME = torch.cuda.get_device_name(DEVICE)

GPU_MEMORY_GB = (
    torch.cuda.get_device_properties(
        DEVICE
    ).total_memory
    / (1024 ** 3)
)

environment = {
    "GPU": GPU_NAME,
    "DEVICE": str(DEVICE),
    "GPU_MEMORY_GiB": float(GPU_MEMORY_GB),
    "PyTorch": str(torch.__version__),
    "CUDA": torch.version.cuda,
    "NumPy": str(np.__version__),
    "NiBabel": str(nib.__version__),
    "MAX_ABS_TOL_MM": MAX_ABS_TOL_MM,
    "MEAN_ABS_TOL_MM": MEAN_ABS_TOL_MM,
    "RATE_TOL_PCT": RATE_TOL_PCT
}

import scipy

environment["SciPy"] = scipy.__version__

save_json(
    environment,
    "00_실행환경.json"
)

print("GPU:", GPU_NAME)
print("GPU 메모리:", round(GPU_MEMORY_GB, 2), "GiB")
print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)
print("SciPy:", scipy.__version__)
print("CPU-GPU 비교 환경 준비 완료")


# =============================================================================
# 3. 환자 분할 및 보관 평가군 보호
# =============================================================================

print("\n[2] 기존 환자 분할 검증")

for p in [PILOT, SPLIT, FOLD]:

    require(
        p.exists(),
        f"필수 경로 없음: {p}"
    )

split_df = read_csv(SPLIT)
fold_df = read_csv(FOLD)

require(
    {"subject", "split"} <= set(split_df.columns),
    "환자 분할 파일 필수 컬럼 누락"
)

split_df["subject"] = (
    split_df["subject"].map(normalize_subject)
)

require(
    not split_df["subject"].duplicated().any(),
    "환자 분할 중복 발견"
)

dev = set(
    split_df.loc[
        split_df["split"] == "개발자료",
        "subject"
    ]
)

holdout = set(
    split_df.loc[
        split_df["split"] == "보관평가자료",
        "subject"
    ]
)

require(len(dev) == 71, "개발군 수 불일치")
require(len(holdout) == 18, "보관군 수 불일치")
require(len(split_df) == 89, "전체 분할 수 불일치")

require(
    not dev.intersection(holdout),
    "개발군과 보관군 중복"
)

require(
    set(SUBJECTS).issubset(dev),
    "PILOT 환자가 개발군에 포함되지 않음"
)

require(
    not set(SUBJECTS).intersection(holdout),
    "보관군 환자가 PILOT에 포함됨"
)

require(
    {"subject", "validation_fold"}
    <= set(fold_df.columns),
    "Fold 파일 필수 컬럼 누락"
)

fold_df["subject"] = (
    fold_df["subject"].map(normalize_subject)
)

require(
    not fold_df["subject"].duplicated().any(),
    "Fold 환자 중복"
)

require(
    set(fold_df["subject"]) == dev,
    "Fold 환자 구성 불일치"
)

require(
    set(fold_df["validation_fold"])
    == {1, 2, 3, 4, 5},
    "5-Fold 구성 불일치"
)

for fold in range(1, 6):

    valid_count = int(
        (fold_df["validation_fold"] == fold).sum()
    )

    print(
        f"Fold {fold}: "
        f"Train {71 - valid_count}, "
        f"Validation {valid_count}"
    )

print("개발군:", len(dev))
print("보관군:", len(holdout))
print("PILOT:", len(SUBJECTS))
print("환자 분할: PASS")


# =============================================================================
# 4. 실제 27-90B-2 GPU 실행 코드 확인
# =============================================================================

print("\n[3] 기존 GPU 알고리즘 원본 확인")

if GPU_SOURCE_OVERRIDE:

    source_candidates = [
        Path(GPU_SOURCE_OVERRIDE)
    ]

else:

    source_candidates = []

    for root in [BASE, WORK]:

        for directory, subdirs, files in os.walk(root):

            subdirs[:] = [
                d for d in subdirs
                if not d.startswith(".venv")
                and not d.startswith("sub-stroke")
                and d not in [
                    ".git",
                    "__pycache__",
                    "node_modules"
                ]
            ]

            for filename in files:

                if filename in [
                    SOURCE_FILENAME,
                    SOURCE_FILENAME.replace(
                        ".py", "(1).py"
                    )
                ]:

                    source_candidates.append(
                        Path(directory) / filename
                    )

require(
    len(source_candidates) > 0,
    "27-90B-2 실제 GPU 실행 코드 탐색 실패. "
    "GPU_SOURCE_OVERRIDE에 경로를 지정하세요."
)

source_by_hash = {}

for p in source_candidates:

    require(
        p.is_file(),
        f"GPU 원본 코드 없음: {p}"
    )

    source_by_hash.setdefault(
        sha256_file(p),
        p
    )

require(
    len(source_by_hash) == 1,
    "서로 다른 GPU 실행 코드가 여러 개 발견됨. "
    "GPU_SOURCE_OVERRIDE로 실제 파일을 지정하세요."
)

SOURCE_HASH, SOURCE_PATH = next(
    iter(source_by_hash.items())
)

source_text = SOURCE_PATH.read_text(
    encoding="utf-8-sig"
)

source_tree = ast.parse(source_text)

functions = [
    node for node in source_tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name == "mask_distance"
]

require(
    len(functions) == 1,
    "원본 mask_distance 함수 확정 실패"
)

function_node = functions[0]

require(
    [a.arg for a in function_node.args.args]
    == ["mask", "spacing"],
    "기존 GPU 함수 인자 구조 불일치"
)

function_source = ast.get_source_segment(
    source_text,
    function_node
)

require(
    function_source is not None,
    "GPU 함수 원본 추출 실패"
)

# 확인된 실제 실행 코드의 핵심 구현 특성 검사
required_tokens = [
    "np.pad",
    "device=DEVICE",
    "torch.float64",
    ".square()",
    ".amin(dim=-1)",
    ".sqrt_()",
    ".cpu().numpy()"
]

for token in required_tokens:

    require(
        token in function_source,
        f"기존 GPU 구현과 예상 구조 불일치: {token}"
    )

# 전체 원본 스크립트를 실행하지 않고
# 검증 대상 함수만 추출한다.
function_module = ast.Module(
    body=[function_node],
    type_ignores=[]
)

gpu_namespace = {
    "np": np,
    "torch": torch,
    "DEVICE": DEVICE
}

exec(
    compile(
        function_module,
        str(SOURCE_PATH),
        "exec"
    ),
    gpu_namespace
)

gpu_distance = gpu_namespace["mask_distance"]

(OUT / "01_원본GPU거리함수.py").write_text(
    ast.unparse(function_module) + "\n",
    encoding="utf-8"
)

save_json(
    {
        "GPU원본파일": str(SOURCE_PATH),
        "GPU원본SHA256": SOURCE_HASH,
        "원본전체스크립트실행": False,
        "거리함수만추출": True,
        "GPU함수알고리즘변경": False
    },
    "02_GPU원본코드검증.json"
)

print("기존 GPU 코드:", SOURCE_PATH)
print("원본 SHA256:", SOURCE_HASH)
print("기존 GPU 거리 함수 사용: PASS")


# =============================================================================
# 5. 성공한 27-90B-2 결과 폴더 확인
# =============================================================================

print("\n[4] 기존 27-90B-2 분석 결과 검증")

if AUDIT_OVERRIDE:

    audit_candidates = [
        Path(AUDIT_OVERRIDE)
    ]

else:

    audit_candidates = sorted(
        BASE.glob(
            "27_90B_2_high_HU_boundary_audit_*"
        )
    )

valid_audits = []

for folder in audit_candidates:

    summary_path = (
        folder / "16_최종검증요약.json"
    )

    if not summary_path.is_file():
        continue

    s = read_json(summary_path)

    required_conditions = [
        s.get("STEP") == "27-90B-2",
        s.get("개발군수") == 71,
        s.get("보관평가군수") == 18,
        s.get("PILOT환자수") == 7,
        s.get("환자별정량분석완료수") == 7,
        s.get("처리오류수") == 0,
        s.get("QC이미지수") == 21,
        s.get("기술적분석완료") is True,
        s.get("가중치_SHA256_재검증성공") is True,
        s.get("기존입력자료변경없음") is True,
        s.get("경계거리계산장치") == "cuda:0",
        s.get("마스크수정") is False,
        s.get("신규모델추론") is False,
        s.get("신규모델학습") is False,
        s.get("보관군영상접근수") == 0,
        s.get("DWI병변영상접근수") == 0,
        Path(
            s.get("사용한PILOT폴더", "")
        ).resolve() == PILOT.resolve()
    ]

    if all(required_conditions):

        valid_audits.append(
            (folder, s)
        )

require(
    len(valid_audits) == 1,
    "성공한 GPU 분석 결과가 하나로 확정되지 않음. "
    "AUDIT_OVERRIDE를 지정하세요."
)

AUDIT, AUDIT_SUMMARY = valid_audits[0]

AUDIT_INPUT = (
    AUDIT / "01_입력영상_경로검증.csv"
)

AUDIT_RESULT = (
    AUDIT / "04_환자별_고강도HU_경계검증.csv"
)

AUDIT_DISTANCE = (
    AUDIT / "06_고강도HU_경계거리분포.csv"
)

AUDIT_HASH = (
    AUDIT / "13_입력자료_SHA256기록.csv"
)

PILOT_MASK = (
    PILOT / "10_신규마스크_저장경로.csv"
)

PILOT_QC = (
    PILOT / "09_수동QC기록표.csv"
)

WEIGHT_RECORD = (
    AUDIT / "03_모델가중치_SHA256재검증.csv"
)

protected_files = [
    SPLIT,
    FOLD,
    SOURCE_PATH,
    AUDIT_INPUT,
    AUDIT_RESULT,
    AUDIT_DISTANCE,
    AUDIT_HASH,
    AUDIT / "16_최종검증요약.json",
    PILOT_MASK,
    PILOT_QC,
    WEIGHT_RECORD
]

for p in protected_files:

    require(
        p.is_file(),
        f"필수 검증 자료 없음: {p}"
    )

protected_hashes = {
    str(p): sha256_file(p)
    for p in protected_files
}

inputs = read_csv(AUDIT_INPUT)
previous = read_csv(AUDIT_RESULT)
previous_distance = read_csv(AUDIT_DISTANCE)
previous_hash = read_csv(AUDIT_HASH)
pilot_masks = read_csv(PILOT_MASK)

for df in [
    inputs,
    previous,
    previous_distance,
    previous_hash,
    pilot_masks
]:

    require(
        "환자" in df.columns,
        "환자 컬럼 누락"
    )

    df["환자"] = (
        df["환자"].map(normalize_subject)
    )

    require(
        set(df["환자"]) == set(SUBJECTS),
        "기존 결과의 PILOT 환자 구성 불일치"
    )

for df in [
    inputs,
    previous,
    pilot_masks
]:

    require(
        not df["환자"].duplicated().any(),
        "환자별 자료 중복"
    )

require(
    not previous_hash.duplicated(
        ["환자", "자료"]
    ).any(),
    "기존 입력자료 SHA256 기록 중복"
)

inputs = inputs.set_index("환자")
previous = previous.set_index("환자")
pilot_masks = pilot_masks.set_index("환자")

previous_hash = previous_hash.set_index(
    ["환자", "자료"]
)

print("기존 분석 결과:", AUDIT)
print("기존 환자별 결과 검증: PASS")


# =============================================================================
# 6. 실제 모델 가중치 SHA256 재확인
# =============================================================================

print("\n[5] HD-CTBET 가중치 보존 검증")

weight_df = read_csv(WEIGHT_RECORD)

weight_names = {
    "CT_0.model",
    "CT_0.model.pkl"
}

require(
    len(weight_df) == 2
    and set(weight_df["파일명"]) == weight_names,
    "가중치 기록 구성 불일치"
)

weight_results = []

for _, row in weight_df.iterrows():

    p = Path(row["실제경로"])

    require(
        p.is_file(),
        f"가중치 파일 없음: {p}"
    )

    expected = str(
        row["기존SHA256"]
    ).lower()

    actual = sha256_file(p)

    matched = expected == actual

    weight_results.append({
        "파일명": row["파일명"],
        "경로": str(p),
        "기존SHA256": expected,
        "현재SHA256": actual,
        "일치": matched
    })

    protected_hashes[str(p)] = actual

    print(
        row["파일명"],
        "PASS" if matched else "FAIL"
    )

save_csv(
    weight_results,
    "03_가중치SHA256_최종검증.csv"
)

weights_ok = all(
    r["일치"]
    for r in weight_results
)

require(
    weights_ok,
    "기존 PILOT 가중치와 현재 가중치 불일치"
)


# =============================================================================
# 7. 영상 접근 제한 및 입력 자료 동일성 검증
# =============================================================================

access_log = []

FORBIDDEN_TOKENS = [
    "ses-02",
    "dwi",
    "adc",
    "lesion",
    "lesion-msk",
    "infarct",
    "병변"
]


def validate_image_path(path, subject, role):

    require(
        subject in SUBJECTS and subject in dev,
        f"허용하지 않은 환자: {subject}"
    )

    require(
        subject not in holdout,
        f"보관군 접근 시도: {subject}"
    )

    p = Path(path).resolve()

    ids = set(
        re.findall(
            r"sub-stroke\d+",
            str(p).lower()
        )
    )

    require(
        ids == {subject.lower()},
        f"환자 경로 불일치: {p}"
    )

    require(
        not any(
            token in str(p).lower()
            for token in FORBIDDEN_TOKENS
        ),
        f"금지 영상 경로 발견: {p}"
    )

    require(
        role in ["NCCT", "신규마스크"],
        f"허용하지 않은 영상 종류: {role}"
    )

    if role == "NCCT":

        require(
            p.name.lower()
            == f"{subject}_ses-01_ncct.nii.gz",
            f"NCCT 파일명 불일치: {p}"
        )

    else:

        require(
            PILOT.resolve() in p.parents,
            f"PILOT 외부 마스크 접근 시도: {p}"
        )

        require(
            any(
                token in p.name.lower()
                for token in [
                    "hdctbet",
                    "hd_ctbet",
                    "hd-ctbet"
                ]
            ),
            "HD-CTBET 마스크 파일명 불일치"
        )

    require(
        p.is_file(),
        f"입력 파일 없음: {p}"
    )

    return p


def tracked_hash(path, subject, role, purpose):

    access_log.append({
        "환자": subject,
        "자료": role,
        "경로": str(path),
        "접근종류": purpose
    })

    return sha256_file(path)


def tracked_load(path, subject, role):

    access_log.append({
        "환자": subject,
        "자료": role,
        "경로": str(path),
        "접근종류": "NIfTI_HEADER_AND_VOXEL_READ"
    })

    img = nib.load(str(path))

    data = img.get_fdata(
        dtype=np.float32,
        caching="unchanged"
    )

    return img, data


print("\n[6] 기존 입력 영상 SHA256 대조")

path_rows = []

for subject in SUBJECTS:

    ct_path = validate_image_path(
        inputs.loc[subject, "NCCT"],
        subject,
        "NCCT"
    )

    mask_path = validate_image_path(
        inputs.loc[subject, "신규마스크"],
        subject,
        "신규마스크"
    )

    pilot_mask_path = validate_image_path(
        pilot_masks.loc[
            subject,
            "신규마스크경로"
        ],
        subject,
        "신규마스크"
    )

    require(
        mask_path == pilot_mask_path,
        f"{subject}: PILOT과 분석 마스크 경로 불일치"
    )

    for role, path in [
        ("NCCT", ct_path),
        ("신규마스크", mask_path)
    ]:

        recorded = previous_hash.loc[
            (subject, role)
        ]

        require(
            Path(
                recorded["경로"]
            ).resolve() == path,
            f"{subject} {role}: 기존 경로 기록 불일치"
        )

        expected = str(
            recorded["SHA256"]
        ).lower()

        actual = tracked_hash(
            path,
            subject,
            role,
            "PRE_EXECUTION_SHA256"
        )

        require(
            actual == expected,
            f"{subject} {role}: "
            "27-90B-2 입력 파일 해시 불일치"
        )

        if role == "신규마스크":

            pilot_expected = str(
                pilot_masks.loc[
                    subject,
                    "신규마스크SHA256"
                ]
            ).lower()

            require(
                actual == pilot_expected,
                f"{subject}: PILOT 마스크 SHA256 불일치"
            )

        path_rows.append({
            "환자": subject,
            "자료": role,
            "경로": str(path),
            "기존SHA256": expected,
            "현재SHA256": actual,
            "일치": True
        })

    print("입력 파일 검증 PASS:", subject)

save_csv(
    path_rows,
    "04_입력자료_SHA256검증.csv"
)

path_df = pd.DataFrame(path_rows).set_index(
    ["환자", "자료"]
)


# =============================================================================
# 8. CPU 기반 기준 거리 계산 함수
# =============================================================================

def cpu_distance(mask, spacing):

    require(
        mask.ndim == 3,
        "3D 마스크가 아님"
    )

    result = np.zeros(
        mask.shape,
        dtype=np.float32
    )

    if not mask.any():
        return result

    bounds = []

    for axis in range(3):

        other = tuple(
            i for i in range(3)
            if i != axis
        )

        occupied = np.flatnonzero(
            mask.any(axis=other)
        )

        bounds.append(
            slice(
                int(occupied[0]),
                int(occupied[-1]) + 1
            )
        )

    bounds = tuple(bounds)

    padded = np.pad(
        mask[bounds],
        1,
        mode="constant",
        constant_values=False
    )

    # 원래 CPU 코드와 동일한 SciPy EDT 사용
    distance = ndi.distance_transform_edt(
        padded,
        sampling=spacing
    )

    result[bounds] = (
        distance[
            1:-1,
            1:-1,
            1:-1
        ].astype(np.float32)
    )

    return result


# =============================================================================
# 9. CPU-GPU 전체 voxel 비교 함수
# =============================================================================

def compare_distances(cpu, gpu, mask):

    require(
        cpu.shape == gpu.shape == mask.shape,
        "거리 배열 shape 불일치"
    )

    cpu_flat = cpu.reshape(-1)
    gpu_flat = gpu.reshape(-1)
    mask_flat = mask.reshape(-1)

    absolute_sum = 0.0
    squared_sum = 0.0
    max_error = 0.0

    inside_count = 0
    exact_count = 0
    over_tolerance = 0

    nonfinite_count = 0
    nonpositive_inside = 0
    nonzero_outside = 0

    thresholds = {
        t: 0
        for t in DISTANCE_THRESHOLDS
    }

    for start in range(
        0,
        mask_flat.size,
        COMPARE_CHUNK
    ):

        stop = min(
            start + COMPARE_CHUNK,
            mask_flat.size
        )

        m = mask_flat[start:stop]

        c = cpu_flat[start:stop]
        g = gpu_flat[start:stop]

        nonfinite_count += int(
            (
                ~np.isfinite(c)
                | ~np.isfinite(g)
            ).sum()
        )

        nonzero_outside += int(
            (
                (c[~m] != 0)
                | (g[~m] != 0)
            ).sum()
        )

        if not m.any():
            continue

        c = c[m].astype(np.float64)
        g = g[m].astype(np.float64)

        nonpositive_inside += int(
            (
                (c <= 0)
                | (g <= 0)
            ).sum()
        )

        diff = np.abs(c - g)

        inside_count += int(diff.size)

        exact_count += int(
            (diff == 0).sum()
        )

        absolute_sum += float(
            diff.sum(dtype=np.float64)
        )

        squared_sum += float(
            np.square(diff).sum(
                dtype=np.float64
            )
        )

        max_error = max(
            max_error,
            float(diff.max())
        )

        over_tolerance += int(
            (diff > MAX_ABS_TOL_MM).sum()
        )

        for t in DISTANCE_THRESHOLDS:

            thresholds[t] += int(
                (
                    (c <= t) != (g <= t)
                ).sum()
            )

    require(
        inside_count > 0,
        "거리 비교 대상 voxel 없음"
    )

    return {
        "비교voxel수": inside_count,
        "완전일치voxel수": exact_count,
        "완전일치율_pct": pct(
            exact_count,
            inside_count
        ),
        "MAE_mm": absolute_sum / inside_count,
        "RMSE_mm": float(
            np.sqrt(
                squared_sum / inside_count
            )
        ),
        "최대절대오차_mm": max_error,
        "허용오차초과voxel수": over_tolerance,
        "비유한거리voxel수": nonfinite_count,
        "마스크내부비양수거리수": nonpositive_inside,
        "마스크외부비영거리수": nonzero_outside,
        "1mm분류불일치수": thresholds[1],
        "2mm분류불일치수": thresholds[2],
        "3mm분류불일치수": thresholds[3],
        "5mm분류불일치수": thresholds[5]
    }


def technical_pass(result):

    return (
        result["최대절대오차_mm"]
        <= MAX_ABS_TOL_MM

        and result["MAE_mm"]
        <= MEAN_ABS_TOL_MM

        and result["허용오차초과voxel수"] == 0
        and result["비유한거리voxel수"] == 0
        and result["마스크내부비양수거리수"] == 0
        and result["마스크외부비영거리수"] == 0
    )


# =============================================================================
# 10. 합성 마스크를 이용한 기본 알고리즘 검증
# =============================================================================

print("\n[7] 합성 3D 마스크 CPU-GPU 비교")

synthetic_cases = []

# Case 1. 일반적인 직육면체
m1 = np.zeros((23, 27, 15), dtype=bool)
m1[3:20, 4:23, 2:13] = True

synthetic_cases.append(
    ("BOX_ISOTROPIC", m1, (1., 1., 1.))
)

# Case 2. 비등방성 voxel 간격
synthetic_cases.append(
    (
        "BOX_ANISOTROPIC",
        m1.copy(),
        (0.46875, 0.46875, 2.0)
    )
)

# Case 3. 내부 구멍이 존재하는 마스크
m2 = m1.copy()
m2[9:13, 10:15, 5:9] = False

synthetic_cases.append(
    (
        "INTERNAL_HOLE",
        m2,
        (0.5, 0.7, 2.0)
    )
)

# Case 4. 배열 경계에 닿는 마스크
m3 = np.zeros((17, 19, 11), dtype=bool)
m3[:12, :15, :8] = True

synthetic_cases.append(
    (
        "TOUCH_ARRAY_EDGE",
        m3,
        (0.8, 0.8, 3.0)
    )
)

# Case 5. 모든 voxel이 foreground
m4 = np.ones((9, 13, 7), dtype=bool)

synthetic_cases.append(
    (
        "ALL_FOREGROUND",
        m4,
        (0.5, 1.0, 2.0)
    )
)

# Case 6. 단일 voxel
m5 = np.zeros((9, 9, 9), dtype=bool)
m5[4, 4, 4] = True

synthetic_cases.append(
    (
        "SINGLE_VOXEL",
        m5,
        (0.4, 0.8, 2.5)
    )
)

# Case 7. 서로 떨어진 연결요소
m6 = np.zeros((21, 25, 17), dtype=bool)
m6[2:7, 3:10, 1:6] = True
m6[13:20, 15:23, 9:16] = True

synthetic_cases.append(
    (
        "MULTIPLE_COMPONENTS",
        m6,
        (0.6, 0.9, 2.0)
    )
)

synthetic_rows = []

for name, mask, spacing in synthetic_cases:

    # 합성자료에서는 전체 배열 padding을 이용해
    # 원래 SciPy CPU 기준과 직접 비교한다.
    full_cpu = ndi.distance_transform_edt(
        np.pad(
            mask,
            1,
            mode="constant",
            constant_values=False
        ),
        sampling=spacing
    )[1:-1, 1:-1, 1:-1].astype(
        np.float32
    )

    cropped_cpu = cpu_distance(
        mask,
        spacing
    )

    crop_equal = bool(
        np.array_equal(
            full_cpu,
            cropped_cpu
        )
    )

    gpu = gpu_distance(
        mask,
        spacing
    )

    result = compare_distances(
        full_cpu,
        gpu,
        mask
    )

    passed = (
        crop_equal
        and technical_pass(result)
        and all(
            result[f"{t}mm분류불일치수"] == 0
            for t in DISTANCE_THRESHOLDS
        )
    )

    synthetic_rows.append({
        "검증케이스": name,
        "CPU전체배열_축소배열일치": crop_equal,
        "spacing_x": spacing[0],
        "spacing_y": spacing[1],
        "spacing_z": spacing[2],
        **result,
        "판정": "PASS" if passed else "FAIL"
    })

    print(
        name,
        "| Max error:",
        result["최대절대오차_mm"],
        "|",
        "PASS" if passed else "FAIL"
    )

    del full_cpu, cropped_cpu, gpu

save_csv(
    synthetic_rows,
    "05_합성마스크_CPU_GPU검증.csv"
)

synthetic_ok = all(
    r["판정"] == "PASS"
    for r in synthetic_rows
)

require(
    synthetic_ok,
    "합성 마스크 거리 계산 검증 실패"
)

del synthetic_cases, synthetic_rows

gc.collect()
torch.cuda.empty_cache()

print("합성 마스크 7종 검증: PASS")


# =============================================================================
# 11. 고강도 HU 거리 분류 및 기존 결과 재현 함수
# =============================================================================

def distance_bands(values):

    return [
        int(
            ((values > 0) & (values <= 1)).sum()
        ),
        int(
            ((values > 1) & (values <= 2)).sum()
        ),
        int(
            ((values > 2) & (values <= 3)).sum()
        ),
        int(
            ((values > 3) & (values <= 5)).sum()
        ),
        int(
            (values > 5).sum()
        )
    ]


def same_rate(actual, expected):

    if actual is None:

        return bool(pd.isna(expected))

    if pd.isna(expected):
        return False

    return bool(
        abs(
            float(actual) - float(expected)
        ) <= RATE_TOL_PCT
    )


def verify_previous_bands(
    subject,
    threshold,
    cpu_counts,
    gpu_counts,
    high_count
):

    rows = previous_distance.loc[
        (
            previous_distance["환자"]
            == subject
        )
        & (
            previous_distance["HU임계값"]
            == threshold
        )
    ].copy()

    require(
        len(rows) == 5,
        f"{subject}: HU {threshold} 기존 거리 구간 누락"
    )

    rows = rows.sort_values("거리하한_mm")

    require(
        rows["거리하한_mm"].tolist()
        == [0, 1, 2, 3, 5],
        f"{subject}: 거리 구간 하한 불일치"
    )

    upper = pd.to_numeric(
        rows["거리상한_mm"],
        errors="raise"
    ).to_numpy(dtype=float)

    require(
        np.array_equal(
            upper,
            np.array([1, 2, 3, 5, np.inf])
        ),
        f"{subject}: 거리 구간 상한 불일치"
    )

    require(
        (
            rows["고강도전체voxel수"]
            == high_count
        ).all(),
        f"{subject}: 기존 고강도 voxel 수 불일치"
    )

    old_counts = rows[
        "해당거리voxel수"
    ].astype(int).tolist()

    return [
        {
            "환자": subject,
            "HU임계값": threshold,
            "거리구간": band,
            "CPUvoxel수": int(c),
            "GPUvoxel수": int(g),
            "기존27_90B_2voxel수": int(o),
            "CPU_GPU일치": c == g,
            "GPU_기존결과일치": g == o,
            "CPU_기존결과일치": c == o
        }

        for band, c, g, o in zip(
            [
                "0-1mm",
                "1-2mm",
                "2-3mm",
                "3-5mm",
                ">5mm"
            ],
            cpu_counts,
            gpu_counts,
            old_counts
        )
    ]


# =============================================================================
# 12. 실제 PILOT 환자 7명 검증
# =============================================================================

print("\n[8] 실제 환자 CPU-GPU 거리 계산 비교")

patient_rows = []
hu_rows = []
band_rows = []
errors = []

for index, subject in enumerate(
    SUBJECTS,
    start=1
):

    print("\n" + "-" * 80)
    print(f"[{index}/7] {subject}")

    try:

        ct_path = Path(
            path_df.loc[
                (subject, "NCCT"),
                "경로"
            ]
        )

        mask_path = Path(
            path_df.loc[
                (subject, "신규마스크"),
                "경로"
            ]
        )

        ct_img, ct = tracked_load(
            ct_path,
            subject,
            "NCCT"
        )

        mask_img, mask_data = tracked_load(
            mask_path,
            subject,
            "신규마스크"
        )

        require(
            len(ct_img.shape) == 3,
            "NCCT가 3D 영상이 아님"
        )

        require(
            ct_img.header.get_xyzt_units()[0]
            == "mm",
            "NCCT 공간 단위 미확정"
        )

        require(
            ct_img.shape == mask_img.shape,
            "CT와 마스크 shape 불일치"
        )

        require(
            np.allclose(
                ct_img.affine,
                mask_img.affine,
                atol=1e-4,
                rtol=0
            ),
            "CT와 마스크 affine 불일치"
        )

        require(
            np.isfinite(ct).all(),
            "NCCT 비유한 값 존재"
        )

        require(
            np.isin(mask_data, [0, 1]).all(),
            "이진 마스크 형식 오류"
        )

        mask = mask_data > 0

        require(
            mask.any(),
            "빈 마스크"
        )

        del mask_data

        A = ct_img.affine[:3, :3]

        G = A.T @ A

        spacing = np.sqrt(np.diag(G))

        require(
            np.isfinite(spacing).all()
            and (spacing > 0).all(),
            "잘못된 voxel spacing"
        )

        require(
            np.allclose(
                G / np.outer(spacing, spacing),
                np.eye(3),
                atol=1e-4,
                rtol=0
            ),
            "비직교 격자: Euclidean 거리 검증 불가"
        )

        voxel_ml = float(
            abs(np.linalg.det(A)) / 1000
        )

        print("영상 shape:", ct_img.shape)
        print("Voxel spacing:", spacing.tolist())
        print("마스크 voxel 수:", int(mask.sum()))

        # ---------------------------------------------------------------------
        # 12-1. CPU 기준 거리 계산
        # ---------------------------------------------------------------------

        start = time.perf_counter()

        cpu = cpu_distance(
            mask,
            spacing
        )

        cpu_sec = time.perf_counter() - start

        print(
            "CPU 거리 계산 완료:",
            round(cpu_sec, 3),
            "초"
        )

        # ---------------------------------------------------------------------
        # 12-2. 기존 GPU 알고리즘 계산
        # ---------------------------------------------------------------------

        torch.cuda.empty_cache()

        torch.cuda.reset_peak_memory_stats(
            DEVICE
        )

        torch.cuda.synchronize(DEVICE)

        start = time.perf_counter()

        gpu = gpu_distance(
            mask,
            spacing
        )

        torch.cuda.synchronize(DEVICE)

        gpu_sec = time.perf_counter() - start

        gpu_memory_gb = (
            torch.cuda.max_memory_allocated(
                DEVICE
            ) / (1024 ** 3)
        )

        print(
            "GPU 거리 계산 완료:",
            round(gpu_sec, 3),
            "초"
        )

        print(
            "GPU 최대 PyTorch 할당 메모리:",
            round(gpu_memory_gb, 3),
            "GiB"
        )

        # ---------------------------------------------------------------------
        # 12-3. 마스크 전체 voxel 거리 비교
        # ---------------------------------------------------------------------

        comparison = compare_distances(
            cpu,
            gpu,
            mask
        )

        numeric_ok = technical_pass(
            comparison
        )

        all_voxel_classification_ok = all(
            comparison[
                f"{t}mm분류불일치수"
            ] == 0

            for t in DISTANCE_THRESHOLDS
        )

        # ---------------------------------------------------------------------
        # 12-4. 고강도 HU 임계값별 거리 분류
        # ---------------------------------------------------------------------

        local_hu_rows = []
        local_band_rows = []

        for threshold in HU_THRESHOLDS:

            high = mask & (ct >= threshold)

            high_count = int(high.sum())

            c = cpu[high]
            g = gpu[high]

            cpu_counts = distance_bands(c)
            gpu_counts = distance_bands(g)

            require(
                sum(cpu_counts) == high_count,
                "CPU 거리 구간 합계 불일치"
            )

            require(
                sum(gpu_counts) == high_count,
                "GPU 거리 구간 합계 불일치"
            )

            cpu_near = int(
                (c <= 2).sum()
            )

            gpu_near = int(
                (g <= 2).sum()
            )

            class_mismatch = {
                t: int(
                    ((c <= t) != (g <= t)).sum()
                )
                for t in DISTANCE_THRESHOLDS
            }

            diff = np.abs(
                c.astype(np.float64)
                - g.astype(np.float64)
            )

            local_hu_rows.append({
                "환자": subject,
                "HU임계값": threshold,
                "고강도voxel수": high_count,
                "고강도부피_mL": (
                    high_count * voxel_ml
                ),
                "CPU_2mm이내비율_pct": pct(
                    cpu_near,
                    high_count
                ),
                "GPU_2mm이내비율_pct": pct(
                    gpu_near,
                    high_count
                ),
                "1mm분류불일치수": class_mismatch[1],
                "2mm분류불일치수": class_mismatch[2],
                "3mm분류불일치수": class_mismatch[3],
                "5mm분류불일치수": class_mismatch[5],
                "최대절대오차_mm": (
                    float(diff.max())
                    if high_count else None
                ),
                "MAE_mm": (
                    float(diff.mean())
                    if high_count else None
                ),
                "거리분류일치": all(
                    x == 0
                    for x in class_mismatch.values()
                )
            })

            local_band_rows.extend(
                verify_previous_bands(
                    subject,
                    threshold,
                    cpu_counts,
                    gpu_counts,
                    high_count
                )
            )

            del high, c, g, diff

        # ---------------------------------------------------------------------
        # 12-5. 기존 27-90B-2 주요 결과 재현
        # ---------------------------------------------------------------------

        high250 = mask & (ct >= 250)

        n250 = int(high250.sum())

        old_result = previous.loc[subject]

        gpu250 = gpu[high250]

        near250 = int(
            (gpu250 <= 2).sum()
        )

        near_rate = pct(
            near250,
            n250
        )

        high_rate = pct(
            n250,
            int(mask.sum())
        )

        old_hu_count_ok = (
            n250
            == int(
                old_result["HU250이상voxel수"]
            )
        )

        old_hu_rate_ok = same_rate(
            high_rate,
            old_result["HU250이상비율_pct"]
        )

        old_near_rate_ok = same_rate(
            near_rate,
            old_result["고강도2mm이내비율_pct"]
        )

        old_volume_ok = bool(
            abs(
                int(mask.sum()) * voxel_ml
                - float(
                    old_result["신규마스크부피_mL"]
                )
            ) <= 1e-4
        )

        old_median_ok = same_rate(
            float(np.median(gpu250))
            if n250 else None,
            old_result["고강도거리중앙값_mm"]
        )

        old_p95_ok = same_rate(
            float(np.percentile(gpu250, 95))
            if n250 else None,
            old_result["고강도거리95백분위_mm"]
        )

        hu_class_ok = all(
            row["거리분류일치"]
            for row in local_hu_rows
        )

        bands_ok = all(
            row["CPU_GPU일치"]
            and row["GPU_기존결과일치"]
            and row["CPU_기존결과일치"]

            for row in local_band_rows
        )

        previous_ok = all([
            old_hu_count_ok,
            old_hu_rate_ok,
            old_near_rate_ok,
            old_volume_ok,
            old_median_ok,
            old_p95_ok,
            bands_ok
        ])

        patient_ok = all([
            numeric_ok,
            all_voxel_classification_ok,
            hu_class_ok,
            previous_ok
        ])

        patient_rows.append({
            "환자": subject,
            "spacing_x_mm": float(spacing[0]),
            "spacing_y_mm": float(spacing[1]),
            "spacing_z_mm": float(spacing[2]),
            "CPU계산시간_초": float(cpu_sec),
            "GPU계산시간_초": float(gpu_sec),
            "CPU_GPU시간비": (
                float(cpu_sec / gpu_sec)
                if gpu_sec > 0 else None
            ),
            "GPU최대할당메모리_GiB": float(
                gpu_memory_gb
            ),
            **comparison,
            "고강도거리분류일치": hu_class_ok,
            "전체voxel거리분류일치": (
                all_voxel_classification_ok
            ),
            "기존HU250voxel수일치": old_hu_count_ok,
            "기존HU250비율일치": old_hu_rate_ok,
            "기존2mm이내비율일치": old_near_rate_ok,
            "기존마스크부피일치": old_volume_ok,
            "기존거리중앙값일치": old_median_ok,
            "기존거리95백분위일치": old_p95_ok,
            "기존거리구간일치": bands_ok,
            "기존27_90B_2재현": previous_ok,
            "CPU_GPU수치동등성": numeric_ok,
            "판정": "PASS" if patient_ok else "REVIEW"
        })

        hu_rows.extend(local_hu_rows)
        band_rows.extend(local_band_rows)

        print(
            "최대 절대 오차:",
            comparison["최대절대오차_mm"],
            "mm"
        )

        print(
            "평균 절대 오차:",
            comparison["MAE_mm"],
            "mm"
        )

        print(
            "전체 voxel 완전 일치율:",
            comparison["완전일치율_pct"],
            "%"
        )

        print(
            "2mm 분류 불일치:",
            comparison["2mm분류불일치수"]
        )

        print(
            "기존 27-90B-2 재현:",
            previous_ok
        )

        print(
            "최종 기술적 판정:",
            "PASS" if patient_ok else "REVIEW"
        )

        del ct_img, mask_img
        del ct, mask, cpu, gpu
        del high250, gpu250

    except Exception as e:

        errors.append({
            "환자": subject,
            "오류": str(e),
            "상세": traceback.format_exc()
        })

        print("ERROR:", subject, e)

        # 메모리 문제 발생 후 후속 환자에서
        # 연쇄 오류가 발생하지 않도록 중단
        if isinstance(e, torch.cuda.OutOfMemoryError):
            print("GPU 메모리 부족으로 분석 중단")
            break

    finally:

        gc.collect()
        torch.cuda.empty_cache()

        save_csv(
            patient_rows,
            "06_환자별_CPU_GPU검증_진행중.csv"
        )

        save_csv(
            errors,
            "13_처리오류.csv",
            columns=["환자", "오류", "상세"]
        )


# =============================================================================
# 13. 기술적 분석 결과 저장
# =============================================================================

print("\n[9] CPU-GPU 검증 결과 저장")

save_csv(
    patient_rows,
    "06_환자별_CPU_GPU검증.csv"
)

save_csv(
    hu_rows,
    "07_HU임계값별_거리분류검증.csv"
)

save_csv(
    band_rows,
    "08_기존거리구간_재현성검증.csv"
)

save_csv(
    errors,
    "13_처리오류.csv",
    columns=["환자", "오류", "상세"]
)

completed = (
    len(patient_rows) == 7
    and len(errors) == 0
    and len(hu_rows) == 28
    and len(band_rows) == 140
)

distance_ok = (
    completed
    and all(
        row["판정"] == "PASS"
        for row in patient_rows
    )
)

previous_reproduced = (
    completed
    and all(
        row["기존27_90B_2재현"]
        for row in patient_rows
    )
)


# =============================================================================
# 14. 기존 영상 QC 검토 근거 정리
# =============================================================================

print("\n[10] PILOT 환자별 QC 검토 근거 정리")

# 이전 대화에서 검토한 대표 단면의 관찰 내용
# 임상의의 최종 해부학적 승인 기록이 아님
# 실제 수동 QC 기록표에는 자동 반영하지 않는다.

review_notes = {
    "sub-stroke0001": {
        "개선사항": (
            "기존 하부 수평 절단 감소 및 "
            "소뇌 인접 영역 포함 개선"
        ),
        "잔여주의사항": (
            "상부 피질 및 두개저 경계 확인 필요"
        ),
        "추가고강도QC검토": False,
        "우선순위": "NORMAL"
    },

    "sub-stroke0005": {
        "개선사항": (
            "기존 중앙 띠 형태 제한 개선, "
            "상부 및 하부 영역 포함 증가"
        ),
        "잔여주의사항": (
            "최하부 Atlas 포함률 및 "
            "두개저 외부 조직 가능성"
        ),
        "추가고강도QC검토": False,
        "우선순위": "HIGH"
    },

    "sub-stroke0037": {
        "개선사항": (
            "하부 분석 영역 누락 및 "
            "수평 절단 현상 개선"
        ),
        "잔여주의사항": (
            "상부 피질 과소 분할 가능성, "
            "Atlas 중첩 제외량 및 내부 고강도 영역"
        ),
        "추가고강도QC검토": True,
        "우선순위": "HIGH"
    },

    "sub-stroke0079": {
        "개선사항": (
            "광범위한 하부 누락 영역 개선"
        ),
        "잔여주의사항": (
            "두개골 인접 고강도 영역 과잉 포함 가능성. "
            "Sagittal 93 및 Axial 64 단면 주의"
        ),
        "추가고강도QC검토": True,
        "우선순위": "HIGH"
    },

    "sub-stroke0094": {
        "개선사항": (
            "하부 분석 영역 포함 증가 및 "
            "비대칭 내부 구조의 전반적 보존"
        ),
        "잔여주의사항": (
            "두개저 및 외곽 경계 확인. "
            "기존 CTP 관측 범위 경고 유지"
        ),
        "추가고강도QC검토": False,
        "우선순위": "HIGH"
    },

    "sub-stroke0097": {
        "개선사항": (
            "기존 중앙 띠 형태 제한 개선 및 "
            "상하부 분석 영역 포함 증가"
        ),
        "잔여주의사항": (
            "전두부와 측면 피질 과소 분할 가능성. "
            "Coronal 428, 434 및 "
            "Sagittal 52, 73 단면 주의"
        ),
        "추가고강도QC검토": True,
        "우선순위": "HIGH"
    },

    "sub-stroke0113": {
        "개선사항": (
            "소뇌 및 하부 분석 영역 포함 증가"
        ),
        "잔여주의사항": (
            "상부 및 전두부 제외 영역, "
            "낮은 Atlas 포함률. "
            "기존 MTT 이상값 경고 유지"
        ),
        "추가고강도QC검토": True,
        "우선순위": "HIGHEST"
    }
}

qc_review_rows = []

result_map = {
    row["환자"]: row
    for row in patient_rows
}

for subject in SUBJECTS:

    row = result_map.get(subject, {})

    qc_review_rows.append({
        "환자": subject,

        "기존대표단면QC검토": True,

        **review_notes[subject],

        "CPU_GPU기술적판정":
            row.get("판정", "NOT_COMPLETED"),

        "HDCTBET기본후보유지제안": True,

        "전체추론후보적용제안": (
            "CONDITIONAL_REVIEW"
            if row.get("판정") == "PASS"
            else "HOLD"
        ),

        "실제뇌분할정확도확정": False,

        "최종학습마스크승인": False,

        "신규후보최종판정": "PENDING",

        "검토자": "",

        "검토근거": "",

        "관찰근거유형":
            "대화에서 검토한 대표 단면 PNG",

        "기존QC자동수정": False
    })

save_csv(
    qc_review_rows,
    "09_PILOT_QC검토근거_정리.csv"
)

print("환자별 QC 관찰 근거 7명 기록")
print("기존 수동 QC 기록 자동 수정 없음")


# =============================================================================
# 15. 기존 수동 QC 승인 조건 확인
# =============================================================================

print("\n[11] 실제 PILOT 수동 QC 승인 상태 확인")

qc_df = read_csv(PILOT_QC)

required_qc_columns = {
    "환자",
    "신규후보최종판정",
    "검토자",
    "검토근거"
}

require(
    required_qc_columns <= set(qc_df.columns),
    "기존 QC 기록표 필수 컬럼 누락"
)

qc_df["환자"] = (
    qc_df["환자"].map(normalize_subject)
)

require(
    len(qc_df) == 7
    and set(qc_df["환자"]) == set(SUBJECTS)
    and not qc_df["환자"].duplicated().any(),
    "기존 QC 기록표 환자 구성 불일치"
)


def nonempty(value):

    return (
        not pd.isna(value)
        and bool(str(value).strip())
    )


approval_rows = []

for _, row in qc_df.iterrows():

    subject = row["환자"]

    decision_ok = (
        str(
            row["신규후보최종판정"]
        ).strip().upper() == "PASS"
    )

    reviewer_ok = nonempty(
        row["검토자"]
    )

    evidence_ok = nonempty(
        row["검토근거"]
    )

    approved = all([
        decision_ok,
        reviewer_ok,
        evidence_ok
    ])

    approval_rows.append({
        "환자": subject,
        "기존최종판정": str(
            row["신규후보최종판정"]
        ),
        "PASS기록존재": decision_ok,
        "검토자기록존재": reviewer_ok,
        "검토근거기록존재": evidence_ok,
        "기존승인조건충족": approved,
        "자동승인수행": False
    })

save_csv(
    approval_rows,
    "10_기존수동QC_승인조건검증.csv"
)

manual_approved_count = sum(
    r["기존승인조건충족"]
    for r in approval_rows
)

print(
    "기존 수동 QC 승인 조건:",
    f"{manual_approved_count}/7명"
)


# =============================================================================
# 16. 원본 자료 및 기존 결과 보존 검증
# =============================================================================

print("\n[12] 원본 자료 보존 여부 검증")

protection_rows = []

for path_string, before in protected_hashes.items():

    p = Path(path_string)

    after = (
        sha256_file(p)
        if p.is_file()
        else None
    )

    protection_rows.append({
        "자료종류": "기존기록_코드_가중치",
        "경로": str(p),
        "실행전_SHA256": before,
        "실행후_SHA256": after,
        "변경없음": before == after
    })

for row in path_rows:

    subject = row["환자"]
    role = row["자료"]
    path = Path(row["경로"])

    after = tracked_hash(
        path,
        subject,
        role,
        "POST_EXECUTION_SHA256"
    ) if path.is_file() else None

    protection_rows.append({
        "자료종류": role,
        "경로": str(path),
        "실행전_SHA256": row["현재SHA256"],
        "실행후_SHA256": after,
        "변경없음": (
            row["현재SHA256"] == after
        )
    })

save_csv(
    protection_rows,
    "11_기존자료_보존검증.csv"
)

unchanged = all(
    r["변경없음"]
    for r in protection_rows
)

print("기존 자료 변경 없음:", unchanged)


# =============================================================================
# 17. 실제 코드 내 영상 접근 기록 검증
# =============================================================================

print("\n[13] 영상 접근 기록 검증")

save_csv(
    access_log,
    "12_실제영상접근기록.csv"
)

holdout_access = sum(
    r["환자"] in holdout
    for r in access_log
)

outside_access = sum(
    r["환자"] not in SUBJECTS
    for r in access_log
)

forbidden_access = sum(
    any(
        token in r["경로"].lower()
        for token in FORBIDDEN_TOKENS
    )
    for r in access_log
)

voxel_access = [
    r for r in access_log
    if r["접근종류"]
    == "NIfTI_HEADER_AND_VOXEL_READ"
]

access_ok = (
    holdout_access == 0
    and outside_access == 0
    and forbidden_access == 0
    and len(voxel_access) == 14
    and {
        (r["환자"], r["자료"])
        for r in voxel_access
    } == {
        (subject, role)
        for subject in SUBJECTS
        for role in ["NCCT", "신규마스크"]
    }
)

print("보관군 접근 기록:", holdout_access)
print("허용 외 환자 접근:", outside_access)
print("금지 영상 접근:", forbidden_access)
print("NIfTI 로딩 기록:", len(voxel_access))


# =============================================================================
# 18. 전체 실행 전 기술적 승인 조건
# =============================================================================

print("\n[14] 최종 기술적 검증")

technical_ok = all([
    synthetic_ok,
    completed,
    distance_ok,
    previous_reproduced,
    weights_ok,
    unchanged,
    access_ok
])

full_preconditions = (
    technical_ok
    and manual_approved_count == 7
)

conditions = [
    {
        "검증항목": "합성마스크_CPU_GPU비교",
        "통과": synthetic_ok
    },
    {
        "검증항목": "PILOT7명_정량검증완료",
        "통과": completed
    },
    {
        "검증항목": "실제환자_CPU_GPU동등성",
        "통과": distance_ok
    },
    {
        "검증항목": "기존27_90B_2결과재현",
        "통과": previous_reproduced
    },
    {
        "검증항목": "모델가중치SHA256일치",
        "통과": weights_ok
    },
    {
        "검증항목": "기존자료보존",
        "통과": unchanged
    },
    {
        "검증항목": "영상접근제한준수",
        "통과": access_ok
    },
    {
        "검증항목": "기존수동QC7명승인",
        "통과": manual_approved_count == 7
    }
]

save_csv(
    conditions,
    "14_전체실행_필수조건검증.csv"
)

for row in conditions:

    print(
        "[PASS]" if row["통과"] else "[REVIEW]",
        row["검증항목"]
    )


# =============================================================================
# 19. 최종 검증 요약
# =============================================================================

if not completed or not unchanged or not access_ok:

    final_status = "FAIL_EXECUTION_OR_DATA_INTEGRITY"

elif not technical_ok:

    final_status = "REVIEW_NUMERICAL_EQUIVALENCE"

elif manual_approved_count != 7:

    final_status = "PASS_TECHNICAL_REVIEW_MANUAL_QC"

else:

    final_status = (
        "PASS_TECHNICAL_READY_FOR_SEPARATE_FULL_APPROVAL"
    )

summary = {
    "STEP": STEP,

    "GPU": GPU_NAME,

    "GPU장치": str(DEVICE),

    "PyTorch": str(torch.__version__),

    "CUDA": torch.version.cuda,

    "개발군수": len(dev),

    "보관군수": len(holdout),

    "PILOT환자수": len(SUBJECTS),

    "합성마스크검증수": 7,

    "합성마스크검증통과": synthetic_ok,

    "실제환자분석완료수": len(patient_rows),

    "실제환자PASS수": sum(
        row["판정"] == "PASS"
        for row in patient_rows
    ),

    "처리오류수": len(errors),

    "HU임계값검증행수": len(hu_rows),

    "거리구간검증행수": len(band_rows),

    "전체환자최대절대오차_mm": safe_max([
        row["최대절대오차_mm"]
        for row in patient_rows
    ]),

    "환자별MAE평균_mm": safe_mean([
        row["MAE_mm"]
        for row in patient_rows
    ]),

    "환자별완전일치율평균_pct": safe_mean([
        row["완전일치율_pct"]
        for row in patient_rows
    ]),

    "전체voxel_2mm분류불일치수": sum(
        row["2mm분류불일치수"]
        for row in patient_rows
    ),

    "HU250_2mm분류불일치수": sum(
        row["2mm분류불일치수"]
        for row in hu_rows
        if row["HU임계값"] == 250
    ),

    "고강도전체거리구간불일치수": sum(
        not row["CPU_GPU일치"]
        for row in band_rows
    ),

    "기존27_90B_2거리구간불일치수": sum(
        not row["GPU_기존결과일치"]
        for row in band_rows
    ),

    "CPU평균계산시간_초": safe_mean([
        row["CPU계산시간_초"]
        for row in patient_rows
    ]),

    "GPU평균계산시간_초": safe_mean([
        row["GPU계산시간_초"]
        for row in patient_rows
    ]),

    "GPU최대할당메모리_GiB": safe_max([
        row["GPU최대할당메모리_GiB"]
        for row in patient_rows
    ]),

    "CPU_GPU동등성검증": distance_ok,

    "기존27_90B_2결과재현": previous_reproduced,

    "가중치SHA256재검증": weights_ok,

    "기존자료변경없음": unchanged,

    "보관군영상접근기록수": holdout_access,

    "허용외환자접근기록수": outside_access,

    "금지영상접근기록수": forbidden_access,

    "NIfTI로딩기록수": len(voxel_access),

    "신규모델추론": False,

    "신규모델학습": False,

    "마스크수정": False,

    "환자자동제외": False,

    "팀원모델통합": False,

    "기존QC자동수정": False,

    "기존수동QC승인조건충족환자수":
        manual_approved_count,

    "기술적필수조건충족": technical_ok,

    "전체실행사전조건충족": full_preconditions,

    "전체실행자동승인": False,

    "실제뇌분할정확도확정": False,

    "사전학습데이터독립성확정": False,

    "최종학습마스크승인": False,

    "STEP27_90C실행승인": False,

    "사용한GPU코드": str(SOURCE_PATH),

    "사용한GPU코드SHA256": SOURCE_HASH,

    "사용한PILOT폴더": str(PILOT),

    "사용한27_90B_2폴더": str(AUDIT),

    "결과폴더": str(OUT),

    "종합판정": final_status
}

save_json(
    summary,
    "15_최종검증요약.json"
)

policy = {
    "STEP": STEP,

    "GPU알고리즘변경": False,

    "27_90B_2전체재실행필요":
        not technical_ok,

    "마스크재생성필요": False,

    "고강도HU일괄제거": False,

    "기존QC자동PASS": False,

    "HDCTBET기본후보유지제안":
        technical_ok,

    "후속실행원칙": [
        "CPU-GPU 수치 불일치가 있으면 거리 의존 결과만 검토",
        "기존 QC 관찰 내용과 실제 승인 기록을 구분",
        "전체 환자 추론 전 별도 사용자 승인",
        "기존 환자 분할 및 보관군 접근 제한 유지",
        "HD-CTBET 원본 마스크 및 가중치 보존",
        "전체 마스크 품질 확인 전 27-90C 자동 진행 금지"
    ]
}

# 거리 계산 외의 오류는 원인에 맞게 별도로 대응해야 하므로
# 전체 재실행을 자동 권고하지 않는다.
policy["27_90B_2전체재실행필요"] = False
policy["불일치발생시원인별재검토"] = (
    not technical_ok
)

save_json(
    policy,
    "16_후속단계_진행정책.json"
)

print("\n" + "=" * 80)
print("STEP 27-90B-3. FINAL SUMMARY")
print("=" * 80)

print(
    json.dumps(
        summary,
        ensure_ascii=False,
        indent=2
    )
)

print("\n결과 저장 위치:")
print(OUT)

if technical_ok:

    print("\nCPU-GPU 기술적 검증 통과")

    if manual_approved_count != 7:

        print(
            "전체 실행 대기: "
            f"기존 수동 QC 승인 "
            f"{manual_approved_count}/7명"
        )

    else:

        print(
            "기록상 전체 실행 사전조건 충족. "
            "별도 전체 실행 승인 필요."
        )

else:

    print(
        "\n기술적 검증 미통과. "
        "원인 확인 전 전체 실행 금지."
    )

print(
    "\n기존 마스크, 기존 QC 기록표 및 "
    "원본 연구 결과는 수정하지 않았습니다."
)

print(
    "27-90B-1은 자동으로 실행하지 않습니다."
)

if not technical_ok:

    raise RuntimeError(
        "27-90B-3 기술적 검증 미통과"
    )
