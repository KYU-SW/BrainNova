
from pathlib import Path
from datetime import datetime

import gc
import os
import re
import sys
import json
import time
import shutil
import hashlib
import platform
import traceback

import numpy as np
import pandas as pd
import nibabel as nib

from scipy import ndimage as ndi

import scipy

# =============================================================================
# 0. 실행 설정
# =============================================================================

STEP = "27-95"
VERSION = "27-95-v1"
SEED = 2795

DATA = Path(r"D:\Brain(Dataset)\Brain")

BASE = (
    DATA
    / "ISLES24_outputs_v7"
    / "atlas_batch"
    / "20261105_231601"
)

SOURCE90C = BASE / (
    "27_90C_hdctbet_perfusion_reconstruction_"
    "20261201_211329_306776"
)

SOURCE93 = BASE / (
    "27_93_hemispheric_asymmetry_audit_"
    "20261202_160230_961970"
)

SOURCE94 = BASE / (
    "27_94_multimodal_anatomical_feature_audit_"
    "20261202_173144_932088"
)

SPLIT_DIR = BASE / (
    "27_25_exploratory_baseline_"
    "20261115_042915_671523"
)

SPLIT_FILE = SPLIT_DIR / "27_25_patient_split.csv"
FOLD_FILE = SPLIT_DIR / "27_25_development_folds.csv"

EXPECTED_SPLIT_SHA = (
    "b6eeb93ebf150e0a91748a1939a9e36445"
    "c9dd6d836a80d29a0182896e58e740"
)

EXPECTED_FOLD_SHA = (
    "5b233a52a03503abadb256968627843ee3"
    "e72ba94a7b40014052a6510e24f553"
)

MAPS = ["CBF", "CBV", "MTT", "Tmax"]

MODALITIES = ["NCCT", "CTA"] + MAPS

LOCAL_RADII = [2.0, 5.0]

MIN_LOCAL_SUPPORT = 0.50

CLIP_PERCENTILES = [0.5, 99.5]

MIDLINE_MARGIN_MM = 2.0

GPU_ENABLED = True

# GPU가 호환되지 않을 때 CPU 사용 허용
ALLOW_CPU_FALLBACK = True

# CPU/GPU 수치 일치 기준
GPU_MEAN_ATOL = 0.005
GPU_STD_ATOL = 0.02
GPU_RTOL = 0.001

COORD_BLOCK = 200000
HASH_BLOCK = 4 * 1024 * 1024

# 저장 공간 안전 여유
MIN_FREE_GB = 5

STAMP = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

OUT = BASE / (
    "27_95_multimodal_voxel_dataset_"
    + STAMP
)

OUT.mkdir(parents=True, exist_ok=False)

FEATURE_DIR = OUT / "features_X"
LABEL_DIR = OUT / "labels_y"
META_DIR = OUT / "patient_metadata"

for folder in [
    FEATURE_DIR,
    LABEL_DIR,
    META_DIR
]:

    folder.mkdir()

RUN_START = time.perf_counter()

print("=" * 90)
print("27-95. GPU 기반 멀티모달 Voxel 학습 데이터 구성")
print("=" * 90)
print("결과 폴더:", OUT)


# =============================================================================
# 1. 공통 함수
# =============================================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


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


def save_json(data, path):

    with Path(path).open(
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


def save_csv(rows, filename, columns=None):

    pd.DataFrame(
        rows,
        columns=columns
    ).to_csv(
        OUT / filename,
        encoding="utf-8-sig",
        index=False
    )


def sha256_file(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(HASH_BLOCK),
            b""
        ):

            h.update(block)

    return h.hexdigest()


def nvox(mask):

    return int(np.count_nonzero(mask))


def pct(a, b):

    return float(
        100 * a / b
    ) if b else None


def finite_value(x):

    return float(x) if np.isfinite(x) else None


def binary_mask(arr, name):

    require(
        np.isfinite(arr).all()
        and np.isin(arr, [0, 1]).all(),
        f"{name}: 비이진 마스크"
    )

    return arr == 1


def unique_check(df, cols, message):

    require(
        not df.duplicated(cols).any(),
        message
    )


def size_group(volume):

    if volume <= 1.0:
        return "<=1mL"

    if volume <= 5.0:
        return "1-5mL"

    return ">5mL"


def ensure_disk(required_bytes):

    free = shutil.disk_usage(OUT).free

    reserve = int(
        MIN_FREE_GB * 1024**3
    )

    require(
        free >= required_bytes + reserve,
        (
            "저장 공간 부족: "
            f"필요={required_bytes / 1024**3:.2f}GiB, "
            f"여유={free / 1024**3:.2f}GiB"
        )
    )


# =============================================================================
# 2. GPU 환경 확인
# =============================================================================

print("\n[1] GPU 환경 확인")

torch = None
F = None

GPU_AVAILABLE = False
GPU_REASON = None

try:

    import torch
    import torch.nn.functional as F

    if GPU_ENABLED and torch.cuda.is_available():

        # TF32에 따른 불필요한 정밀도 저하 방지
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)

        # CUDA 사용 가능 여부뿐 아니라
        # 실제 GPU 계산까지 검사
        test = torch.ones(
            (8, 8),
            dtype=torch.float32,
            device="cuda"
        )

        test_result = (
            test @ test
        ).cpu().numpy()

        require(
            np.allclose(
                test_result, 8.0
            ),
            "CUDA 계산 검증 실패"
        )

        del test

        torch.cuda.synchronize()

        GPU_AVAILABLE = True

    else:

        GPU_REASON = (
            "CUDA_UNAVAILABLE_OR_DISABLED"
        )

except Exception as e:

    GPU_AVAILABLE = False
    GPU_REASON = str(e)

if not GPU_AVAILABLE:

    require(
        ALLOW_CPU_FALLBACK,
        "GPU 사용 불가"
    )

environment = {
    "STEP": STEP,
    "VERSION": VERSION,
    "Python": sys.version,
    "platform": platform.platform(),
    "NumPy": np.__version__,
    "Pandas": pd.__version__,
    "SciPy": scipy.__version__,
    "Nibabel": nib.__version__,

    "PyTorch": (
        torch.__version__
        if torch is not None
        else None
    ),

    "CUDA_version": (
        torch.version.cuda
        if torch is not None
        else None
    ),

    "GPU_available":
        GPU_AVAILABLE,

    "GPU_name": (
        torch.cuda.get_device_name(0)
        if GPU_AVAILABLE
        else None
    ),

    "GPU_total_memory_GiB": (
        float(
            torch.cuda.get_device_properties(
                0
            ).total_memory / 1024**3
        )
        if GPU_AVAILABLE
        else None
    ),

    "GPU_warning":
        GPU_REASON
}

save_json(
    environment,
    OUT / "01_실행환경.json"
)

print(
    json.dumps(
        environment,
        ensure_ascii=False,
        indent=2
    )
)


# =============================================================================
# 3. 기존 환자 분할 검증
# =============================================================================

print("\n[2] 기존 환자 분할 검증")

require(
    sha256_file(SPLIT_FILE)
    == EXPECTED_SPLIT_SHA,
    "기존 환자 분할 변경 발견"
)

require(
    sha256_file(FOLD_FILE)
    == EXPECTED_FOLD_SHA,
    "기존 Fold 변경 발견"
)

split = read_csv(SPLIT_FILE)
folds = read_csv(FOLD_FILE)

unique_check(
    split,
    ["subject"],
    "환자 분할 중복"
)

unique_check(
    folds,
    ["subject"],
    "Fold 환자 중복"
)

dev = set(
    split.loc[
        split["split"] == "개발자료",
        "subject"
    ].astype(str)
)

holdout = set(
    split.loc[
        split["split"] == "보관평가자료",
        "subject"
    ].astype(str)
)

require(
    len(split) == 89
    and len(dev) == 71
    and len(holdout) == 18
    and not dev.intersection(holdout),
    "기존 환자 구성 불일치"
)

require(
    len(folds) == 71
    and set(folds["subject"]) == dev,
    "기존 Fold 구성 불일치"
)

fold_counts = (
    folds["validation_fold"]
    .value_counts()
    .sort_index()
)

require(
    list(fold_counts.index)
    == [1, 2, 3, 4, 5]
    and fold_counts.tolist()
    == [15, 14, 14, 14, 14],
    "기존 Fold 인원 불일치"
)

fold_map = (
    folds.set_index("subject")
    ["validation_fold"].to_dict()
)

print("개발군:", len(dev))
print("보관군:", len(holdout))

for fold, count in fold_counts.items():

    print(
        f"Fold {fold}: "
        f"Train={71-count}, "
        f"Validation={count}"
    )


# =============================================================================
# 4. 이전 단계 기술적 결과 확인
# =============================================================================

summary93_path = (
    SOURCE93
    / "22_최종검증요약.json"
)

summary94_path = (
    SOURCE94
    / "24_최종검증요약.json"
)

summary90c_path = (
    SOURCE90C
    / "26_최종검증요약.json"
)

summary93 = read_json(summary93_path)
summary94 = read_json(summary94_path)
summary90c = read_json(summary90c_path)

for step, summary in [
    ("27-90C", summary90c),
    ("27-93", summary93),
    ("27-94", summary94)
]:

    require(
        summary["STEP"] == step
        and summary["기술적조건충족"] is True
        and summary["검사성공환자수"] == 71
        and summary["검사오류환자수"] == 0
        and summary["보관군영상접근수"] == 0,
        f"{step}: 이전 기술적 검증 실패"
    )

require(
    summary94["병변연결성분수"] == 960
    and summary94["1mL이하연결성분수"] == 860,
    "기존 병변 구성 불일치"
)

print("이전 단계 기술적 결과: PASS")
print("주의: 임상적 영상 정합 승인은 미확정")


# =============================================================================
# 5. 이전 단계 입력 manifest 연결
# =============================================================================

print("\n[3] 기존 영상 경로 및 SHA256 연결")

integrity93_path = (
    SOURCE93
    / "19_입력무결성검증.csv"
)

integrity94_path = (
    SOURCE94
    / "21_입력자료_SHA256보존검증.csv"
)

manifest90_path = (
    SOURCE90C
    / "15_생성NIfTI_저장경로.csv"
)

integrity90_path = (
    SOURCE90C
    / "18_입력자료_SHA256보존검증.csv"
)

plane_path = (
    SOURCE93
    / "04_정중면후보_QC.csv"
)

component94_path = (
    SOURCE94
    / "05_연결성분별_멀티모달평가가능성.csv"
)

protected_paths = [
    SPLIT_FILE,
    FOLD_FILE,
    summary90c_path,
    summary93_path,
    summary94_path,
    integrity93_path,
    integrity94_path,
    manifest90_path,
    integrity90_path,
    plane_path,
    component94_path
]

protected_hashes = {
    str(p): sha256_file(p)
    for p in protected_paths
}

i93 = read_csv(integrity93_path)
i94 = read_csv(integrity94_path)

i90 = read_csv(integrity90_path)

m90 = read_csv(manifest90_path)

for name, frame in [
    ("27-93", i93),
    ("27-94", i94),
    ("27-90C", i90)
]:

    require(
        frame["변경없음"]
        .astype(str)
        .str.lower()
        .eq("true")
        .all(),
        f"{name}: 기존 입력 변경 기록 발견"
    )

i93 = i93.loc[
    i93["환자"].notna()
].copy()

i94 = i94.loc[
    i94["환자"].notna()
].copy()

i90 = i90.loc[
    i90["환자"].notna()
].copy()

for frame in [
    i93, i94, i90, m90
]:

    unique_check(
        frame,
        ["환자", "역할"],
        "입력 기록 중복"
    )

    require(
        set(frame["환자"]) == dev,
        "이전 입력 기록 환자 불일치"
    )

idx93 = i93.set_index(
    ["환자", "역할"]
)

idx94 = i94.set_index(
    ["환자", "역할"]
)

idx90 = i90.set_index(
    ["환자", "역할"]
)

idx90_output = m90.set_index(
    ["환자", "역할"]
)

plane_df = read_csv(plane_path)

unique_check(
    plane_df,
    ["환자"],
    "정중면 환자 중복"
)

require(
    set(plane_df["환자"]) == dev
    and len(plane_df) == 71,
    "정중면 환자 구성 오류"
)

plane_index = plane_df.set_index(
    "환자"
)

manifest = {}
manifest_rows = []

ROLES94 = [
    "NCCT",
    "CTA",
    "BRAIN",
    "OBSERVATION",
    "ARTERIAL",
    "BRAINNETOME",
    "CTP_SCORE",
    "VALID_COUNT",
    "FINAL_LESION"
]

EXPECTED_ROLES = set(
    ROLES94
    + MAPS
    + [
        f"VALID_{m}"
        for m in MAPS
    ]
)


def validate_path(subject, role, path):

    require(
        subject in dev
        and subject not in holdout,
        "보관군 또는 허용 외 환자 접근 금지"
    )

    require(
        role in EXPECTED_ROLES,
        "허용되지 않은 자료 역할"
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
        f"영상 환자 ID 불일치: {p}"
    )

    require(
        p.is_file()
        and p.name.lower().endswith(
            ".nii.gz"
        ),
        f"영상 파일 없음: {p}"
    )

    if role == "FINAL_LESION":

        expected = (
            DATA
            / "train"
            / "derivatives"
            / subject
            / "ses-02"
            / f"{subject}_ses-02_space-ncct_lesion-msk.nii.gz"
        ).resolve()

        require(
            p == expected,
            "허용된 최종 정답 경로와 불일치"
        )

    else:

        require(
            not any(
                token in str(p).lower()
                for token in [
                    "ses-02",
                    "dwi",
                    "adc",
                    "lesion",
                    "infarct"
                ]
            ),
            "미래 영상의 특징 사용 금지"
        )

    return p


def previous_record(row):

    before = str(
        row["SHA256_before"]
    ).lower()

    after = str(
        row["SHA256_after"]
    ).lower()

    require(
        before == after
        and re.fullmatch(
            r"[0-9a-f]{64}",
            after
        ) is not None,
        "이전 SHA256 기록 오류"
    )

    return Path(
        row["경로"]
    ).resolve(), after


def add_manifest(
    subject,
    role,
    row,
    provenance
):

    path, sha = previous_record(row)

    path = validate_path(
        subject, role, path
    )

    require(
        (subject, role) not in manifest,
        "manifest 중복"
    )

    manifest[(subject, role)] = {
        "path": path,
        "sha256": sha,
        "provenance": provenance
    }

    manifest_rows.append({
        "환자": subject,
        "역할": role,
        "경로": str(path),
        "기대SHA256": sha,
        "출처": provenance
    })


for subject in sorted(dev):

    for role in ROLES94:

        row = idx94.loc[
            (subject, role)
        ]

        add_manifest(
            subject,
            role,
            row,
            "27-94"
        )

    # 27-93에서 사용한 관류 영상 및 유효값 마스크
    # 27-90C의 기존 해시와 다시 비교

    for m in MAPS:

        row = idx93.loc[
            (subject, m)
        ]

        p, sha = previous_record(row)

        old = idx90.loc[
            (subject, m)
        ]

        require(
            Path(old["경로"]).resolve() == p
            and str(
                old["현재SHA256"]
            ).lower() == sha
            and str(
                old["기존SHA256"]
            ).lower() == sha,
            f"{subject} {m}: 기존 관류 영상 불일치"
        )

        add_manifest(
            subject,
            m,
            row,
            "27-93_AND_27-90C"
        )

        role = f"VALID_{m}"

        row = idx93.loc[
            (subject, role)
        ]

        p, sha = previous_record(row)

        old = idx90_output.loc[
            (subject, f"{m}_valid_PRIMARY")
        ]

        require(
            Path(old["경로"]).resolve() == p
            and str(
                old["SHA256"]
            ).lower() == sha
            and str(
                old["저장값재현"]
            ).lower() == "true",
            "기존 관류 유효값 마스크 불일치"
        )

        add_manifest(
            subject,
            role,
            row,
            "27-93_AND_27-90C"
        )

    # 27-94에서 사용하는 27-90C 생성 자료 재확인

    for role, old_role in [
        (
            "OBSERVATION",
            "ctp_intersection_within_brain"
        ),
        (
            "CTP_SCORE",
            "relative_abnormality_score_PRIMARY"
        ),
        (
            "VALID_COUNT",
            "valid_map_count_PRIMARY"
        )
    ]:

        old = idx90_output.loc[
            (subject, old_role)
        ]

        record = manifest[
            (subject, role)
        ]

        require(
            Path(
                old["경로"]
            ).resolve() == record["path"]
            and str(
                old["SHA256"]
            ).lower() == record["sha256"],
            f"{role}: 기존 27-90C 결과 불일치"
        )

require(
    len(manifest)
    == 71 * len(EXPECTED_ROLES),
    "전체 manifest 구성 오류"
)

save_csv(
    manifest_rows,
    "02_입력경로_SHA256검증.csv"
)

print("환자별 입력 영상:", len(EXPECTED_ROLES))
print("전체 입력 영상:", len(manifest))


# =============================================================================
# 6. 특징 스키마 고정
# =============================================================================

FEATURE_NAMES = []

for modality in MODALITIES:

    FEATURE_NAMES.extend([
        f"{modality}_RAW",
        f"{modality}_VALID",
        f"{modality}_ROBUST_Z",
        f"{modality}_MEAN_2MM",
        f"{modality}_STD_2MM",
        f"{modality}_MEAN_5MM",
        f"{modality}_STD_5MM",
        f"{modality}_ASYM_SIGNED",
        f"{modality}_ASYM_NORMALIZED",
        f"{modality}_ASYM_VALID"
    ])

FEATURE_NAMES.extend([
    "CTP_RELATIVE_SCORE",
    "CTP_VALID_MAP_COUNT",
    "CTP_OBSERVATION",
    "CTP_EVALUABLE",
    "BRAIN_BOUNDARY_DISTANCE_MM",
    "CTP_BOUNDARY_DISTANCE_MM",
    "CTA_PADDING_CANDIDATE",
    "CTA_PADDING_ADJACENT_2MM",
    "NORMALIZED_X",
    "NORMALIZED_Y",
    "NORMALIZED_Z",
    "MIDPLANE_SIGNED_DISTANCE_MM",
    "MIDPLANE_QC_WARNING",
    "ARTERIAL_ATLAS_PRESENT",
    "BRAINNETOME_ATLAS_PRESENT"
])

CATEGORY_NAMES = [
    "ARTERIAL_ATLAS_LABEL",
    "BRAINNETOME_ATLAS_LABEL"
]

require(
    len(FEATURE_NAMES) == len(set(FEATURE_NAMES)),
    "특징명 중복"
)

FEATURE_INDEX = {
    name: i
    for i, name in enumerate(
        FEATURE_NAMES
    )
}

# Atlas는 숫자 크기에 의미가 없는 범주형 변수
# Logistic Regression에서는 Fold 내부 One-Hot 필요

schema = {
    "STEP": STEP,
    "VERSION": VERSION,
    "continuous_features":
        FEATURE_NAMES,
    "categorical_features":
        CATEGORY_NAMES,
    "continuous_dtype": "float32",
    "categorical_dtype": "int32",
    "feature_count": len(FEATURE_NAMES),
    "category_count": len(CATEGORY_NAMES),
    "unknown_continuous": "NaN",
    "atlas_zero": "UNASSIGNED_OR_BACKGROUND",
    "storage_order": "FEATURE_BY_VOXEL",
    "voxel_index_order": "C_ORDER",
    "patient_specific_normalization": True,
    "global_normalization": False,
    "clinical_features_included": False,
    "reperfusion_time_included": False,
    "reference_features_included": False,
    "sampling_applied": False
}

save_json(
    schema,
    OUT / "03_학습특징스키마.json"
)

print(
    "연속형 및 유효성 특징:",
    len(FEATURE_NAMES)
)

print(
    "범주형 Atlas:",
    len(CATEGORY_NAMES)
)


# =============================================================================
# 7. 영상 로딩 및 접근 기록
# =============================================================================

access_rows = []
integrity_rows = []
grid_rows = []

input_hashes = {}

gpu_test_rows = []
compute_rows = []

quality_rows = []
feature_rows = []
patient_rows = []
component_rows = []
output_rows = []
error_rows = []


def load_image(
    subject,
    role,
    ref=None
):

    record = manifest[
        (subject, role)
    ]

    path = validate_path(
        subject,
        role,
        record["path"]
    )

    actual_sha = sha256_file(path)

    require(
        actual_sha == record["sha256"],
        f"{subject} {role}: 이전 영상 해시 불일치"
    )

    img = nib.load(str(path))

    require(
        len(img.shape) == 3
        and np.isfinite(img.affine).all()
        and img.header.get_xyzt_units()[0] == "mm",
        f"{subject} {role}: 영상 정보 오류"
    )

    if ref is not None:

        require(
            img.shape == ref.shape
            and np.allclose(
                img.affine,
                ref.affine,
                atol=1e-4,
                rtol=0
            ),
            f"{subject} {role}: NCCT 격자 불일치"
        )

    arr = img.get_fdata(
        dtype=np.float32,
        caching="unchanged"
    )

    require(
        (subject, role) not in input_hashes,
        "동일 영상 중복 로딩"
    )

    input_hashes[(subject, role)] = {
        "path": path,
        "sha256": actual_sha
    }

    access_rows.append({
        "환자": subject,
        "역할": role,
        "경로": str(path),
        "SHA256_before": actual_sha,
        "이전단계SHA256일치": True,
        "정답전용": role == "FINAL_LESION"
    })

    grid_rows.append({
        "환자": subject,
        "역할": role,
        "shape": str(img.shape),
        "orientation": "".join(
            nib.aff2axcodes(
                img.affine
            )
        ),
        "격자검증": True
    })

    return img, arr


def load_mask(subject, role, ref):

    _, arr = load_image(
        subject,
        role,
        ref
    )

    return binary_mask(arr, role)


# =============================================================================
# 8. CPU/GPU 국소 통계 계산
# =============================================================================

def box_window(
    spacing,
    radius_mm
):

    half = np.floor(
        radius_mm / spacing + 1e-8
    ).astype(int)

    return tuple(
        int(2*h + 1)
        for h in half
    )


def cpu_box_sum(
    arr,
    window
):

    out = arr.astype(
        np.float32,
        copy=True
    )

    # 3D 직육면체 합을 축별 필터로 분리
    # 전체 3D convolution보다 계산 효율 개선

    for axis, width in enumerate(
        window
    ):

        if width > 1:

            ndi.uniform_filter1d(
                out,
                size=width,
                axis=axis,
                output=out,
                mode="constant",
                cval=0.0
            )

            out *= width

    return out


def gpu_box_sum(
    tensor,
    window
):

    output = tensor

    for axis, width in enumerate(
        window
    ):

        if width == 1:
            continue

        kernel_shape = [
            1, 1, 1
        ]

        kernel_shape[axis] = width

        kernel = torch.ones(
            (1, 1, *kernel_shape),
            device=tensor.device,
            dtype=tensor.dtype
        )

        padding = [
            0, 0, 0
        ]

        padding[axis] = width // 2

        output = F.conv3d(
            output,
            kernel,
            padding=tuple(padding)
        )

    return output


def local_statistics_cpu(
    arr,
    valid,
    spacing,
    radius_mm
):

    window = box_window(
        spacing,
        radius_mm
    )

    kernel_n = int(
        np.prod(window)
    )

    values = arr[valid]

    center = (
        float(np.median(values))
        if len(values)
        else 0.0
    )

    work = np.zeros(
        arr.shape,
        dtype=np.float32
    )

    work[valid] = (
        arr[valid] - center
    )

    count = cpu_box_sum(
        valid.astype(np.float32),
        window
    )

    # count는 실제 유효 voxel 개수이므로
    # 작은 수치 오차를 정수로 복원
    count = np.rint(count)

    support = (
        valid
        & (
            count >= np.ceil(
                kernel_n * MIN_LOCAL_SUPPORT
            )
        )
    )

    sum1 = cpu_box_sum(
        work, window
    )

    np.square(
        work,
        out=work
    )

    sum2 = cpu_box_sum(
        work, window
    )

    mean = np.full(
        arr.shape,
        np.nan,
        dtype=np.float32
    )

    second = np.full(
        arr.shape,
        np.nan,
        dtype=np.float32
    )

    np.divide(
        sum1, count,
        out=mean,
        where=support
    )

    np.divide(
        sum2, count,
        out=second,
        where=support
    )

    second -= mean * mean

    np.maximum(
        second, 0,
        out=second
    )

    np.sqrt(
        second,
        out=second
    )

    mean[support] += center

    return mean, second


def local_statistics_gpu(
    arr,
    valid,
    spacing,
    radius_mm
):

    window = box_window(
        spacing,
        radius_mm
    )

    kernel_n = int(
        np.prod(window)
    )

    values = arr[valid]

    center = (
        float(np.median(values))
        if len(values)
        else 0.0
    )

    with torch.inference_mode():

        a = torch.from_numpy(
            np.ascontiguousarray(
                arr,
                dtype=np.float32
            )
        ).to("cuda")[None, None]

        v = torch.from_numpy(
            np.ascontiguousarray(valid)
        ).to("cuda")[None, None]

        work = torch.where(
            v,
            a - center,
            0.0
        )

        count = gpu_box_sum(
            v.float(),
            window
        )

        count = torch.round(count)

        support = (
            v
            & (
                count >= np.ceil(
                    kernel_n * MIN_LOCAL_SUPPORT
                )
            )
        )

        sum1 = gpu_box_sum(
            work,
            window
        )

        sum2 = gpu_box_sum(
            work.square(),
            window
        )

        count_safe = count.clamp_min(1)

        mean_centered = (
            sum1 / count_safe
        )

        variance = (
            sum2 / count_safe
            - mean_centered.square()
        ).clamp_min(0)

        mean = torch.where(
            support,
            mean_centered + center,
            torch.nan
        )

        std = torch.where(
            support,
            variance.sqrt(),
            torch.nan
        )

        mean_np = (
            mean[0, 0]
            .cpu()
            .numpy()
        )

        std_np = (
            std[0, 0]
            .cpu()
            .numpy()
        )

        torch.cuda.synchronize()

    return mean_np, std_np


def compare_cpu_gpu(
    arr,
    valid,
    spacing,
    radius,
    test_name
):

    start = time.perf_counter()

    cpu_mean, cpu_std = (
        local_statistics_cpu(
            arr,
            valid,
            spacing,
            radius
        )
    )

    cpu_time = (
        time.perf_counter() - start
    )

    start = time.perf_counter()

    gpu_mean, gpu_std = (
        local_statistics_gpu(
            arr,
            valid,
            spacing,
            radius
        )
    )

    gpu_time = (
        time.perf_counter() - start
    )

    mask_ok = (
        np.array_equal(
            np.isfinite(cpu_mean),
            np.isfinite(gpu_mean)
        )
        and np.array_equal(
            np.isfinite(cpu_std),
            np.isfinite(gpu_std)
        )
    )

    mean_ok = np.allclose(
        cpu_mean,
        gpu_mean,
        atol=GPU_MEAN_ATOL,
        rtol=GPU_RTOL,
        equal_nan=True
    )

    std_ok = np.allclose(
        cpu_std,
        gpu_std,
        atol=GPU_STD_ATOL,
        rtol=GPU_RTOL,
        equal_nan=True
    )

    result = bool(
        mask_ok and mean_ok and std_ok
    )

    gpu_test_rows.append({
        "검증": test_name,
        "radius_mm": radius,
        "NaN위치일치": bool(mask_ok),
        "평균일치": bool(mean_ok),
        "표준편차일치": bool(std_ok),
        "CPU_seconds": cpu_time,
        "GPU_seconds": gpu_time,
        "통과": result
    })

    return result


# =============================================================================
# 9. 합성 데이터 GPU 동등성 검사
# =============================================================================

print("\n[4] CPU/GPU 특징 계산 검증")

rng = np.random.default_rng(SEED)

synthetic = rng.normal(
    40,
    20,
    size=(41, 39, 25)
).astype(np.float32)

synthetic_valid = np.ones(
    synthetic.shape,
    dtype=bool
)

synthetic_valid[:5] = False
synthetic_valid[15:20, 15:20, :] = False

synthetic[~synthetic_valid] = np.nan

synthetic_spacing = np.array([
    0.5, 0.5, 2.0
])

GPU_VERIFIED = False

if GPU_AVAILABLE:

    try:

        results = []

        for radius in LOCAL_RADII:

            results.append(
                compare_cpu_gpu(
                    synthetic,
                    synthetic_valid,
                    synthetic_spacing,
                    radius,
                    "SYNTHETIC"
                )
            )

        GPU_VERIFIED = all(results)

    except Exception as e:

        GPU_VERIFIED = False

        gpu_test_rows.append({
            "검증": "SYNTHETIC_GPU_ERROR",
            "통과": False,
            "오류": str(e)
        })

if not GPU_VERIFIED:

    require(
        ALLOW_CPU_FALLBACK,
        "CPU/GPU 특징 일치 검증 실패"
    )

print("GPU 동등성 검증:", GPU_VERIFIED)

save_csv(
    gpu_test_rows,
    "04_CPU_GPU_동등성검증.csv"
)

del synthetic, synthetic_valid
gc.collect()


# =============================================================================
# 10. 실제 영상 GPU 계산 및 CPU fallback
# =============================================================================

def compute_local(
    subject,
    modality,
    arr,
    valid,
    spacing,
    radius
):

    global GPU_VERIFIED

    started = time.perf_counter()

    backend = "CPU"
    fallback = None

    if GPU_VERIFIED:

        try:

            torch.cuda.reset_peak_memory_stats()

            mean, std = (
                local_statistics_gpu(
                    arr,
                    valid,
                    spacing,
                    radius
                )
            )

            # 실제 결과 일부 영역을 CPU와 비교
            # 5mm 창이 잘리지 않도록 중앙 crop에
            # 충분한 주변 영역을 포함

            center = (
                np.asarray(arr.shape) // 2
            )

            crop = tuple(
                slice(
                    max(0, int(c)-32),
                    min(
                        arr.shape[i],
                        int(c)+33
                    )
                )
                for i, c in enumerate(center)
            )

            actual_ok = compare_cpu_gpu(
                arr[crop],
                valid[crop],
                spacing,
                radius,
                f"{subject}_{modality}"
            )

            require(
                actual_ok,
                "실제 영상 CPU/GPU 비교 불일치"
            )

            backend = "GPU"

        except Exception as e:

            fallback = str(e)

            if torch is not None:

                torch.cuda.empty_cache()

            require(
                ALLOW_CPU_FALLBACK,
                fallback
            )

            mean, std = (
                local_statistics_cpu(
                    arr,
                    valid,
                    spacing,
                    radius
                )
            )

            backend = "CPU_FALLBACK"

    else:

        mean, std = (
            local_statistics_cpu(
                arr,
                valid,
                spacing,
                radius
            )
        )

    require(
        not np.isfinite(
            mean[~valid]
        ).any()
        and not np.isfinite(
            std[~valid]
        ).any(),
        "유효 영역 외부 국소 특징 생성"
    )

    require(
        np.array_equal(
            np.isfinite(mean),
            np.isfinite(std)
        ),
        "평균과 표준편차 유효 범위 불일치"
    )

    compute_rows.append({
        "환자": subject,
        "영상": modality,
        "radius_mm": radius,
        "backend": backend,
        "seconds": (
            time.perf_counter() - started
        ),
        "GPU_peak_GiB": (
            float(
                torch.cuda.max_memory_allocated()
                / 1024**3
            )
            if backend == "GPU"
            else None
        ),
        "fallback_reason": fallback
    })

    return mean, std


# =============================================================================
# 11. CTA 패딩 후보 검사
# =============================================================================

def cta_padding_candidate(
    arr,
    brain
):

    # 영상 외곽에서 나타나는 일정한 값을
    # 패딩 후보로 검사합니다.
    #
    # 패딩을 실제로 확정하는 방법은 아니므로
    # 영상값을 자동 삭제하지 않습니다.

    faces = np.concatenate([
        arr[0, :, :].ravel(),
        arr[-1, :, :].ravel(),
        arr[:, 0, :].ravel(),
        arr[:, -1, :].ravel(),
        arr[:, :, 0].ravel(),
        arr[:, :, -1].ravel()
    ])

    faces = faces[
        np.isfinite(faces)
    ]

    padding = np.zeros(
        arr.shape,
        dtype=bool
    )

    if not len(faces):

        return padding, None, 0.0

    values, counts = np.unique(
        faces,
        return_counts=True
    )

    idx = int(
        np.argmax(counts)
    )

    candidate = float(
        values[idx]
    )

    fraction = float(
        counts[idx] / len(faces)
    )

    # 영상 경계의 지배적인 상수값만 검사
    # 임상적으로 검증된 기준은 아님

    if fraction < 0.20:

        return padding, candidate, fraction

    same = (
        np.isfinite(arr)
        & np.isclose(
            arr,
            candidate,
            atol=1e-4,
            rtol=0
        )
    )

    seed = np.zeros(
        arr.shape,
        dtype=bool
    )

    seed[0, :, :] = same[0, :, :]
    seed[-1, :, :] = same[-1, :, :]

    seed[:, 0, :] = same[:, 0, :]
    seed[:, -1, :] = same[:, -1, :]

    seed[:, :, 0] = same[:, :, 0]
    seed[:, :, -1] = same[:, :, -1]

    padding = ndi.binary_propagation(
        seed,
        mask=same,
        structure=ndi.generate_binary_structure(
            3, 1
        )
    )

    return padding, candidate, fraction


# =============================================================================
# 12. 정중면 및 반사 좌표 계산
# =============================================================================

def get_plane(subject):

    row = plane_index.loc[subject]

    center = np.array([
        row["center_x_mm"],
        row["center_y_mm"],
        row["center_z_mm"]
    ], dtype=np.float64)

    normal = np.array([
        row["normal_x"],
        row["normal_y"],
        row["normal_z"]
    ], dtype=np.float64)

    require(
        np.isfinite(center).all()
        and np.isfinite(normal).all()
        and np.isclose(
            np.linalg.norm(normal),
            1.0,
            atol=1e-6
        )
        and normal[0] > 0,
        "정중면 후보 정보 오류"
    )

    warning = (
        str(
            row["정중면품질경고"]
        ).lower() == "true"
    )

    return center, normal, warning


def build_spatial_features(
    subject,
    flat,
    brain,
    ref
):

    center, normal, warning = (
        get_plane(subject)
    )

    affine = ref.affine
    inv = np.linalg.inv(affine)

    n = len(flat)

    target_flat = np.full(
        n, -1,
        dtype=np.int64
    )

    world_min = np.full(
        3, np.inf
    )

    world_max = np.full(
        3, -np.inf
    )

    # 좌표 대응은 환자당 한 번만 계산
    # 모든 영상 특징에서 재사용

    xyz = np.empty(
        (3, n),
        dtype=np.float32
    )

    signed_all = np.empty(
        n,
        dtype=np.float32
    )

    brain_flat = brain.ravel()

    for start in range(
        0, n, COORD_BLOCK
    ):

        end = min(
            n,
            start + COORD_BLOCK
        )

        f = flat[start:end]

        coords = np.column_stack(
            np.unravel_index(
                f,
                ref.shape
            )
        )

        world = (
            coords @ affine[:3, :3].T
            + affine[:3, 3]
        )

        world_min = np.minimum(
            world_min,
            world.min(axis=0)
        )

        world_max = np.maximum(
            world_max,
            world.max(axis=0)
        )

        xyz[:, start:end] = world.T

        signed = (
            world - center
        ) @ normal

        signed_all[start:end] = signed

        reflected = (
            world
            - 2 * signed[:, None]
            * normal[None, :]
        )

        target = np.rint(
            reflected @ inv[:3, :3].T
            + inv[:3, 3]
        ).astype(np.int64)

        inside = np.all(
            (target >= 0)
            & (
                target
                < np.asarray(ref.shape)
            ),
            axis=1
        )

        safe = target.copy()
        safe[~inside] = 0

        reflected_flat = (
            np.ravel_multi_index(
                safe.T,
                ref.shape
            )
        )

        target_world = (
            safe @ affine[:3, :3].T
            + affine[:3, 3]
        )

        target_signed = (
            target_world - center
        ) @ normal

        roundtrip = (
            target_world
            - 2 * target_signed[:, None]
            * normal[None, :]
        )

        error = np.linalg.norm(
            roundtrip - world,
            axis=1
        )

        tolerance = float(
            np.linalg.norm(
                nib.affines.voxel_sizes(
                    affine
                )
            ) + 1e-4
        )

        valid_pair = (
            inside
            & brain_flat[reflected_flat]
            & (
                np.abs(signed)
                >= MIDLINE_MARGIN_MM
            )
            & (
                signed * target_signed < 0
            )
            & (error <= tolerance)
        )

        block = target_flat[start:end]

        block[valid_pair] = (
            reflected_flat[valid_pair]
        )

    ranges = np.maximum(
        world_max - world_min,
        1e-6
    )

    for axis in range(3):

        xyz[axis] = (
            xyz[axis] - world_min[axis]
        ) / ranges[axis]

    return {
        "xyz": xyz,
        "signed": signed_all,
        "target_flat": target_flat,
        "warning": warning
    }


# =============================================================================
# 13. 환자 독립적 영상 특징 계산 함수
# =============================================================================

def modality_features(
    subject,
    modality,
    arr,
    valid,
    flat,
    spatial,
    spacing,
    write_feature
):

    raw = arr.ravel()[flat].copy()

    valid_flat = valid.ravel()[flat]

    raw[~valid_flat] = np.nan

    write_feature(
        f"{modality}_RAW",
        raw
    )

    write_feature(
        f"{modality}_VALID",
        valid_flat.astype(
            np.float32
        )
    )

    values = arr[valid]

    if len(values):

        median = float(
            np.median(values)
        )

        mad = float(
            np.median(
                np.abs(values - median)
            )
        )

        robust_scale = 1.4826 * mad

        clip_lo, clip_hi = (
            np.percentile(
                values,
                CLIP_PERCENTILES
            )
        )

        epsilon = max(
            1e-6,
            0.05 * float(
                np.median(
                    np.abs(values)
                )
            )
        )

    else:

        median = 0.0
        robust_scale = 0.0
        clip_lo = 0.0
        clip_hi = 0.0
        epsilon = 1e-6

    z = np.full(
        len(flat),
        np.nan,
        dtype=np.float32
    )

    if robust_scale > 1e-6:

        z[valid_flat] = (
            raw[valid_flat] - median
        ) / robust_scale

    write_feature(
        f"{modality}_ROBUST_Z",
        z
    )

    del z, values

    # 원본값은 변경하지 않음
    # 국소 통계용 별도 배열에만 분위수 제한 적용

    clipped = np.clip(
        arr,
        clip_lo,
        clip_hi
    ).astype(np.float32)

    clipped[~valid] = np.nan

    for radius in LOCAL_RADII:

        radius_name = int(radius)

        mean, std = compute_local(
            subject,
            modality,
            clipped,
            valid,
            spacing,
            radius
        )

        write_feature(
            f"{modality}_MEAN_{radius_name}MM",
            mean.ravel()[flat]
        )

        write_feature(
            f"{modality}_STD_{radius_name}MM",
            std.ravel()[flat]
        )

        del mean, std

        gc.collect()

    del clipped

    target_flat = spatial[
        "target_flat"
    ]

    pair = (
        (target_flat >= 0)
        & valid_flat
    )

    pair_idx = np.flatnonzero(pair)

    # 반대쪽도 해당 modality의
    # 유효한 영상값이 존재해야 함

    valid_target = valid.ravel()[
        target_flat[pair_idx]
    ]

    pair_idx = pair_idx[
        valid_target
    ]

    signed = np.full(
        len(flat),
        np.nan,
        dtype=np.float32
    )

    normalized = np.full(
        len(flat),
        np.nan,
        dtype=np.float32
    )

    pair_valid = np.zeros(
        len(flat),
        dtype=np.float32
    )

    if len(pair_idx):

        source = raw[pair_idx]

        opposite = arr.ravel()[
            target_flat[pair_idx]
        ]

        diff = source - opposite

        signed[pair_idx] = diff

        normalized[pair_idx] = (
            diff
            / (
                np.abs(source)
                + np.abs(opposite)
                + epsilon
            )
        )

        pair_valid[pair_idx] = 1.0

    write_feature(
        f"{modality}_ASYM_SIGNED",
        signed
    )

    write_feature(
        f"{modality}_ASYM_NORMALIZED",
        normalized
    )

    write_feature(
        f"{modality}_ASYM_VALID",
        pair_valid
    )

    quality_rows.append({
        "환자": subject,
        "영상": modality,
        "뇌내유효voxel수":
            int(valid_flat.sum()),
        "robust_median": median,
        "robust_scale": robust_scale,
        "local_clip_lower": float(clip_lo),
        "local_clip_upper": float(clip_hi),
        "asymmetry_epsilon": epsilon,
        "비대칭가능voxel수":
            len(pair_idx),
        "정답사용": False
    })


# =============================================================================
# 14. 이전 병변 개별 재현 자료
# =============================================================================

# 이전 병변 정답 관련 CSV는 특징 생성에 사용하지 않음
# 특징 저장 완료 후 정답 재현성 확인에만 사용

def load_previous_components():

    frame = read_csv(
        component94_path
    )

    unique_check(
        frame,
        ["환자", "연결성분"],
        "기존 연결성분 중복"
    )

    require(
        len(frame) == 960
        and set(frame["환자"]) == dev,
        "기존 연결성분 구성 오류"
    )

    return frame


# =============================================================================
# 15. 환자별 학습 데이터 구성
# =============================================================================

def process_patient(subject):

    started = time.perf_counter()

    ref, ct = load_image(
        subject, "NCCT"
    )

    shape = ref.shape

    spacing = nib.affines.voxel_sizes(
        ref.affine
    )

    require(
        np.isfinite(spacing).all()
        and (spacing > 0).all(),
        "voxel spacing 오류"
    )

    direction_matrix = (
        ref.affine[:3, :3] / spacing
    )

    require(
        np.allclose(
            direction_matrix.T
            @ direction_matrix,
            np.eye(3),
            atol=1e-4
        ),
        "비직교 영상 격자"
    )

    voxel_ml = float(
        abs(
            np.linalg.det(
                ref.affine[:3, :3]
            )
        ) / 1000
    )

    require(
        voxel_ml > 0
        and np.isfinite(voxel_ml),
        "voxel 부피 오류"
    )

    brain = load_mask(
        subject,
        "BRAIN",
        ref
    )

    observation = load_mask(
        subject,
        "OBSERVATION",
        ref
    )

    require(
        brain.any()
        and not (
            observation & ~brain
        ).any(),
        "기존 뇌/관측 후보 불일치"
    )

    # 전체 뇌 후보 voxel을 모두 유지
    # 양성/음성 sampling을 수행하지 않습니다.

    flat = np.flatnonzero(
        brain.ravel()
    ).astype(np.int64)

    n = len(flat)

    # 환자별 예상 저장 용량
    required_bytes = (
        n * len(FEATURE_NAMES) * 4
        + n * len(CATEGORY_NAMES) * 4
        + n * 8
        + n
        + int(np.prod(shape))
        + 16 * 1024**2
    )

    ensure_disk(
        required_bytes
    )

    xp = FEATURE_DIR / subject
    yp = LABEL_DIR / subject

    xp.mkdir()
    yp.mkdir()

    # 특징별 연속 저장으로 디스크 쓰기 효율 개선
    #
    # 실제 모델 입력은
    # X_continuous[:, selected_rows].T
    # 형태로 구성합니다.

    x_path = (
        xp / "X_continuous.npy"
    )

    category_path = (
        xp / "X_categorical.npy"
    )

    index_path = (
        xp / "voxel_flat_index.npy"
    )

    X = np.lib.format.open_memmap(
        x_path,
        mode="w+",
        dtype=np.float32,
        shape=(
            len(FEATURE_NAMES),
            n
        )
    )

    written = set()

    def write_feature(
        name,
        values
    ):

        require(
            name in FEATURE_INDEX
            and name not in written,
            f"특징 중복 또는 미등록: {name}"
        )

        values = np.asarray(
            values,
            dtype=np.float32
        )

        require(
            values.shape == (n,),
            f"{name}: 특징 크기 불일치"
        )

        require(
            not np.isinf(values).any(),
            f"{name}: Inf 특징 발견"
        )

        X[
            FEATURE_INDEX[name], :
        ] = values

        finite = np.isfinite(
            values
        )

        vals = values[finite]

        feature_rows.append({
            "환자": subject,
            "특징": name,
            "전체voxel수": n,
            "유한voxel수":
                int(finite.sum()),
            "NaNvoxel수":
                int((~finite).sum()),
            "최소": (
                float(vals.min())
                if len(vals)
                else None
            ),
            "최대": (
                float(vals.max())
                if len(vals)
                else None
            )
        })

        written.add(name)

    # -------------------------------------------------------------------------
    # 15-1. 공간 특징: 정답 미사용
    # -------------------------------------------------------------------------

    spatial = build_spatial_features(
        subject,
        flat,
        brain,
        ref
    )

    for axis, name in enumerate([
        "NORMALIZED_X",
        "NORMALIZED_Y",
        "NORMALIZED_Z"
    ]):

        write_feature(
            name,
            spatial["xyz"][axis]
        )

    write_feature(
        "MIDPLANE_SIGNED_DISTANCE_MM",
        spatial["signed"]
    )

    write_feature(
        "MIDPLANE_QC_WARNING",
        np.full(
            n,
            float(spatial["warning"]),
            dtype=np.float32
        )
    )

    # 뇌 경계 거리
    # 영상 배열 외부도 배경으로 간주하도록
    # 한 voxel padding 적용

    padded = np.pad(
        brain,
        1,
        constant_values=False
    )

    distance = ndi.distance_transform_edt(
        padded,
        sampling=spacing
    )[1:-1, 1:-1, 1:-1]

    write_feature(
        "BRAIN_BOUNDARY_DISTANCE_MM",
        distance.ravel()[flat]
    )

    del distance, padded

    # CTP 관측 후보 내부 경계까지의 거리
    # 외부에는 NaN 유지

    padded = np.pad(
        observation,
        1,
        constant_values=False
    )

    distance = ndi.distance_transform_edt(
        padded,
        sampling=spacing
    )[1:-1, 1:-1, 1:-1]

    ctp_distance = (
        distance.ravel()[flat]
        .astype(np.float32)
    )

    obs_flat = observation.ravel()[flat]

    ctp_distance[~obs_flat] = np.nan

    write_feature(
        "CTP_BOUNDARY_DISTANCE_MM",
        ctp_distance
    )

    del distance, padded, ctp_distance

    write_feature(
        "CTP_OBSERVATION",
        obs_flat.astype(np.float32)
    )

    # -------------------------------------------------------------------------
    # 15-2. NCCT 특징
    # -------------------------------------------------------------------------

    print(
        "NCCT 특징 계산",
        flush=True
    )

    ct_valid = (
        brain
        & np.isfinite(ct)
    )

    modality_features(
        subject,
        "NCCT",
        ct,
        ct_valid,
        flat,
        spatial,
        spacing,
        write_feature
    )

    del ct, ct_valid
    gc.collect()

    # -------------------------------------------------------------------------
    # 15-3. CTA 특징 및 패딩 후보
    # -------------------------------------------------------------------------

    print(
        "CTA 특징 계산",
        flush=True
    )

    _, cta = load_image(
        subject,
        "CTA",
        ref
    )

    cta_valid = (
        brain
        & np.isfinite(cta)
    )

    padding, pad_value, pad_fraction = (
        cta_padding_candidate(
            cta,
            brain
        )
    )

    write_feature(
        "CTA_PADDING_CANDIDATE",
        padding.ravel()[flat]
        .astype(np.float32)
    )

    if padding.any():

        pad_distance = (
            ndi.distance_transform_edt(
                ~padding,
                sampling=spacing
            )
        )

        pad_adjacent = (
            pad_distance.ravel()[flat]
            <= 2.0
        )

        del pad_distance

    else:

        pad_adjacent = np.zeros(
            n,
            dtype=bool
        )

    write_feature(
        "CTA_PADDING_ADJACENT_2MM",
        pad_adjacent.astype(
            np.float32
        )
    )

    quality_rows.append({
        "환자": subject,
        "영상": "CTA_PADDING_QC",
        "패딩후보값": pad_value,
        "외곽지배값비율":
            pad_fraction,
        "뇌내패딩후보voxel수":
            nvox(brain & padding),
        "뇌내패딩후보비율_pct":
            pct(
                nvox(brain & padding),
                n
            ),
        "실제CTA관측범위확정": False,
        "자동제거": False,
        "정답사용": False
    })

    # 패딩 후보는 별도의 품질 특징으로 보존
    # 확정되지 않은 후보에 기반한 강제 제거 금지

    modality_features(
        subject,
        "CTA",
        cta,
        cta_valid,
        flat,
        spatial,
        spacing,
        write_feature
    )

    del cta, cta_valid
    del padding, pad_adjacent

    gc.collect()

    # -------------------------------------------------------------------------
    # 15-4. CTP 4종 특징
    # -------------------------------------------------------------------------

    reproduced_count = np.zeros(
        n,
        dtype=np.uint8
    )

    for m in MAPS:

        print(
            f"{m} 특징 계산",
            flush=True
        )

        _, arr = load_image(
            subject,
            m,
            ref
        )

        valid = load_mask(
            subject,
            f"VALID_{m}",
            ref
        )

        require(
            not (
                valid & ~observation
            ).any(),
            f"{m}: 기존 관측 외부 유효값"
        )

        require(
            not (
                valid & ~np.isfinite(arr)
            ).any()
            and not (
                valid
                & (np.abs(arr) == 65504)
            ).any(),
            f"{m}: 기존 특수값 처리 불일치"
        )

        reproduced_count += (
            valid.ravel()[flat]
            .astype(np.uint8)
        )

        modality_features(
            subject,
            m,
            arr,
            valid,
            flat,
            spatial,
            spacing,
            write_feature
        )

        del arr, valid
        gc.collect()

    _, score = load_image(
        subject,
        "CTP_SCORE",
        ref
    )

    _, old_count = load_image(
        subject,
        "VALID_COUNT",
        ref
    )

    require(
        np.isfinite(old_count).all()
        and np.isin(
            old_count,
            [0, 1, 2, 3, 4]
        ).all(),
        "기존 관류 유효지도 수 오류"
    )

    require(
        not (
            (old_count > 0)
            & ~observation
        ).any(),
        "관측 외부 유효지도 수 오류"
    )

    require(
        np.array_equal(
            reproduced_count,
            old_count.ravel()[flat]
        ),
        "관류 유효지도 수 재현 실패"
    )

    require(
        np.array_equal(
            np.isfinite(score),
            old_count > 0
        )
        and np.isnan(
            score[old_count == 0]
        ).all(),
        "상대 관류 점수의 결측 정책 불일치"
    )

    score_values = score[
        old_count > 0
    ]

    require(
        (
            (score_values >= 0)
            & (score_values <= 1)
        ).all(),
        "관류 점수 범위 오류"
    )

    write_feature(
        "CTP_RELATIVE_SCORE",
        score.ravel()[flat]
    )

    write_feature(
        "CTP_VALID_MAP_COUNT",
        reproduced_count.astype(
            np.float32
        )
    )

    write_feature(
        "CTP_EVALUABLE",
        (
            reproduced_count > 0
        ).astype(np.float32)
    )

    del score, old_count, score_values

    gc.collect()

    # -------------------------------------------------------------------------
    # 15-5. 해부학적 범주형 특징
    # -------------------------------------------------------------------------

    C = np.lib.format.open_memmap(
        category_path,
        mode="w+",
        dtype=np.int32,
        shape=(2, n)
    )

    for col, role, flag in [
        (
            0,
            "ARTERIAL",
            "ARTERIAL_ATLAS_PRESENT"
        ),
        (
            1,
            "BRAINNETOME",
            "BRAINNETOME_ATLAS_PRESENT"
        )
    ]:

        _, atlas = load_image(
            subject,
            role,
            ref
        )

        require(
            np.isfinite(atlas).all()
            and (atlas >= 0).all()
            and np.array_equal(
                atlas,
                np.rint(atlas)
            )
            and atlas.max() <= 10000,
            f"{role}: Atlas 라벨 오류"
        )

        values = atlas.ravel()[flat]

        C[col] = values.astype(
            np.int32
        )

        write_feature(
            flag,
            (values > 0)
            .astype(np.float32)
        )

        del atlas, values

    require(
        written == set(FEATURE_NAMES),
        "학습 특징 일부 누락"
    )

    X.flush()
    C.flush()

    del X, C

    np.save(
        index_path,
        flat,
        allow_pickle=False
    )

    # -------------------------------------------------------------------------
    # 15-6. 정답 접근 전 모든 X 저장 완료
    # -------------------------------------------------------------------------

    feature_files = [
        x_path,
        category_path,
        index_path
    ]

    x_hashes_before_label = {
        str(p): sha256_file(p)
        for p in feature_files
    }

    save_json({
        "환자": subject,
        "validation_fold":
            int(fold_map[subject]),
        "shape": list(shape),
        "affine": ref.affine.tolist(),
        "spacing_mm": spacing.tolist(),
        "voxel_volume_mL": voxel_ml,
        "brain_voxel_count": n,
        "feature_names":
            FEATURE_NAMES,
        "categorical_names":
            CATEGORY_NAMES,
        "feature_storage":
            "FEATURE_BY_VOXEL",
        "midplane_QC_warning":
            spatial["warning"],
        "X_saved_before_label":
            True,
        "clinical_data_included":
            False,
        "time_data_included":
            False
    }, META_DIR / f"{subject}.json")

    print(
        "초기 영상 특징 X 저장 완료",
        flush=True
    )

    # -------------------------------------------------------------------------
    # 15-7. 실제 병변 정답은 X 생성 후 로딩
    # -------------------------------------------------------------------------

    lesion = load_mask(
        subject,
        "FINAL_LESION",
        ref
    )

    require(
        lesion.any(),
        "빈 정답 병변"
    )

    y_path = yp / "y_voxel.npy"

    full_label_path = (
        yp / "y_full_reference.npy"
    )

    y = lesion.ravel()[flat].astype(
        np.uint8
    )

    np.save(
        y_path,
        y,
        allow_pickle=False
    )

    # HD-CTBET 외부 실제 병변도 보존
    # 최종 공간 평가에서 누락으로 반영하기 위함

    np.save(
        full_label_path,
        lesion.astype(np.uint8),
        allow_pickle=False
    )

    # -------------------------------------------------------------------------
    # 15-8. 기존 병변 연결성분 재현
    # -------------------------------------------------------------------------

    previous = load_previous_components()

    previous = previous.loc[
        previous["환자"] == subject
    ].set_index("연결성분")

    labels, n_components = ndi.label(
        lesion,
        structure=np.ones(
            (3, 3, 3),
            dtype=bool
        )
    )

    sizes = np.bincount(
        labels.ravel()
    )

    inside_sizes = np.bincount(
        labels[brain],
        minlength=n_components+1
    )

    require(
        set(previous.index.astype(int))
        == set(
            range(
                1,
                n_components+1
            )
        ),
        "이전 연결성분 ID 재현 실패"
    )

    patient_components = []

    for cid in range(
        1, n_components+1
    ):

        count = int(sizes[cid])

        volume = (
            count * voxel_ml
        )

        inside_count = int(
            inside_sizes[cid]
        )

        old = previous.loc[cid]

        require(
            int(old["voxel수"]) == count
            and np.isclose(
                old["병변부피_mL"],
                volume,
                atol=1e-7,
                rtol=0
            ),
            "기존 개별 연결성분 재현 실패"
        )

        require(
            np.isclose(
                old["뇌마스크포함률_pct"],
                pct(inside_count, count),
                atol=1e-7,
                rtol=0
            ),
            "기존 병변 포함률 재현 실패"
        )

        patient_components.append({
            "환자": subject,
            "연결성분": cid,
            "voxel수": count,
            "병변부피_mL": volume,
            "크기구간":
                size_group(volume),
            "뇌마스크내voxel수":
                inside_count,
            "뇌마스크외voxel수":
                count - inside_count,
            "완전누락":
                inside_count == 0,
            "정답평가전용": True
        })

    # -------------------------------------------------------------------------
    # 15-9. 출력 파일 재로딩 검증
    # -------------------------------------------------------------------------

    X_check = np.load(
        x_path,
        mmap_mode="r",
        allow_pickle=False
    )

    C_check = np.load(
        category_path,
        mmap_mode="r",
        allow_pickle=False
    )

    flat_check = np.load(
        index_path,
        mmap_mode="r",
        allow_pickle=False
    )

    y_check = np.load(
        y_path,
        mmap_mode="r",
        allow_pickle=False
    )

    full_check = np.load(
        full_label_path,
        mmap_mode="r",
        allow_pickle=False
    )

    require(
        X_check.shape
        == (
            len(FEATURE_NAMES),
            n
        )
        and X_check.dtype
        == np.float32
        and C_check.shape == (2, n)
        and C_check.dtype == np.int32
        and y_check.shape == (n,),
        "저장 특징/정답 크기 또는 dtype 오류"
    )

    require(
        np.array_equal(
            flat_check,
            flat
        )
        and np.array_equal(
            y_check,
            y
        )
        and np.array_equal(
            full_check,
            lesion
        ),
        "출력 데이터 재현 실패"
    )

    for m in MODALITIES:

        saved_raw = X_check[
            FEATURE_INDEX[
                f"{m}_RAW"
            ]
        ]

        saved_valid = X_check[
            FEATURE_INDEX[
                f"{m}_VALID"
            ]
        ]

        require(
            np.array_equal(
                np.isfinite(saved_raw),
                saved_valid == 1
            ),
            f"{m}: RAW/VALID 저장 불일치"
        )

        saved_asym = X_check[
            FEATURE_INDEX[
                f"{m}_ASYM_SIGNED"
            ]
        ]

        saved_asym_valid = X_check[
            FEATURE_INDEX[
                f"{m}_ASYM_VALID"
            ]
        ]

        require(
            np.array_equal(
                np.isfinite(saved_asym),
                saved_asym_valid == 1
            ),
            f"{m}: 비대칭 유효성 오류"
        )

    del X_check, C_check
    del flat_check, y_check, full_check

    gc.collect()

    # -------------------------------------------------------------------------
    # 15-10. 정답 로딩 후 X 변경 여부 검증
    # -------------------------------------------------------------------------

    for p in feature_files:

        current = sha256_file(p)

        require(
            current
            == x_hashes_before_label[str(p)],
            "정답 로딩 이후 X 변경 발견"
        )

    positive_n = int(y.sum())

    full_positive_n = nvox(
        lesion
    )

    files = [
        (
            "X_CONTINUOUS",
            x_path
        ),
        (
            "X_CATEGORICAL",
            category_path
        ),
        (
            "VOXEL_INDEX",
            index_path
        ),
        (
            "Y_VOXEL",
            y_path
        ),
        (
            "Y_FULL_REFERENCE",
            full_label_path
        ),
        (
            "PATIENT_METADATA",
            META_DIR / f"{subject}.json"
        )
    ]

    for role, path in files:

        output_rows.append({
            "환자": subject,
            "역할": role,
            "경로": str(path),
            "파일크기_bytes":
                path.stat().st_size,
            "SHA256":
                sha256_file(path),
            "정답자료":
                role.startswith("Y_")
        })

    component_rows.extend(
        patient_components
    )

    patient_rows.append({
        "환자": subject,
        "validation_fold":
            int(fold_map[subject]),
        "상태": "SUCCESS",
        "뇌voxel수": n,
        "연속형특징수":
            len(FEATURE_NAMES),
        "범주형특징수":
            len(CATEGORY_NAMES),
        "양성voxel수": positive_n,
        "음성voxel수":
            n - positive_n,
        "전체정답voxel수":
            full_positive_n,
        "뇌마스크외정답voxel수":
            full_positive_n
            - positive_n,
        "병변포함률_pct":
            pct(
                positive_n,
                full_positive_n
            ),
        "병변연결성분수":
            n_components,
        "CTP평가가능voxel수":
            int(
                (
                    reproduced_count > 0
                ).sum()
            ),
        "정답로딩전X저장":
            True,
        "정답로딩후X변경없음":
            True,
        "전체뇌후보sampling없음":
            True,
        "seconds": (
            time.perf_counter()
            - started
        )
    })

    # 환자별 처리 완료 표식
    save_json({
        "환자": subject,
        "status": "COMPLETE",
        "usable_only_after_global_PASS": True
    }, xp / "_COMPLETE.json")

    print(
        "전체 뇌 후보 voxel:",
        f"{n:,}"
    )

    print(
        "실제 양성 voxel:",
        f"{positive_n:,}"
    )

    print(
        "전체 실제 병변 voxel:",
        f"{full_positive_n:,}"
    )

    print(
        "뇌 마스크 내 병변 포함률:",
        pct(
            positive_n,
            full_positive_n
        )
    )

    print(
        "환자 소요 시간:",
        round(
            time.perf_counter() - started,
            2
        ),
        "초"
    )


# =============================================================================
# 16. 개발군 전체 실행
# =============================================================================

print("\n[5] 개발군 71명 특징 데이터 구성")

save_json({
    "STEP": STEP,
    "VERSION": VERSION,
    "seed": SEED,
    "status": "RUNNING",
    "개발군": 71,
    "보관군": 18,
    "HDCTBET유지": True,
    "GPU동등성검증": GPU_VERIFIED,
    "특징수": len(FEATURE_NAMES),
    "범주형특징수": len(CATEGORY_NAMES),
    "국소창반폭_mm": LOCAL_RADII,
    "국소창최소유효비율":
        MIN_LOCAL_SUPPORT,
    "국소통계분위수제한":
        CLIP_PERCENTILES,
    "정답기반특징생성": False,
    "전체개발군통계정규화": False,
    "Oversampling": False,
    "HardNegativeMining": False,
    "신규모델학습": False,
    "팀원모델통합": False
}, OUT / "00_실행설정.json")

for index, subject in enumerate(
    sorted(dev), 1
):

    print("\n" + "-" * 90)

    print(
        f"[{index}/71] {subject}",
        flush=True
    )

    try:

        process_patient(subject)

    except Exception as e:

        error_rows.append({
            "환자": subject,
            "오류": str(e),
            "상세":
                traceback.format_exc()
        })

        print(
            "ERROR:",
            subject,
            str(e),
            flush=True
        )

        # 데이터 무결성 문제가 발생하면
        # 나머지 환자를 강행하지 않음

        break

    finally:

        gc.collect()

        if GPU_AVAILABLE:

            torch.cuda.empty_cache()

        save_csv(
            patient_rows,
            "05_환자별_데이터구성결과.csv"
        )

        save_csv(
            error_rows,
            "99_처리오류.csv",
            columns=[
                "환자",
                "오류",
                "상세"
            ]
        )

        save_csv(
            gpu_test_rows,
            "04_CPU_GPU_동등성검증.csv"
        )

        save_csv(
            compute_rows,
            "06_CPU_GPU_연산기록.csv"
        )


# =============================================================================
# 17. 결과 기록 저장
# =============================================================================

save_csv(
    quality_rows,
    "07_영상품질및특징계산기록.csv"
)

save_csv(
    feature_rows,
    "08_환자별_특징유효성.csv"
)

save_csv(
    component_rows,
    "09_병변연결성분_보존검증.csv"
)

save_csv(
    access_rows,
    "10_실제영상접근기록.csv"
)

save_csv(
    grid_rows,
    "11_영상격자검증.csv"
)

save_csv(
    output_rows,
    "12_학습데이터_저장경로_SHA256.csv"
)


# =============================================================================
# 18. 기존 입력 자료 최종 무결성 검사
# =============================================================================

print("\n[6] 입력 자료 최종 보존 검증")

for (
    subject, role
), record in input_hashes.items():

    path = validate_path(
        subject,
        role,
        record["path"]
    )

    after = sha256_file(path)

    integrity_rows.append({
        "환자": subject,
        "역할": role,
        "경로": str(path),
        "SHA256_before":
            record["sha256"],
        "SHA256_after":
            after,
        "변경없음":
            after == record["sha256"]
    })

for path, old_sha in protected_hashes.items():

    after = sha256_file(
        Path(path)
    )

    integrity_rows.append({
        "환자": None,
        "역할": "PROTECTED_METADATA",
        "경로": path,
        "SHA256_before": old_sha,
        "SHA256_after": after,
        "변경없음":
            old_sha == after
    })

save_csv(
    integrity_rows,
    "13_입력자료_무결성검증.csv"
)

unchanged = all(
    r["변경없음"]
    for r in integrity_rows
)

access_df = pd.DataFrame(
    access_rows
)

held_access = sum(
    r["환자"] in holdout
    for r in access_rows
)

outside_access = sum(
    r["환자"] not in dev
    for r in access_rows
)

order_ok = True

if len(access_df):

    unique_check(
        access_df,
        ["환자", "역할"],
        "영상 접근 중복"
    )

    for subject, frame in (
        access_df.groupby(
            "환자",
            sort=False
        )
    ):

        roles = frame["역할"].tolist()

        if (
            len(roles)
            != len(EXPECTED_ROLES)
            or set(roles)
            != EXPECTED_ROLES
            or roles[-1]
            != "FINAL_LESION"
        ):

            order_ok = False


# =============================================================================
# 19. 전체 학습 데이터 통계
# =============================================================================

patient_df = pd.DataFrame(
    patient_rows
)

component_df = pd.DataFrame(
    component_rows
)

feature_df = pd.DataFrame(
    feature_rows
)

completed = len(patient_rows)

total_positive = sum(
    r["양성voxel수"]
    for r in patient_rows
)

total_negative = sum(
    r["음성voxel수"]
    for r in patient_rows
)

total_reference = sum(
    r["전체정답voxel수"]
    for r in patient_rows
)

size_counts = {}

if len(component_df):

    size_counts = (
        component_df["크기구간"]
        .value_counts()
        .to_dict()
    )

    unique_check(
        component_df,
        ["환자", "연결성분"],
        "출력 연결성분 중복"
    )

    component_volume = float(
        component_df[
            "병변부피_mL"
        ].sum()
    )

else:

    component_volume = 0.0

if len(feature_df):

    unique_check(
        feature_df,
        ["환자", "특징"],
        "출력 특징 중복"
    )

    feature_summary = (
        feature_df.groupby(
            "특징",
            as_index=False
        )
        .agg(
            환자수=(
                "환자", "nunique"
            ),
            전체voxel수=(
                "전체voxel수", "sum"
            ),
            유한voxel수=(
                "유한voxel수", "sum"
            ),
            NaNvoxel수=(
                "NaNvoxel수", "sum"
            )
        )
    )

    feature_summary[
        "유한비율_pct"
    ] = (
        100
        * feature_summary["유한voxel수"]
        / feature_summary["전체voxel수"]
    )

    feature_summary.to_csv(
        OUT / "14_특징별_유효성종합.csv",
        index=False,
        encoding="utf-8-sig"
    )

# 개발군 전체 통계는 품질 보고용
# 모델 학습 정규화 상수로 사용하지 않습니다.

save_json({
    "개발군완료환자수": completed,
    "전체뇌후보voxel수":
        total_positive + total_negative,
    "양성voxel수": total_positive,
    "음성voxel수": total_negative,
    "양성비율_pct": pct(
        total_positive,
        total_positive + total_negative
    ),
    "전체정답voxel수":
        total_reference,
    "뇌마스크외정답voxel수":
        total_reference - total_positive,
    "전체정답기준보존율_pct": pct(
        total_positive,
        total_reference
    ),
    "학습정규화에사용금지": True
}, OUT / "15_클래스불균형_현황.json")


# =============================================================================
# 20. 기존 환자 단위 Fold 연결
# =============================================================================

fold_rows = []

for fold in range(1, 6):

    for subject in sorted(dev):

        role = (
            "OUTER_VALIDATION"
            if int(
                fold_map[subject]
            ) == fold
            else "OUTER_TRAIN"
        )

        fold_rows.append({
            "outer_fold": fold,
            "환자": subject,
            "역할": role,
            "sampling_allowed":
                role == "OUTER_TRAIN",
            "full_distribution_required":
                role == "OUTER_VALIDATION",
            "완료자료존재":
                (
                    FEATURE_DIR
                    / subject
                    / "_COMPLETE.json"
                ).is_file()
        })

save_csv(
    fold_rows,
    "16_OuterFold_환자분할.csv"
)

fold_ok = True

for fold in range(1, 6):

    train_set = {
        r["환자"]
        for r in fold_rows
        if r["outer_fold"] == fold
        and r["역할"] == "OUTER_TRAIN"
    }

    val_set = {
        r["환자"]
        for r in fold_rows
        if r["outer_fold"] == fold
        and r["역할"]
        == "OUTER_VALIDATION"
    }

    fold_ok &= bool(
        not train_set.intersection(val_set)
        and train_set.union(val_set) == dev
        and len(val_set) == fold_counts[fold]
    )


# =============================================================================
# 21. 후속 학습 정책 고정
# =============================================================================

save_json({
    "STEP": STEP,

    "outer_patient_split_fixed": True,

    "inner_patient_split_required": True,

    "training_sampling_only_after_split": True,

    "inner_validation_sampling": False,

    "outer_validation_sampling": False,

    "training_feature_scaler_fit_scope":
        "TRAINING_PATIENTS_ONLY",

    "training_imputer_fit_scope":
        "TRAINING_PATIENTS_ONLY",

    "feature_selection_scope":
        "INNER_TRAIN_VALIDATION_ONLY",

    "threshold_selection_scope":
        "INNER_VALIDATION_ONLY",

    "calibration_scope":
        "INNER_OUT_OF_FOLD_OR_CALIBRATION_SET",

    "patient_weighting_required":
        True,

    "small_component_oversampling":
        "TRAIN_ONLY_PENDING_27_96",

    "hard_negative_mining":
        "TRAIN_ONLY_AFTER_BASELINE",

    "atlas_encoding":
        "CATEGORICAL_NOT_ORDINAL",

    "asymmetry":
        "EXPLORATORY_OPTIONAL_FEATURE_GROUP",

    "cta_padding":
        "CANDIDATE_FLAG_NOT_CONFIRMED_COVERAGE",

    "unknown_ctp":
        "PRESERVE_NAN_AND_VALIDITY",

    "outside_brain_reference":
        "COUNT_AS_MISSED_FOR_FULL_REFERENCE_METRICS",

    "full_reference_mask_retained":
        True,

    "clinical_covariates":
        "SEPARATE_AVAILABILITY_AUDIT_REQUIRED",

    "time_covariates":
        "SEPARATE_CONDITIONAL_MODEL_REQUIRED",

    "holdout_access":
        False,

    "external_validation_claim":
        False,

    "model_training":
        False,

    "team_model_integration":
        False,

    "required_metrics": [
        "AUROC",
        "AP",
        "Precision",
        "Recall",
        "Specificity",
        "Dice",
        "F1",
        "IoU",
        "HD95",
        "Small_component_detection",
        "FP_components_per_patient",
        "Volume_MAE",
        "Brier_score",
        "Calibration",
        "Train_validation_gap",
        "Fold_variability"
    ],

    "next_step":
        "27-96_LOGISTIC_REGRESSION_BASELINE",

    "next_step_automatic_execution":
        False

}, OUT / "17_후속학습정책.json")


# =============================================================================
# 22. 최종 필수조건
# =============================================================================

expected_input_count = (
    71 * len(EXPECTED_ROLES)
)

expected_feature_rows = (
    71 * len(FEATURE_NAMES)
)

expected_local_rows = (
    71 * len(MODALITIES)
    * len(LOCAL_RADII)
)

conditions = {
    "개발군71명":
        completed == 71,

    "처리오류0건":
        len(error_rows) == 0,

    "기존환자구성":
        {
            r["환자"]
            for r in patient_rows
        } == dev,

    "기존Fold유지":
        bool(fold_ok),

    "연결성분960개":
        len(component_rows) == 960,

    "병변크기별구성재현":
        size_counts == {
            "<=1mL": 860,
            "1-5mL": 50,
            ">5mL": 50
        },

    "전체병변부피재현":
        bool(
            np.isclose(
                component_volume,
                summary94[
                    "정답전체병변부피_mL"
                ],
                atol=1e-3,
                rtol=0
            )
        ),

    "입력영상수":
        len(access_rows)
        == expected_input_count,

    "기존입력SHA256검증":
        len(input_hashes)
        == expected_input_count,

    "특징기록수":
        len(feature_rows)
        == expected_feature_rows,

    "국소특징연산수":
        len(compute_rows)
        == expected_local_rows,

    "GPU사용시동등성검증":
        bool(
            not any(
                r["backend"] == "GPU"
                for r in compute_rows
            )
            or GPU_VERIFIED
        ),

    "출력자료6종":
        len(output_rows)
        == 71 * 6,

    "특징정답분리":
        completed == 71
        and all(
            r["정답로딩전X저장"]
            for r in patient_rows
        ),

    "정답로딩후X보존":
        completed == 71
        and all(
            r["정답로딩후X변경없음"]
            for r in patient_rows
        ),

    "정답마지막로딩":
        bool(order_ok),

    "전체뇌후보분포유지":
        completed == 71
        and all(
            r["전체뇌후보sampling없음"]
            for r in patient_rows
        ),

    "전체정답마스크보존":
        completed == 71
        and sum(
            r["역할"]
            == "Y_FULL_REFERENCE"
            for r in output_rows
        ) == 71,

    "보관군영상접근0":
        held_access == 0,

    "허용외환자접근0":
        outside_access == 0,

    "기존입력무결성":
        unchanged,

    "분할파일SHA256유지":
        sha256_file(SPLIT_FILE)
        == EXPECTED_SPLIT_SHA,

    "Fold파일SHA256유지":
        sha256_file(FOLD_FILE)
        == EXPECTED_FOLD_SHA
}

technical_ok = all(
    bool(v)
    for v in conditions.values()
)

save_csv(
    [
        {
            "검증항목": name,
            "통과": bool(result)
        }
        for name, result
        in conditions.items()
    ],
    "18_최종필수조건검증.csv"
)

print("\n[7] 최종 필수조건 검증")

for name, result in conditions.items():

    print(
        "[PASS]" if result else "[FAIL]",
        name
    )


# =============================================================================
# 23. 최종 검증 요약
# =============================================================================

gpu_operations = sum(
    r["backend"] == "GPU"
    for r in compute_rows
)

cpu_operations = sum(
    r["backend"] != "GPU"
    for r in compute_rows
)

fallback_operations = sum(
    r["backend"] == "CPU_FALLBACK"
    for r in compute_rows
)

total_output_bytes = sum(
    r["파일크기_bytes"]
    for r in output_rows
)

summary = {
    "STEP": STEP,
    "코드버전": VERSION,

    "개발군수": 71,
    "보관군수": 18,

    "검사성공환자수":
        completed,

    "검사오류환자수":
        len(error_rows),

    "병변연결성분수":
        len(component_rows),

    "1mL이하연결성분수":
        int(
            size_counts.get(
                "<=1mL", 0
            )
        ),

    "정답전체병변부피_mL":
        component_volume,

    "연속형및유효성특징수":
        len(FEATURE_NAMES),

    "범주형특징수":
        len(CATEGORY_NAMES),

    "특징기록행수":
        len(feature_rows),

    "전체뇌후보voxel수":
        total_positive
        + total_negative,

    "양성voxel수":
        total_positive,

    "음성voxel수":
        total_negative,

    "전체정답voxel수":
        total_reference,

    "양성비율_pct":
        pct(
            total_positive,
            total_positive
            + total_negative
        ),

    "뇌마스크외정답voxel수":
        total_reference
        - total_positive,

    "전체정답보존율_pct":
        pct(
            total_positive,
            total_reference
        ),

    "GPU_available":
        GPU_AVAILABLE,

    "GPU_verified":
        GPU_VERIFIED,

    "GPU연산횟수":
        gpu_operations,

    "CPU연산횟수":
        cpu_operations,

    "CPU_fallback횟수":
        fallback_operations,

    "실제영상접근수":
        len(access_rows),

    "이전SHA256일치영상수":
        len(input_hashes),

    "보관군영상접근수":
        held_access,

    "허용외환자접근수":
        outside_access,

    "입력자료변경없음":
        unchanged,

    "정답로딩순서검증":
        bool(order_ok),

    "저장자료수":
        len(output_rows),

    "총저장용량_GiB":
        float(
            total_output_bytes
            / 1024**3
        ),

    "총소요시간_seconds":
        float(
            time.perf_counter()
            - RUN_START
        ),

    "HDCTBET기존마스크유지":
        True,

    "CTA관측범위확정":
        False,

    "해부학적좌우대응확정":
        False,

    "최종학습마스크임상승인":
        False,

    "임상정보포함":
        False,

    "재관류시간포함":
        False,

    "전체개발군정규화":
        False,

    "Oversampling수행":
        False,

    "HardNegativeMining수행":
        False,

    "신규모델학습":
        False,

    "팀원모델통합":
        False,

    "기술적조건충족":
        technical_ok,

    "STEP27_96자동실행":
        False,

    "종합판정": (
        "PASS_TECHNICAL_DATASET_READY"
        if technical_ok
        else "FAIL_OR_REVIEW_REQUIRED"
    ),

    "결과폴더":
        str(OUT)
}

save_json(
    summary,
    OUT / "19_최종검증요약.json"
)

if technical_ok:

    save_json({
        "STEP": STEP,
        "VERSION": VERSION,
        "status": "PASS",
        "summary_SHA256": sha256_file(
            OUT / "19_최종검증요약.json"
        ),
        "ready_for_review": True,
        "holdout_access_allowed": False
    }, OUT / "_DATASET_READY.json")

print("\n" + "=" * 90)
print("STEP 27-95 최종 결과")
print("=" * 90)

print(
    json.dumps(
        summary,
        ensure_ascii=False,
        indent=2
    )
)

print("\n결과 저장 폴더:", OUT)

print("\n주의사항:")
print("전체 개발군 특징 캐시를 구성하였습니다.")
print("학습 Fold별 표본 추출은 아직 수행하지 않았습니다.")
print("임상정보 및 재관류 시간은 별도 연결 검증이 필요합니다.")
print("현재 결과는 학습 모델의 성능이 아닙니다.")
print("최종 모델 학습 및 보관군 평가는 수행하지 않았습니다.")
print("27-96은 자동 실행하지 않습니다.")

require(
    technical_ok,
    "27-95 기술적 필수조건 미충족"
)
