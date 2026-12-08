from pathlib import Path
from datetime import datetime

import gc
import re
import json
import hashlib
import traceback
import os

import numpy as np
import pandas as pd
import nibabel as nib

from scipy import ndimage as ndi
from scipy.stats import rankdata
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score
)

os.environ["MPLBACKEND"] = "Agg"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =============================================================================
# 0. 실행 설정
# =============================================================================

STEP = "27-94"
VERSION = "27-94-v1-환경맞춤"
SEED = 2794

DATA = Path(r"D:\Brain(Dataset)\Brain")

BASE = (
    DATA
    / "ISLES24_outputs_v7"
    / "atlas_batch"
    / "20261105_231601"
)

SPLIT_DIR = BASE / (
    "27_25_exploratory_baseline_"
    "20261115_042915_671523"
)

SOURCE90C = BASE / (
    "27_90C_hdctbet_perfusion_reconstruction_"
    "20261201_211329_306776"
)

SOURCE91 = BASE / (
    "27_91_reference_lesion_overlap_audit_"
    "20261201_233648_127384"
)

SOURCE92 = BASE / (
    "27_92_small_lesion_perfusion_signal_"
    "20261202_101708_538240"
)

# 실제 완료된 27-93 결과에서 정중면 후보와 연결성분 기록을 읽습니다.
SOURCE93 = BASE / (
    "27_93_hemispheric_asymmetry_audit_"
    "20261202_160230_961970"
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

MODALITIES = ["NCCT", "CTA"]

LOCAL_RADII = [2.0, 5.0]

MIN_LOCAL_SUPPORT = 0.50

MIDLINE_MARGIN_MM = 2.0

BOOTSTRAP_N = 2000

MAX_CONTROL = 5000
MAX_POSITIVE = 10000

# 병변 결과에 따라 영상 범위를 조정하지 않습니다.
# 실제 임상적 HU 임계값으로 사용하지 않습니다.
# 원본값과 별도로 국소 통계용 winsorization을 적용합니다.

LOCAL_CLIP_PERCENTILES = [0.5, 99.5]

# 전체 voxel 평가에서는 임의의 음성 표본 추출을 하지 않습니다.
# AP를 실제 평가 영역의 양성 비율에서 계산하기 위함입니다.

RUN_FULL_VOXEL_METRICS = True

# 개발군 환자에 대해 실제 특징 NIfTI를 모두 저장하면
# 저장 공간이 크게 증가할 수 있으므로
# 이번에는 특징의 정량 검증과 대표 QC만 수행합니다.
#
# 27-95에서 최종 고정된 특징 정책을 이용해
# 학습용 특징을 별도로 구성합니다.

SAVE_FEATURE_NIFTI = False

PRIORITY_SUBJECTS = {
    "sub-stroke0005",
    "sub-stroke0008",
    "sub-stroke0037",
    "sub-stroke0052",
    "sub-stroke0094",
    "sub-stroke0097",
    "sub-stroke0113"
}

STAMP = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

OUT = BASE / (
    "27_94_multimodal_anatomical_feature_audit_"
    + STAMP
)

if not BASE.is_dir():
    raise FileNotFoundError(f"기존 결과 폴더를 찾지 못했습니다. {BASE}")

OUT.mkdir(exist_ok=False)

QC_DIR = OUT / "multimodal_QC"
QC_DIR.mkdir()

print("=" * 90)
print("27-94. NCCT / CTA 및 해부학적 특징 검증")
print("=" * 90)
print("결과 저장 폴더:", OUT)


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


def sha256_file(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):

            h.update(block)

    return h.hexdigest()


def save_csv(rows, name, columns=None):

    if isinstance(rows, pd.DataFrame):
        df = rows
    else:
        df = pd.DataFrame(
            rows,
            columns=columns
        )

    df.to_csv(
        OUT / name,
        index=False,
        encoding="utf-8-sig"
    )


def save_json(data, name):

    with (OUT / name).open(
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


def nvox(mask):

    return int(np.count_nonzero(mask))


def pct(a, b):

    return float(
        100 * a / b
    ) if b else np.nan


def assert_unique(df, cols, message):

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


def sample_indices(indices, limit, rng):

    indices = np.asarray(indices)

    if len(indices) <= limit:
        return indices

    return indices[
        rng.choice(
            len(indices),
            size=limit,
            replace=False
        )
    ]


def rank_auc(positive, negative):

    p = np.asarray(positive)
    n = np.asarray(negative)

    p = p[np.isfinite(p)]
    n = n[np.isfinite(n)]

    if not len(p) or not len(n):
        return np.nan

    ranks = rankdata(
        np.concatenate([p, n]),
        method="average"
    )

    return float(
        (
            ranks[:len(p)].sum()
            - len(p) * (len(p) + 1) / 2
        )
        / (len(p) * len(n))
    )


def binary_mask(arr, name):

    require(
        np.isfinite(arr).all()
        and np.isin(arr, [0, 1]).all(),
        f"{name}: 비이진 마스크"
    )

    return arr == 1


def bootstrap_mean(values, seed=SEED):

    values = np.asarray(
        values,
        dtype=np.float64
    )

    values = values[
        np.isfinite(values)
    ]

    if len(values) < 2:
        return np.nan, np.nan

    rng = np.random.default_rng(seed)

    index = rng.integers(
        0,
        len(values),
        size=(BOOTSTRAP_N, len(values))
    )

    means = values[index].mean(axis=1)

    return tuple(
        np.percentile(
            means, [2.5, 97.5]
        )
    )


# =============================================================================
# 2. 기존 환자 분할 검증
# =============================================================================

print("\n[1] 기존 환자 분할 검증")

require(
    sha256_file(SPLIT_FILE)
    == EXPECTED_SPLIT_SHA,
    "기존 환자 분할 SHA256 불일치"
)

require(
    sha256_file(FOLD_FILE)
    == EXPECTED_FOLD_SHA,
    "기존 Fold SHA256 불일치"
)

split = read_csv(SPLIT_FILE)
folds = read_csv(FOLD_FILE)

assert_unique(
    split,
    ["subject"],
    "환자 분할 중복"
)

assert_unique(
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
    "환자 분할 불일치"
)

require(
    len(folds) == 71
    and set(folds["subject"]) == dev,
    "Fold 환자 불일치"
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
    "기존 5-Fold 불일치"
)

fold_map = (
    folds.set_index("subject")[
        "validation_fold"
    ].to_dict()
)

print("개발군:", len(dev))
print("보관군:", len(holdout))

for fold, count in fold_counts.items():

    print(
        f"Fold {fold}: "
        f"Train {71-count}, "
        f"Validation {count}"
    )


# =============================================================================
# 3. 이전 단계 결과 검증
# =============================================================================

print("\n[2] 이전 단계 결과 검증")

summary90c_path = (
    SOURCE90C / "26_최종검증요약.json"
)

summary91_path = (
    SOURCE91 / "30_최종검증요약.json"
)

summary92_path = (
    SOURCE92 / "13_최종검증요약.json"
)

summary93_path = (
    SOURCE93 / "22_최종검증요약.json"
)

summary90c = read_json(summary90c_path)
summary91 = read_json(summary91_path)
summary92 = read_json(summary92_path)
summary93 = read_json(summary93_path)

for name, record in [
    ("27-90C", summary90c),
    ("27-91", summary91),
    ("27-92", summary92),
    ("27-93", summary93)
]:

    require(
        record["STEP"] == name
        and record["기술적조건충족"] is True
        and record["검사성공환자수"] == 71
        and record["검사오류환자수"] == 0
        and record["보관군영상접근수"] == 0,
        f"{name}: 이전 단계 기술적 조건 불충족"
    )

for record in [
    summary91,
    summary92,
    summary93
]:

    require(
        record["병변연결성분수"] == 960
        and record["1mL이하연결성분수"] == 860,
        "이전 병변 구성 불일치"
    )

require(
    summary93["최종학습특징승인"] is False,
    "27-93 특징 승인 상태 확인 필요"
)

print(f"27-93 완료 결과: {SOURCE93}")
print("27-90C ~ 27-93 기술적 기록: PASS")
print("주의: 실제 해부학적 정합은 미확정 상태")


# =============================================================================
# 4. 기존 영상 경로 및 SHA256 연결
# =============================================================================

print("\n[3] 입력 영상 및 이전 SHA256 연결")

integrity91_path = (
    SOURCE91 / "26_입력자료_SHA256보존검증.csv"
)

integrity93_path = (
    SOURCE93 / "19_입력무결성검증.csv"
)

manifest90c_path = (
    SOURCE90C / "15_생성NIfTI_저장경로.csv"
)

integrity91 = read_csv(integrity91_path)
integrity93 = read_csv(integrity93_path)
manifest90c = read_csv(manifest90c_path)

for name, frame in [
    ("27-91", integrity91),
    ("27-93", integrity93)
]:

    require(
        frame["변경없음"]
        .astype(str)
        .str.lower()
        .eq("true")
        .all(),
        f"{name}: 기존 자료 변경 기록 존재"
    )

integrity91 = integrity91.loc[
    integrity91["환자"].notna()
].copy()

integrity93 = integrity93.loc[
    integrity93["환자"].notna()
].copy()

assert_unique(
    integrity91,
    ["환자", "역할", "출처"],
    "27-91 무결성 기록 중복"
)

assert_unique(
    integrity93,
    ["환자", "역할"],
    "27-93 무결성 기록 중복"
)

assert_unique(
    manifest90c,
    ["환자", "역할"],
    "27-90C NIfTI manifest 중복"
)

idx91 = integrity91.set_index(
    ["환자", "역할", "출처"]
)

idx93 = integrity93.set_index(
    ["환자", "역할"]
)

idx90c = manifest90c.set_index(
    ["환자", "역할"]
)

plane_path = (
    SOURCE93 / "04_정중면후보_QC.csv"
)

plane_df = read_csv(plane_path)

assert_unique(
    plane_df,
    ["환자"],
    "정중면 후보 중복"
)

require(
    len(plane_df) == 71
    and set(plane_df["환자"]) == dev,
    "정중면 후보 환자 구성 불일치"
)

plane_index = plane_df.set_index("환자")

comp93_path = (
    SOURCE93 / "06_연결성분별_재현성검증.csv"
)

comp93 = read_csv(comp93_path)

assert_unique(
    comp93,
    ["환자", "연결성분"],
    "이전 연결성분 중복"
)

require(
    len(comp93) == 960
    and set(comp93["환자"]) == dev,
    "이전 연결성분 불일치"
)

comp_index = comp93.set_index(
    ["환자", "연결성분"]
)

manifest = {}
manifest_rows = []

EXPECTED_ROLES = {
    "NCCT",
    "CTA",
    "BRAIN",
    "OBSERVATION",
    "ARTERIAL",
    "BRAINNETOME",
    "CTP_SCORE",
    "VALID_COUNT",
    "FINAL_LESION"
}


def validate_path(subject, role, path):

    require(
        subject in dev
        and subject not in holdout,
        "허용되지 않은 환자"
    )

    require(
        role in EXPECTED_ROLES,
        "허용되지 않은 영상 역할"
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
        f"환자 ID 불일치: {p}"
    )

    require(
        p.is_file()
        and p.name.lower().endswith(".nii.gz"),
        f"입력 NIfTI 없음: {p}"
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
            "정답 영상 경로 불일치"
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
            "추적 영상의 특징 사용 금지"
        )

    return p


def add_manifest(
    subject,
    role,
    path,
    expected_sha,
    provenance
):

    p = validate_path(
        subject,
        role,
        path
    )

    manifest[(subject, role)] = {
        "path": p,
        "sha256": expected_sha,
        "provenance": provenance
    }

    manifest_rows.append({
        "환자": subject,
        "역할": role,
        "경로": str(p),

        "이전기록SHA256":
            expected_sha,

        "이전단계해시확정":
            expected_sha is not None,

        "출처": provenance
    })


def add_from91(
    subject,
    role,
    old_role,
    source,
    role93=None
):

    row = idx91.loc[
        (subject, old_role, source)
    ]

    path = Path(
        row["경로"]
    ).resolve()

    sha = str(
        row["현재SHA256"]
    ).lower()

    require(
        sha == str(
            row["기존SHA256"]
        ).lower(),
        "27-91 해시 기록 불일치"
    )

    require(
        re.fullmatch(
            r"[0-9a-f]{64}", sha
        ) is not None,
        "기존 SHA256 형식 오류"
    )

    if role93 is not None:

        r93 = idx93.loc[
            (subject, role93)
        ]

        require(
            Path(
                r93["경로"]
            ).resolve() == path
            and str(
                r93["SHA256_before"]
            ).lower() == sha
            and str(
                r93["SHA256_after"]
            ).lower() == sha,
            "27-91과 27-93 영상 불일치"
        )

    if source == "90C_OUTPUT":

        r90 = idx90c.loc[
            (subject, old_role)
        ]

        require(
            Path(
                r90["경로"]
            ).resolve() == path
            and str(
                r90["SHA256"]
            ).lower() == sha
            and str(
                r90["저장값재현"]
            ).lower() == "true",
            "27-90C 저장 결과 불일치"
        )

    add_manifest(
        subject,
        role,
        path,
        sha,
        "VERIFIED_PREVIOUS_STAGE"
    )


for subject in sorted(dev):

    add_from91(
        subject,
        "NCCT",
        "NCCT",
        "90C_INPUT",
        "CT"
    )

    add_from91(
        subject,
        "BRAIN",
        "HDCTBET",
        "90C_INPUT",
        "BRAIN"
    )

    add_from91(
        subject,
        "OBSERVATION",
        "ctp_intersection_within_brain",
        "90C_OUTPUT"
    )

    add_from91(
        subject,
        "ARTERIAL",
        "ATLAS",
        "90C_INPUT",
        "ATLAS"
    )

    add_from91(
        subject,
        "BRAINNETOME",
        "Brainnetome",
        "90C_INPUT"
    )

    add_from91(
        subject,
        "CTP_SCORE",
        "relative_abnormality_score_PRIMARY",
        "90C_OUTPUT"
    )

    add_from91(
        subject,
        "VALID_COUNT",
        "valid_map_count_PRIMARY",
        "90C_OUTPUT"
    )

    add_from91(
        subject,
        "FINAL_LESION",
        "FINAL_LESION",
        "REFERENCE",
        "DWI_REFERENCE"
    )

    # CTA는 27-89C에서 확인한 정합 CTA 경로를 사용합니다.
    # 27-91~93에서는 CTA를 직접 사용하지 않았으므로
    # 이전 단계의 SHA256이 확인된 것처럼 기록하지 않습니다.

    cta_path = (
        DATA
        / "train"
        / "derivatives"
        / subject
        / "ses-01"
        / f"{subject}_ses-01_space-ncct_cta.nii.gz"
    )

    add_manifest(
        subject,
        "CTA",
        cta_path,
        None,
        "ALIGNED_CTA_NEW_HASH_BASELINE"
    )

require(
    len(manifest) == 71 * 9,
    "입력 manifest 행 수 불일치"
)

save_csv(
    manifest_rows,
    "01_입력영상_경로및출처검증.csv"
)

print("입력 영상 경로:", len(manifest))
print("이전 SHA256 확인 대상:", 71 * 8)
print("CTA 신규 SHA256 기준 기록:", 71)


# =============================================================================
# 5. 영상 접근 및 격자 검증
# =============================================================================

access_rows = []
grid_rows = []
input_hashes = {}


def load_image(subject, role, ref=None):

    record = manifest[(subject, role)]

    p = validate_path(
        subject,
        role,
        record["path"]
    )

    current_sha = sha256_file(p)

    expected_sha = record["sha256"]

    if expected_sha is not None:

        require(
            current_sha == expected_sha,
            f"{subject} {role}: 이전 SHA256 불일치"
        )

    img = nib.load(str(p))

    require(
        len(img.shape) == 3
        and np.isfinite(img.affine).all()
        and img.header.get_xyzt_units()[0] == "mm",
        f"{subject} {role}: 영상 공간 정보를 확인하세요. {p}"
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

    input_hashes[(subject, role)] = {
        "path": p,
        "sha256": current_sha
    }

    access_rows.append({
        "환자": subject,
        "역할": role,
        "경로": str(p),

        "SHA256_before":
            current_sha,

        "이전SHA256일치": (
            True if expected_sha is not None
            else None
        ),

        "정답평가전용":
            role == "FINAL_LESION"
    })

    grid_rows.append({
        "환자": subject,
        "역할": role,
        "shape": str(img.shape),
        "orientation": "".join(
            nib.aff2axcodes(img.affine)
        ),
        "qform_code": int(
            img.header["qform_code"]
        ),
        "sform_code": int(
            img.header["sform_code"]
        ),
        "격자일치": True,
        "공간단위": "mm"
    })

    return img, arr


def load_binary(subject, role, ref):

    _, arr = load_image(
        subject, role, ref
    )

    return binary_mask(arr, role)


def validate_atlas(arr, name):

    require(
        np.isfinite(arr).all()
        and (arr >= 0).all()
        and np.array_equal(
            arr, np.rint(arr)
        )
        and arr.max() <= 10000,
        f"{name}: Atlas 라벨 오류"
    )

    return np.ascontiguousarray(arr, dtype=np.int32)


# =============================================================================
# 6. NCCT / CTA 정답 독립적 특징
# =============================================================================

# 임의 방향으로 AUROC를 뒤집어 성능을 높이지 않습니다.
#
# NCCT 저밀도 특징은 낮은 값이 이상이라는
# 고정된 탐색적 가설로 평가합니다.
#
# CTA 저조영 특징 역시 사전에 지정한 가설이며
# 실제 혈관 폐색의 진단 기준은 아닙니다.

DIRECTION = {
    "NCCT": -1.0,
    "CTA": -1.0
}


def generate_local_statistics(
    arr,
    valid,
    spacing,
    radius_mm
):

    half = np.floor(
        radius_mm / spacing + 1e-8
    ).astype(int)

    window = tuple(
        int(2*h + 1) for h in half
    )

    work = np.where(
        valid, arr, 0
    ).astype(np.float32, copy=False)

    support = valid.astype(
        np.float32
    )

    square = np.square(
        work,
        dtype=np.float32
    )

    ndi.uniform_filter(
        work,
        size=window,
        output=work,
        mode="constant",
        cval=0
    )

    ndi.uniform_filter(
        square,
        size=window,
        output=square,
        mode="constant",
        cval=0
    )

    ndi.uniform_filter(
        support,
        size=window,
        output=support,
        mode="constant",
        cval=0
    )

    reliable = (
        valid
        & (support >= MIN_LOCAL_SUPPORT)
    )

    # 필터 결과를 평균과 표준편차 배열로 재사용해 메모리 복사를 줄입니다.
    np.divide(work, support, out=work, where=reliable)
    np.divide(square, support, out=square, where=reliable)
    work[~reliable] = np.nan
    square[~reliable] = np.nan

    np.multiply(work, work, out=support)
    np.subtract(square, support, out=square)
    np.maximum(square, 0, out=square)
    np.sqrt(square, out=square)

    mean, std = work, square

    require(
        not np.isfinite(
            mean[~valid]
        ).any(),
        "유효 영역 외부 평균값 생성"
    )

    require(
        not np.isfinite(
            std[~valid]
        ).any(),
        "유효 영역 외부 표준편차 생성"
    )

    return mean, std, window


def robust_normalize(arr, valid):

    values = arr[valid]

    require(
        len(values) >= 1000,
        "정규화 참조 voxel 부족"
    )

    median = float(
        np.median(values)
    )

    mad = float(
        np.median(
            np.abs(values - median)
        )
    )

    scale = 1.4826 * mad

    normalized = np.full(
        arr.shape,
        np.nan,
        dtype=np.float32
    )

    if scale > 1e-6:

        normalized[valid] = (
            arr[valid] - median
        ) / scale

        status = "EVALUABLE"

    else:

        status = "CONSTANT_OR_LOW_VARIATION"

    return normalized, median, scale, status


# =============================================================================
# 7. 27-93 정중면 후보 연결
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
        "기존 정중면 정보 오류"
    )

    warning = (
        str(
            row["정중면품질경고"]
        ).lower() == "true"
    )

    return {
        "center": center,
        "normal": normal,
        "warning": warning
    }


def reflected_feature(
    arr,
    valid,
    ref,
    plane,
    direction,
    normalized=False
):

    result = np.full(
        arr.shape,
        np.nan,
        dtype=np.float32
    )

    affine = ref.affine
    inv = np.linalg.inv(affine)

    center = plane["center"]
    normal = plane["normal"]

    spacing = nib.affines.voxel_sizes(
        affine
    )

    tolerance = float(
        np.linalg.norm(spacing)
        + 1e-4
    )

    values = np.abs(arr[valid])

    epsilon = max(
        1e-6,
        0.05 * float(np.median(values))
    )

    del values

    # 전체 voxel 좌표를 한꺼번에 생성하지 않고
    # 일정 크기의 블록으로 처리합니다.

    flat = np.flatnonzero(
        valid.ravel()
    )

    result_flat = result.reshape(-1)

    BLOCK = 200000

    paired_total = 0

    for start in range(
        0, len(flat), BLOCK
    ):

        selected = flat[
            start:start+BLOCK
        ]

        coords = np.column_stack(
            np.unravel_index(
                selected,
                arr.shape
            )
        )

        world = (
            coords @ affine[:3, :3].T
            + affine[:3, 3]
        )

        signed = (
            world - center
        ) @ normal

        reflected_world = (
            world
            - 2 * signed[:, None]
            * normal[None, :]
        )

        target = np.rint(
            reflected_world @ inv[:3, :3].T
            + inv[:3, 3]
        ).astype(np.int32)

        inside = np.all(
            (target >= 0)
            & (target < np.asarray(arr.shape)),
            axis=1
        )

        safe = target.copy()
        safe[~inside] = 0

        target_world = (
            safe @ affine[:3, :3].T
            + affine[:3, 3]
        )

        target_signed = (
            target_world - center
        ) @ normal

        target_valid = valid[
            safe[:, 0],
            safe[:, 1],
            safe[:, 2]
        ]

        roundtrip = (
            target_world
            - 2 * target_signed[:, None]
            * normal[None, :]
        )

        error = np.linalg.norm(
            roundtrip - world,
            axis=1
        )

        ok = (
            inside
            & target_valid
            & (
                np.abs(signed)
                >= MIDLINE_MARGIN_MM
            )
            & (
                signed * target_signed < 0
            )
            & (error <= tolerance)
        )

        source_values = arr[
            coords[ok, 0],
            coords[ok, 1],
            coords[ok, 2]
        ]

        target_values = arr[
            safe[ok, 0],
            safe[ok, 1],
            safe[ok, 2]
        ]

        difference = direction * (
            source_values - target_values
        )

        if normalized:

            difference = difference / (
                np.abs(source_values)
                + np.abs(target_values)
                + epsilon
            )

        result_flat[
            selected[ok]
        ] = difference

        paired_total += int(
            ok.sum()
        )

    require(
        not np.isfinite(
            result[~valid]
        ).any(),
        "유효 영역 외부 비대칭값 생성"
    )

    return result, paired_total


# =============================================================================
# 8. 전체 voxel 평가
# =============================================================================

def voxel_metrics(
    feature,
    lesion,
    domain
):

    mask = (
        domain
        & np.isfinite(feature)
    )

    y = lesion[mask]

    x = feature[mask]

    total = len(y)
    positive = int(y.sum())
    negative = total - positive

    row = {
        "평가voxel수": total,
        "양성voxel수": positive,
        "음성voxel수": negative,

        "AP기준선": (
            positive / total
            if total else np.nan
        ),

        "AUROC": np.nan,
        "AP": np.nan,
        "평가가능": False
    }

    if not positive or not negative:
        return row

    row.update({
        "AUROC": float(
            roc_auc_score(y, x)
        ),

        "AP": float(
            average_precision_score(
                y, x
            )
        ),

        "평가가능": True
    })

    return row


def paired_voxel_metrics(
    feature,
    baseline,
    lesion,
    domain
):

    common = (
        domain
        & np.isfinite(feature)
        & np.isfinite(baseline)
    )

    a = voxel_metrics(
        baseline,
        lesion,
        common
    )

    b = voxel_metrics(
        feature,
        lesion,
        common
    )

    return {
        "공통평가voxel수":
            a["평가voxel수"],

        "공통양성voxel수":
            a["양성voxel수"],

        "공통AP기준선":
            a["AP기준선"],

        "기준_AUROC":
            a["AUROC"],

        "신규_AUROC":
            b["AUROC"],

        "Delta_AUROC":
            b["AUROC"] - a["AUROC"],

        "기준_AP":
            a["AP"],

        "신규_AP":
            b["AP"],

        "Delta_AP":
            b["AP"] - a["AP"],

        "평가가능":
            a["평가가능"]
            and b["평가가능"]
    }


# =============================================================================
# 9. 병변 연결성분별 국소 평가
# =============================================================================

def compare_component_feature(
    subject,
    cid,
    size,
    feature_name,
    feature,
    lesion,
    labels,
    box,
    brain,
    observation,
    spacing,
    voxel_ml,
    rng
):

    margin = (
        np.ceil(
            5.0 / spacing
        ).astype(int) + 2
    )

    crop = tuple(
        slice(
            max(
                0,
                s.start - int(m)
            ),
            min(
                lesion.shape[i],
                s.stop + int(m)
            )
        )
        for i, (s, m) in enumerate(
            zip(box, margin)
        )
    )

    component = (
        labels[crop] == cid
    )

    f = feature[crop]

    distance = ndi.distance_transform_edt(
        ~component,
        sampling=spacing
    )

    nonlesion = (
        brain[crop]
        & ~lesion[crop]
    )

    rows = []

    domains = {
        "WHOLE_BRAIN_CANDIDATE":
            brain[crop],

        "CTP_OBSERVATION":
            brain[crop]
            & observation[crop],

        "OUTSIDE_CTP_OBSERVATION":
            brain[crop]
            & ~observation[crop]
    }

    rings = {
        "RING_0_2mm": (
            (distance > 0)
            & (distance <= 2.0)
        ),

        "RING_2_5mm": (
            (distance > 2.0)
            & (distance <= 5.0)
        )
    }

    for domain_name, domain in domains.items():

        p = f[
            component
            & domain
            & np.isfinite(f)
        ]

        positive_total = len(p)

        if len(p) > MAX_POSITIVE:

            p = p[
                sample_indices(
                    np.arange(len(p)),
                    MAX_POSITIVE,
                    rng
                )
            ]

        for ring_name, ring in rings.items():

            n = f[
                nonlesion
                & ring
                & domain
                & np.isfinite(f)
            ]

            negative_total = len(n)

            if len(n) > MAX_CONTROL:

                n = n[
                    sample_indices(
                        np.arange(len(n)),
                        MAX_CONTROL,
                        rng
                    )
                ]

            auc = rank_auc(p, n)

            rows.append({
                "환자": subject,

                "validation_fold":
                    int(fold_map[subject]),

                "연결성분": cid,
                "크기구간": size,
                "특징": feature_name,

                "평가영역":
                    domain_name,

                "비교영역":
                    ring_name,

                "전체連結成分voxel수":
                    nvox(component),

                "병변유효voxel수":
                    positive_total,

                "비병변유효voxel수":
                    negative_total,

                "표본병변voxel수":
                    len(p),

                "표本비병변voxel수":
                    len(n),

                "전체병변중유효비율_pct":
                    pct(
                        positive_total,
                        nvox(component)
                    ),

                "병변중앙값": (
                    float(np.median(p))
                    if len(p) else np.nan
                ),

                "비병변중앙값": (
                    float(np.median(n))
                    if len(n) else np.nan
                ),

                "AUROC": auc,

                "평가가능":
                    bool(np.isfinite(auc))
            })

    return rows


# =============================================================================
# 10. ROI별 영상 특징 및 실제 병변 평가
# =============================================================================

def roi_analysis(
    subject,
    atlas_name,
    atlas,
    brain,
    observation,
    lesion,
    ct,
    cta,
    voxel_ml
):

    label = atlas.reshape(-1)

    max_label = int(label.max())

    def counts(mask):

        return np.bincount(
            label[mask.reshape(-1)],
            minlength=max_label + 1
        )

    total = np.bincount(
        label,
        minlength=max_label + 1
    )

    brain_count = counts(brain)

    lesion_count = counts(lesion)

    observed_count = counts(
        brain & observation
    )

    lesion_brain_count = counts(
        lesion & brain
    )

    observed_lesion_count = counts(
        lesion & observation
    )

    ct_valid = (
        brain & np.isfinite(ct)
    )

    cta_valid = (
        brain & np.isfinite(cta)
    )

    ct_count = counts(ct_valid)
    cta_count = counts(cta_valid)

    ct_sum = np.bincount(
        label[ct_valid.reshape(-1)],
        weights=ct[ct_valid],
        minlength=max_label + 1
    )

    cta_sum = np.bincount(
        label[cta_valid.reshape(-1)],
        weights=cta[cta_valid],
        minlength=max_label + 1
    )

    rows = []

    for roi in np.flatnonzero(total):

        roi = int(roi)

        if roi == 0:
            continue

        n = int(total[roi])
        l = int(lesion_count[roi])

        rows.append({
            "환자": subject,

            "validation_fold":
                int(fold_map[subject]),

            "Atlas종류": atlas_name,
            "ROI라벨": roi,

            "전체ROIvoxel수": n,

            "전체ROI부피_mL":
                n * voxel_ml,

            "뇌마스크포함voxel수":
                int(brain_count[roi]),

            "CTP관측voxel수":
                int(observed_count[roi]),

            "NCCT유한voxel수":
                int(ct_count[roi]),

            "CTA유한voxel수":
                int(cta_count[roi]),

            "NCCT평균": (
                float(ct_sum[roi] / ct_count[roi])
                if ct_count[roi] else np.nan
            ),

            "CTA평균": (
                float(cta_sum[roi] / cta_count[roi])
                if cta_count[roi] else np.nan
            ),

            "정답병변voxel수": l,

            "정답병변부피_mL":
                l * voxel_ml,

            "전체ROI최종경색비율":
                float(l / n),

            "뇌마스크내병변voxel수":
                int(lesion_brain_count[roi]),

            "CTP관측내병변voxel수":
                int(observed_lesion_count[roi]),

            "CTP관측외병변voxel수":
                l - int(observed_lesion_count[roi]),

            "ROI라벨해부학적확정":
                False,

            "정답포함자료":
                True,

            "자료용도":
                "EXPLORATORY_EVALUATION_ONLY"
        })

    return rows


# =============================================================================
# 11. 합성 데이터 안전성 검증
# =============================================================================

print("\n[4] 합성 데이터 안전성 검증")

synthetic_rows = []

a = np.full(
    (15, 15, 15),
    30,
    dtype=np.float32
)

valid = np.ones(
    a.shape,
    dtype=bool
)

valid[:3] = False

mean, std, window = (
    generate_local_statistics(
        a,
        valid,
        np.array([1., 1., 1.]),
        2.0
    )
)

synthetic_rows.append({
    "검증": "일정신호국소평균",
    "통과": bool(
        np.allclose(
            mean[np.isfinite(mean)],
            30,
            atol=1e-5
        )
    )
})

synthetic_rows.append({
    "검증": "일정신호국소표준편차",
    "통과": bool(
        np.allclose(
            std[np.isfinite(std)],
            0,
            atol=0.02
        )
    )
})

synthetic_rows.append({
    "검증": "유효외특징NaN유지",
    "통과": bool(
        not np.isfinite(mean[~valid]).any()
        and not np.isfinite(std[~valid]).any()
    )
})

synthetic_rows.append({
    "검증": "AUROC동점처리",
    "통과": bool(
        np.isclose(
            rank_auc([1, 1], [1, 1]),
            0.5
        )
    )
})

test_feature = np.array(
    [0, 1, 2, 3],
    dtype=np.float32
)

test_lesion = np.array(
    [0, 0, 1, 1],
    dtype=bool
)

test_metrics = voxel_metrics(
    test_feature,
    test_lesion,
    np.ones(4, dtype=bool)
)

synthetic_rows.append({
    "검증": "완전구분AUROC_AP",
    "통과": bool(
        np.isclose(
            test_metrics["AUROC"], 1
        )
        and np.isclose(
            test_metrics["AP"], 1
        )
        and np.isclose(
            test_metrics["AP기준선"], 0.5
        )
    )
})

test_pair = paired_voxel_metrics(
    test_feature,
    test_feature,
    test_lesion,
    np.ones(4, dtype=bool)
)

synthetic_rows.append({
    "검증": "동일특징paired차이0",
    "통과": bool(
        test_pair["Delta_AUROC"] == 0
        and test_pair["Delta_AP"] == 0
    )
})

test_ref = nib.Nifti1Image(
    np.zeros((9, 9, 9), dtype=np.float32),
    np.eye(4)
)

test_arr = np.ones(
    (9, 9, 9),
    dtype=np.float32
)

test_valid = np.ones(
    test_arr.shape,
    dtype=bool
)

test_valid[6, 4, 4] = False

test_plane = {
    "center": np.array([4., 4., 4.]),
    "normal": np.array([1., 0., 0.])
}

test_asym, _ = reflected_feature(
    test_arr,
    test_valid,
    test_ref,
    test_plane,
    1.0
)

synthetic_rows.append({
    "검증": "반대쪽무효및정중면결측",
    "통과": bool(
        np.isnan(test_asym[2, 4, 4])
        and np.isnan(test_asym[4, 4, 4])
        and test_asym[1, 4, 4] == 0
    )
})

synthetic_ok = all(
    r["통과"] for r in synthetic_rows
)

save_csv(
    synthetic_rows,
    "02_합성데이터검증.csv"
)

require(
    synthetic_ok,
    "합성 데이터 검증 실패"
)

print("합성 데이터 검증: PASS")

del a, valid, mean, std
gc.collect()


# =============================================================================
# 12. 대표 환자 QC
# =============================================================================

def save_qc(
    subject,
    ref,
    ct,
    cta,
    brain,
    observation,
    arterial,
    bna,
    lesion
):

    transform = (
        nib.orientations.ornt_transform(
            nib.orientations.io_orientation(
                ref.affine
            ),
            nib.orientations.axcodes2ornt(
                ("R", "A", "S")
            )
        )
    )

    arrays = {}

    for name, arr in [
        ("CT", ct),
        ("CTA", cta),
        ("BRAIN", brain),
        ("OBS", observation),
        ("ARTERIAL", arterial),
        ("BNA", bna),
        ("LESION", lesion)
    ]:

        arrays[name] = (
            nib.orientations.apply_orientation(
                arr,
                transform
            )
        )

    spacing = nib.affines.voxel_sizes(
        nib.as_closest_canonical(ref).affine
    )

    finite_cta = cta[
        brain & np.isfinite(cta)
    ]

    cta_lo, cta_hi = np.percentile(
        finite_cta,
        [1, 99]
    )

    if cta_hi <= cta_lo:
        cta_hi = cta_lo + 1

    for axis, axis_name in [
        (0, "Sagittal"),
        (1, "Coronal"),
        (2, "Axial")
    ]:

        others = [
            i for i in range(3)
            if i != axis
        ]

        counts = arrays["BRAIN"].sum(
            axis=tuple(others)
        )

        active = np.flatnonzero(
            counts >= max(
                1,
                counts.max() * 0.05
            )
        )

        indices = set(
            int(round(x))
            for x in np.quantile(
                active,
                [0.15, 0.50, 0.85]
            )
        )

        lesion_counts = arrays["LESION"].sum(
            axis=tuple(others)
        )

        if lesion_counts.max() > 0:

            indices.add(
                int(
                    np.argmax(lesion_counts)
                )
            )

        indices = sorted(indices)

        aspect = (
            spacing[others[1]]
            / spacing[others[0]]
        )

        fig, axes = plt.subplots(
            len(indices),
            6,
            figsize=(17, 3 * len(indices)),
            squeeze=False
        )

        titles = [
            "NCCT",
            "CTA intensity",
            "Brain / observation",
            "Arterial atlas",
            "Brainnetome atlas",
            "Reference lesion (evaluation)"
        ]

        for i, index in enumerate(indices):

            sl = {
                k: np.take(
                    v,
                    index,
                    axis=axis
                ).T
                for k, v in arrays.items()
            }

            for ax in axes[i]:

                ax.imshow(
                    sl["CT"],
                    cmap="gray",
                    vmin=0,
                    vmax=100,
                    aspect=aspect,
                    origin="lower"
                )

                ax.axis("off")

            axes[i, 1].imshow(
                sl["CTA"],
                cmap="gray",
                vmin=cta_lo,
                vmax=cta_hi,
                aspect=aspect,
                origin="lower"
            )

            def contour(ax, mask, color):

                if mask.any() and not mask.all():

                    ax.contour(
                        mask.astype(np.uint8),
                        levels=[0.5],
                        colors=[color],
                        linewidths=0.8
                    )

            contour(
                axes[i, 2],
                sl["BRAIN"],
                "lime"
            )

            contour(
                axes[i, 2],
                sl["OBS"],
                "cyan"
            )

            for column, name in [
                (3, "ARTERIAL"),
                (4, "BNA")
            ]:

                masked = np.ma.masked_where(
                    sl[name] == 0,
                    sl[name]
                )

                axes[i, column].imshow(
                    masked,
                    cmap="nipy_spectral",
                    vmin=0,
                    vmax=max(
                        1,
                        arrays[name].max()
                    ),
                    alpha=0.45,
                    aspect=aspect,
                    origin="lower",
                    interpolation="nearest"
                )

            contour(
                axes[i, 5],
                sl["LESION"],
                "red"
            )

            axes[i, 0].text(
                0.02,
                0.02,
                f"Slice {index}",
                transform=axes[i, 0].transAxes,
                color="white",
                fontsize=8
            )

        for j, title in enumerate(titles):

            axes[0, j].set_title(
                title,
                fontsize=10
            )

        fig.suptitle(
            f"{subject} | {axis_name} | RAS+\n"
            "Exploratory anatomical / intensity QC "
            "- not vessel segmentation or prediction",
            fontsize=12
        )

        fig.tight_layout()

        fig.savefig(
            QC_DIR / (
                f"{subject}_{axis_name}"
                "_multimodal_QC.png"
            ),
            dpi=130,
            bbox_inches="tight"
        )

        plt.close(fig)


# =============================================================================
# 13. 결과 기록 및 정책
# =============================================================================

patient_rows = []
signal_rows = []
component_rows = []
local_rows = []
voxel_rows = []
# 전체 복셀 평가를 끈 경우에도 빈 표의 열 이름을 유지합니다.
PAIRED_COLUMNS = [
    "환자", "특징", "비교기준",
    "공통평가voxel수", "공통양성voxel수", "공통AP기준선",
    "기준_AUROC", "신규_AUROC", "Delta_AUROC",
    "기준_AP", "신규_AP", "Delta_AP", "평가가능"
]
paired_rows = []
roi_rows = []
feature_info_rows = []
error_rows = []

protected_files = [
    SPLIT_FILE,
    FOLD_FILE,
    summary90c_path,
    summary91_path,
    summary92_path,
    summary93_path,
    integrity91_path,
    integrity93_path,
    manifest90c_path,
    plane_path,
    comp93_path
]

protected_hashes = {
    str(p): sha256_file(p)
    for p in protected_files
}

save_json({
    "STEP": STEP,
    "VERSION": VERSION,
    "seed": SEED,
    "개발군수": 71,
    "보관군수": 18,

    "HDCTBET기존마스크유지": True,

    "국소창반폭_mm": LOCAL_RADII,

    "국소창최소유효비율":
        MIN_LOCAL_SUPPORT,

    "국소통계클립분위수":
        LOCAL_CLIP_PERCENTILES,

    "정중면제외거리_mm":
        MIDLINE_MARGIN_MM,

    "전체voxel평가":
        RUN_FULL_VOXEL_METRICS,

    "특징NIfTI저장":
        SAVE_FEATURE_NIFTI,

    "CTA신규해시기준기록":
        True,

    "CTA혈관분할확정":
        False,

    "CTA혈관폐색확정":
        False,

    "CTA유한값을실제조영관측으로확정":
        False,

    "정중면해부학적확정":
        False,

    "27_93실제실행코드별도검토필요":
        True,

    "정답기반특징계산":
        False,

    "신규모델학습":
        False,

    "팀원모델통합":
        False

}, "00_실행설정.json")


# =============================================================================
# 14. 환자별 실제 분석
# =============================================================================

def process_patient(subject):

    rng = np.random.default_rng(
        SEED + int(subject[-4:])
    )

    # -------------------------------------------------------------------------
    # 14-1. 초기 영상 및 기존 마스크 로딩
    # -------------------------------------------------------------------------

    ref, ct = load_image(
        subject, "NCCT"
    )

    spacing = nib.affines.voxel_sizes(
        ref.affine
    )

    require(
        np.isfinite(spacing).all()
        and (spacing > 0).all(),
        "voxel spacing 오류"
    )

    direction_matrix = (
        ref.affine[:3, :3]
        / spacing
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
        np.isfinite(voxel_ml)
        and voxel_ml > 0,
        "voxel 부피 오류"
    )

    _, cta = load_image(
        subject, "CTA", ref
    )

    brain = load_binary(
        subject,
        "BRAIN",
        ref
    )

    observation = load_binary(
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

    _, arterial = load_image(
        subject, "ARTERIAL", ref
    )

    arterial = validate_atlas(
        arterial, "ARTERIAL"
    )

    _, bna = load_image(
        subject, "BRAINNETOME", ref
    )

    bna = validate_atlas(
        bna, "BRAINNETOME"
    )

    _, ctp_score = load_image(
        subject,
        "CTP_SCORE",
        ref
    )

    _, valid_count = load_image(
        subject,
        "VALID_COUNT",
        ref
    )

    require(
        np.isfinite(valid_count).all()
        and np.isin(
            valid_count,
            [0, 1, 2, 3, 4]
        ).all(),
        "기존 유효 지도 수 오류"
    )

    ctp_evaluable = (
        valid_count > 0
    )

    del valid_count

    require(
        np.array_equal(
            np.isfinite(ctp_score),
            ctp_evaluable
        )
        and not (
            ctp_evaluable & ~observation
        ).any()
        and np.isnan(
            ctp_score[~ctp_evaluable]
        ).all(),
        "기존 CTP 점수 유효성 불일치"
    )

    require(
        (
            ctp_score[ctp_evaluable] >= 0
        ).all()
        and (
            ctp_score[ctp_evaluable] <= 1
        ).all(),
        "CTP 상대 점수 범위 오류"
    )

    plane = get_plane(subject)

    # 실제 CTA 관측 범위와 조영 품질이
    # 독립적으로 확인된 것은 아닙니다.
    # 여기서는 유한한 수치의 존재만 검사합니다.

    ct_valid = (
        brain & np.isfinite(ct)
    )

    cta_valid = (
        brain & np.isfinite(cta)
    )

    require(
        nvox(ct_valid) >= 1000
        and nvox(cta_valid) >= 1000,
        "NCCT 또는 CTA 유한값 부족"
    )

    # -------------------------------------------------------------------------
    # 14-2. 정답 미사용 영상 품질 기록
    # -------------------------------------------------------------------------

    current_signal = []

    for modality, arr, vm in [
        ("NCCT", ct, ct_valid),
        ("CTA", cta, cta_valid)
    ]:

        values = arr[vm]

        p01, p50, p99 = np.percentile(
            values,
            [1, 50, 99]
        )

        current_signal.append({
            "환자": subject,
            "영상": modality,

            "뇌마스크voxel수":
                nvox(brain),

            "유한voxel수":
                nvox(vm),

            "뇌내유한비율_pct":
                pct(nvox(vm), nvox(brain)),

            "뇌내0값비율_pct":
                pct(
                    nvox(vm & (arr == 0)),
                    nvox(vm)
                ),

            "뇌내음수비율_pct":
                pct(
                    nvox(vm & (arr < 0)),
                    nvox(vm)
                ),

            "최소값":
                float(values.min()),

            "최대값":
                float(values.max()),

            "p01":
                float(p01),

            "p50":
                float(p50),

            "p99":
                float(p99),

            "정답사용":
                False,

            "실제관측범위확정":
                False
        })

        del values

    # -------------------------------------------------------------------------
    # 14-3. 모든 초기 영상 로딩 완료 후 평가 정답 로딩
    # -------------------------------------------------------------------------

    lesion = load_binary(
        subject,
        "FINAL_LESION",
        ref
    )

    require(
        lesion.any(),
        "빈 병변 정답"
    )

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

    boxes = ndi.find_objects(
        labels
    )

    expected_ids = set(
        comp93.loc[
            comp93["환자"] == subject,
            "연결성분"
        ].astype(int)
    )

    require(
        expected_ids
        == set(range(1, n_components+1)),
        "27-93 연결성분 ID 불일치"
    )

    current_components = []

    for cid in range(
        1, n_components+1
    ):

        n = int(sizes[cid])
        volume = n * voxel_ml

        previous = comp_index.loc[
            (subject, cid)
        ]

        require(
            int(previous["voxel수"]) == n
            and np.isclose(
                float(
                    previous["병변부피_mL"]
                ),
                volume,
                atol=1e-7,
                rtol=0
            ),
            "27-93 개별 연결성분 재현 실패"
        )

        box = boxes[cid-1]

        local = (
            labels[box] == cid
        )

        brain_n = nvox(
            local & brain[box]
        )

        obs_n = nvox(
            local & observation[box]
        )

        ctp_n = nvox(
            local & ctp_evaluable[box]
        )

        for actual, expected in [
            (
                pct(brain_n, n),
                previous["뇌마스크포함률_pct"]
            ),
            (
                pct(obs_n, n),
                previous["CTP관측포함률_pct"]
            ),
            (
                pct(ctp_n, n),
                previous["유효값포함률_pct"]
            )
        ]:

            require(
                np.isclose(
                    actual,
                    expected,
                    atol=1e-7,
                    rtol=0
                ),
                "27-93 병변 포함률 불일치"
            )

        ct_n = nvox(
            local & ct_valid[box]
        )

        cta_n = nvox(
            local & cta_valid[box]
        )

        outside_ctp = (
            local
            & brain[box]
            & ~ctp_evaluable[box]
        )

        ct_recoverable = nvox(
            outside_ctp
            & ct_valid[box]
        )

        cta_recoverable = nvox(
            outside_ctp
            & cta_valid[box]
        )

        current_components.append({
            "환자": subject,
            "연결성분": cid,
            "voxel수": n,
            "병변부피_mL": volume,
            "크기구간": size_group(volume),

            "뇌마스크포함률_pct":
                pct(brain_n, n),

            "CTP관측포함률_pct":
                pct(obs_n, n),

            "CTP평가가능포함률_pct":
                pct(ctp_n, n),

            "NCCT유한값포함률_pct":
                pct(ct_n, n),

            "CTA유한값포함률_pct":
                pct(cta_n, n),

            "CTP완전평가불가":
                ctp_n == 0,

            "뇌마스크완전누락":
                brain_n == 0,

            "뇌내CTP평가불가병변voxel수":
                nvox(outside_ctp),

            "CTP평가불가중NCCT유한voxel수":
                ct_recoverable,

            "CTP평가불가중CTA유한voxel수":
                cta_recoverable,

            "동맥Atlas포함률_pct":
                pct(
                    nvox(
                        local
                        & (arterial[box] > 0)
                    ),
                    n
                ),

            "Brainnetome포함률_pct":
                pct(
                    nvox(
                        local
                        & (bna[box] > 0)
                    ),
                    n
                ),

            "27_93개별재현":
                True
        })

    # -------------------------------------------------------------------------
    # 14-4. 평가 영역 정의
    # -------------------------------------------------------------------------

    domains = {
        "WHOLE_BRAIN_CANDIDATE":
            brain,

        "CTP_EVALUABLE":
            brain & ctp_evaluable,

        "CTP_UNEVALUABLE_WITHIN_BRAIN":
            brain & ~ctp_evaluable
    }

    current_voxel = []
    current_paired = []
    current_local = []
    current_info = []

    # 전체 뇌 후보 기준의 CTP 점수 평가는
    # 실제로 유한한 CTP 위치만 포함합니다.
    # 평가 불가 위치를 정상 또는 0으로 대체하지 않습니다.

    for domain_name, domain in domains.items():

        result = voxel_metrics(
            ctp_score,
            lesion,
            domain
        )

        current_voxel.append({
            "환자": subject,
            "특징": "CTP_RELATIVE_SCORE",
            "평가영역": domain_name,
            **result,

            "전체영역voxel수":
                nvox(domain),

            "전체정답병변voxel수":
                nvox(lesion),

            "전체병변평가가능비율_pct":
                pct(
                    result["양성voxel수"],
                    nvox(lesion)
                )
        })

    # -------------------------------------------------------------------------
    # 14-5. 신규 특징 평가 함수
    # -------------------------------------------------------------------------

    def evaluate_feature(
        name,
        feature,
        source_valid,
        baseline=None
    ):

        require(
            not np.isfinite(
                feature[~source_valid]
            ).any(),
            f"{name}: 유효 영역 외부 특징 생성"
        )

        current_info.append({
            "환자": subject,
            "특징": name,

            "특징유한voxel수":
                nvox(
                    np.isfinite(feature)
                ),

            "뇌마스크voxel수":
                nvox(brain),

            "정답기반특징":
                False,

            "정중면품질경고":
                plane["warning"],

            "최종학습특징승인":
                False
        })

        if RUN_FULL_VOXEL_METRICS:

            for domain_name, domain in domains.items():

                result = voxel_metrics(
                    feature,
                    lesion,
                    domain
                )

                current_voxel.append({
                    "환자": subject,
                    "특징": name,
                    "평가영역": domain_name,
                    **result,

                    "전체영역voxel수":
                        nvox(domain),

                    "전체정답병변voxel수":
                        nvox(lesion),

                    "전체병변평가가능비율_pct":
                        pct(
                            result["양성voxel수"],
                            nvox(lesion)
                        )
                })

            # CTP와 신규 특징의 단독 구분력을
            # 동일한 평가 가능 voxel에서 비교합니다.
            # 특징 추가 효과나 결합 모델의 성능은 아닙니다.

            current_paired.append({
                "환자": subject,
                "특징": name,

                "비교기준":
                    "CTP_RELATIVE_SCORE",

                **paired_voxel_metrics(
                    feature,
                    ctp_score,
                    lesion,
                    ctp_evaluable
                )
            })

            if baseline is not None:

                current_paired.append({
                    "환자": subject,
                    "특징": name,

                    "비교기준":
                        "SAME_MODALITY_RAW",

                    **paired_voxel_metrics(
                        feature,
                        baseline,
                        lesion,
                        brain
                    )
                })

        for cid in range(
            1, n_components+1
        ):

            volume = int(
                sizes[cid]
            ) * voxel_ml

            current_local.extend(
                compare_component_feature(
                    subject,
                    cid,
                    size_group(volume),
                    name,
                    feature,
                    lesion,
                    labels,
                    boxes[cid-1],
                    brain,
                    observation,
                    spacing,
                    voxel_ml,
                    rng
                )
            )

    # -------------------------------------------------------------------------
    # 14-6. NCCT / CTA 특징을 순차적으로 계산
    # -------------------------------------------------------------------------

    # 특징 계산 함수는 초기 영상 및 유효성 정보만 사용합니다.
    # 정답은 evaluate_feature의 통계 평가에만 사용합니다.

    for modality, arr, vm in [
        ("NCCT", ct, ct_valid),
        ("CTA", cta, cta_valid)
    ]:

        print(
            "영상 특징 분석:",
            modality,
            flush=True
        )

        direction = DIRECTION[
            modality
        ]

        raw = np.full(
            arr.shape,
            np.nan,
            dtype=np.float32
        )

        raw[vm] = (
            direction * arr[vm]
        )

        evaluate_feature(
            f"{modality}_LOW_RAW",
            raw,
            vm
        )

        # CTA는 높은 조영 강도와 낮은 조영 강도를
        # 별개의 고정 탐색 특징으로 기록합니다.
        # 둘 중 좋은 방향을 자동으로 채택하지 않습니다.

        if modality == "CTA":

            high = -raw

            evaluate_feature(
                "CTA_HIGH_RAW",
                high,
                vm
            )

            del high

        normalized, med, scale, status = (
            robust_normalize(
                arr, vm
            )
        )

        normalized *= direction

        evaluate_feature(
            f"{modality}_LOW_ROBUST_Z",
            normalized,
            vm,
            raw
        )

        del normalized

        values = arr[vm]

        clip_lo, clip_hi = np.percentile(
            values,
            LOCAL_CLIP_PERCENTILES
        )

        del values

        clipped = np.clip(
            arr,
            clip_lo,
            clip_hi
        ).astype(np.float32, copy=False)

        for radius in LOCAL_RADII:

            radius_name = int(radius)

            mean, std, window = (
                generate_local_statistics(
                    clipped,
                    vm,
                    spacing,
                    radius
                )
            )

            mean *= direction

            evaluate_feature(
                f"{modality}_LOW_LOCAL_MEAN_{radius_name}MM",
                mean,
                vm,
                raw
            )

            del mean

            # 높은 국소 표준편차를 별도의
            # 영상 구조 불균질성 후보로 평가합니다.
            # 표준편차 자체를 병변 확률로 간주하지 않습니다.

            evaluate_feature(
                f"{modality}_HIGH_LOCAL_STD_{radius_name}MM",
                std,
                vm,
                raw
            )

            del std

            gc.collect()

        del clipped

        signed, paired_n = reflected_feature(
            arr,
            vm,
            ref,
            plane,
            direction,
            normalized=False
        )

        evaluate_feature(
            f"{modality}_SIGNED_ASYMMETRY",
            signed,
            vm,
            raw
        )

        del signed

        normalized_asym, paired_norm_n = (
            reflected_feature(
                arr,
                vm,
                ref,
                plane,
                direction,
                normalized=True
            )
        )

        require(
            paired_n == paired_norm_n,
            "비대칭 특징 대응 범위 불일치"
        )

        evaluate_feature(
            f"{modality}_NORMALIZED_ASYMMETRY",
            normalized_asym,
            vm,
            raw
        )

        del normalized_asym
        del raw

        current_info.append({
            "환자": subject,

            "특징":
                f"{modality}_FEATURE_PARAMETERS",

            "정규화중앙값": med,
            "정규화scale": scale,
            "정규화상태": status,

            "국소통계clip_lower":
                float(clip_lo),

            "국소통계clip_upper":
                float(clip_hi),

            "비대칭대응가능voxel수":
                paired_n,

            "정중면품질경고":
                plane["warning"],

            "정답기반특징":
                False,

            "최종학습특징승인":
                False
        })

        gc.collect()

    # -------------------------------------------------------------------------
    # 14-7. ROI별 분석
    # -------------------------------------------------------------------------

    current_roi = []

    for atlas_name, atlas in [
        ("ARTERIAL", arterial),
        ("BRAINNETOME", bna)
    ]:

        current_roi.extend(
            roi_analysis(
                subject,
                atlas_name,
                atlas,
                brain,
                observation,
                lesion,
                ct,
                cta,
                voxel_ml
            )
        )

    # -------------------------------------------------------------------------
    # 14-8. 대표 환자 QC
    # -------------------------------------------------------------------------

    if subject in PRIORITY_SUBJECTS:

        save_qc(
            subject,
            ref,
            ct,
            cta,
            brain,
            observation,
            arterial,
            bna,
            lesion
        )

    # -------------------------------------------------------------------------
    # 14-9. 환자 전체 분석 성공 후 결과 반영
    # -------------------------------------------------------------------------

    signal_rows.extend(current_signal)
    component_rows.extend(current_components)
    voxel_rows.extend(current_voxel)
    paired_rows.extend(current_paired)
    local_rows.extend(current_local)
    feature_info_rows.extend(current_info)
    roi_rows.extend(current_roi)

    patient_rows.append({
        "환자": subject,

        "validation_fold":
            int(fold_map[subject]),

        "상태": "SUCCESS",

        "병변연결성분수":
            n_components,

        "병변부피_mL":
            nvox(lesion) * voxel_ml,

        "HDCTBET병변포함률_pct":
            pct(
                nvox(lesion & brain),
                nvox(lesion)
            ),

        "CTP병변평가가능비율_pct":
            pct(
                nvox(
                    lesion & ctp_evaluable
                ),
                nvox(lesion)
            ),

        "NCCT유한값병변포함률_pct":
            pct(
                nvox(lesion & ct_valid),
                nvox(lesion)
            ),

        "CTA유한값병변포함률_pct":
            pct(
                nvox(lesion & cta_valid),
                nvox(lesion)
            ),

        "정중면품질경고":
            plane["warning"],

        "국소특징비교행수":
            len(current_local),

        "ROI행수":
            len(current_roi)
    })

    print(
        "연결성분:",
        n_components
    )

    print(
        "국소 특징 비교행:",
        len(current_local)
    )

    print("환자 처리: SUCCESS")


# =============================================================================
# 15. 개발군 전체 분석
# =============================================================================

print("\n[5] 개발군 71명 분석 시작")

for index, subject in enumerate(
    sorted(dev),
    start=1
):

    print("\n" + "-" * 90)
    print(
        f"[{index}/71] {subject}"
    )

    try:

        process_patient(subject)

    except Exception as e:

        error_rows.append({
            "환자": subject,
            "오류": str(e),
            "상세": traceback.format_exc()
        })

        print(
            "ERROR:",
            subject,
            str(e)
        )

        if isinstance(e, MemoryError):

            print(
                "메모리 오류: 후속 실행 중단"
            )

            break

    finally:

        plt.close("all")
        gc.collect()

        save_csv(
            patient_rows,
            "03_환자별_처리결과.csv"
        )

        save_csv(
            error_rows,
            "99_처리오류.csv",
            columns=[
                "환자", "오류", "상세"
            ]
        )


# =============================================================================
# 16. 전체 정량 결과 저장
# =============================================================================

print("\n[6] 정량 결과 저장")

save_csv(
    signal_rows,
    "04_NCCT_CTA_영상신호검증.csv"
)

save_csv(
    component_rows,
    "05_연결성분별_멀티모달평가가능성.csv"
)

save_csv(
    voxel_rows,
    "06_환자별_voxel_AUROC_AP.csv"
)

save_csv(
    paired_rows,
    "07_공통voxel_paired성능비교.csv",
    columns=PAIRED_COLUMNS
)

save_csv(
    local_rows,
    "08_연결성분별_국소특징비교.csv"
)

save_csv(
    roi_rows,
    "09_ROI별_영상및병변특징_평가전용.csv"
)

save_csv(
    feature_info_rows,
    "10_특징계산및유효성기록.csv"
)

save_csv(
    access_rows,
    "11_실제영상접근기록.csv"
)

save_csv(
    grid_rows,
    "12_영상격자검증.csv"
)

require(
    len(patient_rows) == 71
    and not error_rows
    and {
        r["환자"] for r in patient_rows
    } == dev,
    f"개발군 분석 미완료. 환자별 오류를 확인하세요. {OUT / '99_처리오류.csv'}"
)

component_df = pd.DataFrame(
    component_rows
)

voxel_df = pd.DataFrame(
    voxel_rows
)

paired_df = pd.DataFrame(paired_rows, columns=PAIRED_COLUMNS)

local_df = pd.DataFrame(
    local_rows
)

roi_df = pd.DataFrame(
    roi_rows
)

assert_unique(
    component_df,
    ["환자", "연결성분"],
    "연결성분 중복"
)

assert_unique(
    local_df,
    [
        "환자",
        "연결성분",
        "특징",
        "평가영역",
        "비교영역"
    ],
    "국소 특징 결과 중복"
)

assert_unique(
    voxel_df,
    [
        "환자",
        "특징",
        "평가영역"
    ],
    "voxel 성능 기록 중복"
)

assert_unique(
    paired_df,
    [
        "환자",
        "특징",
        "비교기준"
    ],
    "paired 성능 기록 중복"
)

require(
    len(component_df) == 960
    and set(zip(
        component_df["환자"],
        component_df["연결성분"]
    )) == set(comp_index.index),
    "개별 연결성분 재현 실패"
)

size_counts = (
    component_df["크기구간"]
    .value_counts()
    .to_dict()
)

require(
    size_counts == {
        "<=1mL": 860,
        "1-5mL": 50,
        ">5mL": 50
    },
    "병변 크기별 재현 실패"
)

require(
    np.isclose(
        component_df["병변부피_mL"].sum(),
        summary93["정답전체병변부피_mL"],
        atol=1e-3,
        rtol=0
    ),
    "전체 병변 부피 불일치"
)


# =============================================================================
# 17. 환자 단위 voxel 성능 종합
# =============================================================================

print("\n[7] 환자 단위 종합 성능 분석")

voxel_summary = []

for keys, group in voxel_df.groupby(
    ["특징", "평가영역"],
    sort=True
):

    name, domain = keys

    evaluable = group.loc[
        group["평가가능"]
    ]

    auc_lo, auc_hi = bootstrap_mean(
        evaluable["AUROC"]
    )

    ap_lo, ap_hi = bootstrap_mean(
        evaluable["AP"]
    )

    voxel_summary.append({
        "특징": name,
        "평가영역": domain,

        "전체환자수":
            len(group),

        "평가가능환자수":
            len(evaluable),

        "환자평균AUROC":
            evaluable["AUROC"].mean(),

        "AUROC_95CI_lower":
            auc_lo,

        "AUROC_95CI_upper":
            auc_hi,

        "환자평균AP":
            evaluable["AP"].mean(),

        "AP_95CI_lower":
            ap_lo,

        "AP_95CI_upper":
            ap_hi,

        "환자평균AP기준선":
            evaluable["AP기준선"].mean(),

        "평균전체병변평가가능비율_pct":
            group[
                "전체병변평가가능비율_pct"
            ].mean()
    })

voxel_summary_df = pd.DataFrame(
    voxel_summary
)

save_csv(
    voxel_summary_df,
    "13_voxel성능_종합요약.csv"
)


# =============================================================================
# 18. 동일 voxel 기반 paired 비교
# =============================================================================

paired_summary = []

for keys, group in paired_df.groupby(
    ["특징", "비교기준"],
    sort=True
):

    name, baseline_name = keys

    g = group.loc[
        group["평가가능"]
    ]

    auc_lo, auc_hi = bootstrap_mean(
        g["Delta_AUROC"]
    )

    ap_lo, ap_hi = bootstrap_mean(
        g["Delta_AP"]
    )

    paired_summary.append({
        "특징": name,
        "비교기준": baseline_name,

        "평가가능환자수":
            len(g),

        "기준_평균AUROC":
            g["기준_AUROC"].mean(),

        "신규_평균AUROC":
            g["신규_AUROC"].mean(),

        "평균Delta_AUROC":
            g["Delta_AUROC"].mean(),

        "Delta_AUROC_95CI_lower":
            auc_lo,

        "Delta_AUROC_95CI_upper":
            auc_hi,

        "기준_평균AP":
            g["기준_AP"].mean(),

        "신규_평균AP":
            g["신규_AP"].mean(),

        "평균Delta_AP":
            g["Delta_AP"].mean(),

        "Delta_AP_95CI_lower":
            ap_lo,

        "Delta_AP_95CI_upper":
            ap_hi,

        "AUROC개선환자수":
            int(
                (g["Delta_AUROC"] > 0).sum()
            ),

        "AP개선환자수":
            int(
                (g["Delta_AP"] > 0).sum()
            ),

        "두지표동시개선환자수":
            int(
                (
                    (g["Delta_AUROC"] > 0)
                    & (g["Delta_AP"] > 0)
                ).sum()
            )
    })

save_csv(
    paired_summary,
    "14_paired성능_종합요약.csv",
    columns=[
        "특징", "비교기준", "평가가능환자수",
        "기준_평균AUROC", "신규_평균AUROC", "평균Delta_AUROC",
        "Delta_AUROC_95CI_lower", "Delta_AUROC_95CI_upper",
        "기준_평균AP", "신규_평균AP", "평균Delta_AP",
        "Delta_AP_95CI_lower", "Delta_AP_95CI_upper",
        "AUROC개선환자수", "AP개선환자수", "두지표동시개선환자수"
    ]
)


# =============================================================================
# 19. 작은 병변 국소 특징의 환자 단위 집계
# =============================================================================

local_keys = [
    "크기구간",
    "특징",
    "평가영역",
    "비교영역"
]

eligible_local = local_df.loc[
    local_df["평가가능"]
].copy()

patient_local = (
    eligible_local.groupby(
        ["환자"] + local_keys,
        as_index=False
    )
    .agg(
        AUROC=("AUROC", "mean"),

        평가연결성분수=(
            "AUROC", "size"
        ),

        평균병변유효비율_pct=(
            "전체병변중유효비율_pct",
            "mean"
        )
    )
)

save_csv(
    patient_local,
    "15_환자단위_국소특징성능.csv"
)

local_summary = []

for keys, group in local_df.groupby(
    local_keys,
    sort=True
):

    values = patient_local

    for col, value in zip(
        local_keys, keys
    ):

        values = values.loc[
            values[col] == value
        ]

    lo, hi = bootstrap_mean(
        values["AUROC"]
    )

    eligible = group.loc[
        group["평가가능"]
    ]

    local_summary.append({
        **dict(
            zip(local_keys, keys)
        ),

        "전체연결성분수":
            len(group),

        "평가가능연결성분수":
            len(eligible),

        "평가가능환자수":
            len(values),

        "연결성분평균AUROC":
            eligible["AUROC"].mean(),

        "환자평균AUROC":
            values["AUROC"].mean(),

        "AUROC_95CI_lower":
            lo,

        "AUROC_95CI_upper":
            hi,

        "평균병변유효비율_pct":
            group[
                "전체병변중유효비율_pct"
            ].mean()
    })

local_summary_df = pd.DataFrame(
    local_summary
)

save_csv(
    local_summary_df,
    "16_국소특징_종합요약.csv"
)

small_summary = local_summary_df.loc[
    local_summary_df["크기구간"]
    == "<=1mL"
].copy()

save_csv(
    small_summary,
    "17_작은병변_NCCT_CTA_구분력.csv"
)


# =============================================================================
# 20. CTP 평가 불가 병변의 대체 영상 정보 확인
# =============================================================================

small = component_df.loc[
    component_df["크기구간"] == "<=1mL"
].copy()

small_unknown = small.loc[
    small["CTP완전평가불가"]
].copy()

save_csv(
    small_unknown,
    "18_CTP완전평가불가_작은병변.csv"
)

unknown_summary = []

for name, group in component_df.groupby(
    "크기구간"
):

    unknown = group.loc[
        group["CTP완전평가불가"]
    ]

    unknown_summary.append({
        "크기구간": name,

        "전체연결성분수":
            len(group),

        "CTP완전평가불가수":
            len(unknown),

        "CTP불가중NCCT일부유한수":
            int(
                (
                    unknown[
                        "NCCT유한값포함률_pct"
                    ] > 0
                ).sum()
            ),

        "CTP불가중CTA일부유한수":
            int(
                (
                    unknown[
                        "CTA유한값포함률_pct"
                    ] > 0
                ).sum()
            ),

        "CTP불가중NCCT전체유한수":
            int(
                np.isclose(
                    unknown[
                        "NCCT유한값포함률_pct"
                    ],
                    100
                ).sum()
            ),

        "CTP불가중CTA전체유한수":
            int(
                np.isclose(
                    unknown[
                        "CTA유한값포함률_pct"
                    ],
                    100
                ).sum()
            ),

        "뇌마스크완전누락수":
            int(
                group[
                    "뇌마스크완전누락"
                ].sum()
            )
    })

save_csv(
    unknown_summary,
    "19_CTP평가불가_대체영상정보요약.csv"
)

# 유한값이 존재한다는 것은
# 실제 병변 탐지에 성공했다는 의미가 아닙니다.
# 대체 영상 정보가 수치적으로 존재하는지를 나타냅니다.


# =============================================================================
# 21. Atlas 분석 영역 요약
# =============================================================================

atlas_summary = []

for name, g in roi_df.groupby(
    "Atlas종류"
):

    atlas_summary.append({
        "Atlas종류": name,
        "ROI행수": len(g),

        "환자수":
            g["환자"].nunique(),

        "고유라벨수":
            g["ROI라벨"].nunique(),

        "병변포함ROI행수":
            int(
                (
                    g["정답병변voxel수"] > 0
                ).sum()
            ),

        "NCCT유한값없는ROI행수":
            int(
                (
                    g["NCCT유한voxel수"] == 0
                ).sum()
            ),

        "CTA유한값없는ROI행수":
            int(
                (
                    g["CTA유한voxel수"] == 0
                ).sum()
            ),

        "CTP관측없는ROI행수":
            int(
                (
                    g["CTP관측voxel수"] == 0
                ).sum()
            ),

        "해부학적라벨정합확정":
            False
    })

save_csv(
    atlas_summary,
    "20_Atlas특징_종합요약.csv"
)


# =============================================================================
# 22. 입력 자료 무결성 및 접근 검증
# =============================================================================

print("\n[8] 기존 입력 자료 보존 검증")

integrity_rows = []

for (subject, role), record in input_hashes.items():

    p = validate_path(
        subject,
        role,
        record["path"]
    )

    after = sha256_file(p)

    expected = manifest[
        (subject, role)
    ]["sha256"]

    integrity_rows.append({
        "환자": subject,
        "역할": role,
        "경로": str(p),

        "SHA256_before":
            record["sha256"],

        "SHA256_after":
            after,

        "변경없음":
            after == record["sha256"],

        "이전단계SHA256일치": (
            after == expected
            if expected is not None
            else None
        ),

        "이전단계SHA256확인불가":
            expected is None
    })

for path, before in protected_hashes.items():

    after = sha256_file(
        Path(path)
    )

    integrity_rows.append({
        "환자": None,

        "역할":
            "PROTECTED_METADATA",

        "경로": path,

        "SHA256_before":
            before,

        "SHA256_after":
            after,

        "변경없음":
            before == after,

        "이전단계SHA256일치":
            None
    })

save_csv(
    integrity_rows,
    "21_입력자료_SHA256보존검증.csv"
)

unchanged = all(
    r["변경없음"]
    for r in integrity_rows
)

access_df = pd.DataFrame(
    access_rows
)

assert_unique(
    access_df,
    ["환자", "역할"],
    "영상 접근 중복"
)

holdout_access = int(
    access_df["환자"]
    .isin(holdout)
    .sum()
)

outside_access = int(
    (~access_df["환자"].isin(dev))
    .sum()
)

order_ok = True

for subject, g in access_df.groupby(
    "환자"
):

    roles = g["역할"].tolist()

    if (
        len(roles) != 9
        or set(roles) != EXPECTED_ROLES
        or roles[-1] != "FINAL_LESION"
    ):

        order_ok = False

previous_hash_count = sum(
    r["이전단계SHA256일치"] is True
    for r in integrity_rows
)

cta_new_hash_count = sum(
    r["역할"] == "CTA"
    and r["변경없음"]
    and r.get(
        "이전단계SHA256확인불가"
    ) is True
    for r in integrity_rows
)


# =============================================================================
# 23. 최종 필수조건 검증
# =============================================================================

# NCCT 8개 + CTA 9개 = 신규 특징 17개
#
# NCCT:
# RAW, ROBUST_Z, MEAN_2, STD_2,
# MEAN_5, STD_5, SIGNED, NORMALIZED
#
# CTA:
# 위 8개 + HIGH_RAW

EXPECTED_FEATURES = 17

expected_local_rows = (
    960
    * EXPECTED_FEATURES
    * 3
    * 2
)

# 기존 CTP 점수 1개 + 신규 특징 17개
expected_voxel_rows = (
    71 * (EXPECTED_FEATURES + 1) * 3
)

# 각 신규 특징과 CTP 점수 비교 17개
# RAW가 아닌 파생 특징의 동일 영상 RAW 비교 14개
expected_paired_rows = (
    71 * (17 + 14)
)

expected_qc = (
    len(PRIORITY_SUBJECTS & dev)
    * 3
)

conditions = {
    "합성데이터검증":
        synthetic_ok,

    "개발군71명처리":
        len(patient_rows) == 71,

    "처리오류0건":
        len(error_rows) == 0,

    "연결성분960개":
        len(component_df) == 960,

    "작은병변860개":
        len(small) == 860,

    "개별연결성분재현":
        bool(
            component_df[
                "27_93개별재현"
            ].all()
        ),

    "CTP완전평가불가작은병변98개재현":
        len(small_unknown) == 98,

    "NCCT_CTA신호검증142행":
        len(signal_rows) == 142,

    "신규특징17개":
        local_df["특징"].nunique()
        == EXPECTED_FEATURES,

    "국소특징행수":
        len(local_df) == expected_local_rows,

    "전체voxel평가행수": (
        len(voxel_df) == expected_voxel_rows
        if RUN_FULL_VOXEL_METRICS
        else len(voxel_df) == 71 * 3
    ),

    "paired평가행수": (
        len(paired_df) == expected_paired_rows
        if RUN_FULL_VOXEL_METRICS
        else len(paired_df) == 0
    ),

    "이전ROI행수재현":
        len(roi_df) == summary91["ROI비교행수"],

    "전체영상접근639건":
        len(access_df) == 639,

    "이전SHA256일치568건":
        previous_hash_count == 568,

    "CTA신규기준71건":
        cta_new_hash_count == 71,

    "정답마지막로딩":
        order_ok,

    "보관군접근0건":
        holdout_access == 0,

    "허용외환자접근0건":
        outside_access == 0,

    "기존입력자료보존":
        unchanged,

    "QC이미지수":
        len(
            list(QC_DIR.glob("*.png"))
        ) == expected_qc
}

technical_ok = all(
    bool(v)
    for v in conditions.values()
)

save_csv(
    [
        {
            "검증항목": k,
            "통과": bool(v)
        }
        for k, v in conditions.items()
    ],
    "22_최종필수조건검증.csv"
)

for name, result in conditions.items():

    print(
        "[PASS]" if result else "[FAIL]",
        name
    )


# =============================================================================
# 24. 후속 모델 학습 정책
# =============================================================================

save_json({
    "STEP": STEP,

    "analysis_status":
        "EXPLORATORY_MULTIMODAL_FEATURE_AUDIT",

    "technical_validation_passed":
        technical_ok,

    "hdctbet_retained":
        True,

    "hdctbet_retrained":
        False,

    "actual_brain_mask_approved":
        False,

    "actual_ctp_coverage_confirmed":
        False,

    "cta_anatomical_registration_confirmed":
        False,

    "cta_vessel_segmentation_confirmed":
        False,

    "cta_lvo_detection_confirmed":
        False,

    "anatomical_atlas_mapping_confirmed":
        False,

    "asymmetry_registration_confirmed":
        False,

    "reference_based_feature_values":
        False,

    "reference_based_evaluation_sampling":
        True,

    "reference_based_threshold_optimization":
        False,

    "unknown_treated_as_normal":
        False,

    "automatic_feature_selection":
        False,

    "automatic_patient_exclusion":
        False,

    "hard_ctp_exclusion":
        False,

    "model_training":
        False,

    "team_model_integration":
        False,

    "final_holdout_access":
        False,

    "next_step":
        "27-95_VOXEL_TRAINING_DATA_CONSTRUCTION",

    "next_step_automatic_execution":
        False,

    "required_model_metrics": [
        "AUROC",
        "AP",
        "Precision",
        "Recall",
        "Specificity",
        "Dice_F1",
        "IoU",
        "HD95",
        "Small_component_detection",
        "False_positive_components_per_patient",
        "Volume_MAE",
        "Brier_score",
        "Calibration",
        "Patient_level_variability",
        "Train_validation_gap"
    ],

    "notes": [
        "CTA 조영 강도는 실제 혈관 분할 결과가 아님",
        "CTA 유한값 존재는 실제 영상 관측 범위의 증명이 아님",
        "Atlas 숫자 라벨 자체를 연속형 위험도로 사용하지 않음",
        "정답 기반 국소 비교 영역은 평가 전용",
        "ROI 평가 파일에는 정답이 포함되어 학습 입력으로 직접 사용 금지",
        "단독 특징 AUROC 차이는 결합 모델의 추가 예측 효과가 아님",
        "모델 및 특징 선택은 환자 단위 학습 fold 내부에서 검증",
        "보관군 18명은 최종 방법 확정 후 1회 평가",
        "다중 비교 보정 없는 탐색적 신뢰구간"
    ]
}, "23_후속연구정책.json")


# =============================================================================
# 25. 최종 요약
# =============================================================================

summary = {
    "STEP": STEP,
    "코드버전": VERSION,

    "개발군수": len(dev),
    "보관군수": len(holdout),

    "검사성공환자수":
        len(patient_rows),

    "검사오류환자수":
        len(error_rows),

    "병변연결성분수":
        len(component_df),

    "1mL이하연결성분수":
        len(small),

    "1_5mL연결성분수":
        int(size_counts["1-5mL"]),

    "5mL초과연결성분수":
        int(size_counts[">5mL"]),

    "정답전체병변부피_mL":
        float(
            component_df[
                "병변부피_mL"
            ].sum()
        ),

    "개별연결성분재현":
        True,

    "NCCT_CTA신호검증행수":
        len(signal_rows),

    "신규특징종류수":
        int(
            local_df["특징"].nunique()
        ),

    "국소특징비교행수":
        len(local_df),

    "평가가능국소특징비교행수":
        int(
            local_df[
                "평가가능"
            ].sum()
        ),

    "전체voxel평가행수":
        len(voxel_df),

    "공통voxel평가행수":
        len(paired_df),

    "ROI비교행수":
        len(roi_df),

    "CTP완전평가불가작은병변수":
        len(small_unknown),

    "CTP불가작은병변중NCCT유한값존재수":
        int(
            (
                small_unknown[
                    "NCCT유한값포함률_pct"
                ] > 0
            ).sum()
        ),

    "CTP불가작은병변중CTA유한값존재수":
        int(
            (
                small_unknown[
                    "CTA유한값포함률_pct"
                ] > 0
            ).sum()
        ),

    "실제영상접근수":
        len(access_df),

    "이전단계SHA256일치영상수":
        previous_hash_count,

    "CTA신규SHA256기준기록수":
        cta_new_hash_count,

    "QC이미지수":
        len(
            list(QC_DIR.glob("*.png"))
        ),

    "보관군영상접근수":
        holdout_access,

    "허용외환자접근수":
        outside_access,

    "입력자료변경없음":
        unchanged,

    "정답로딩순서검증":
        order_ok,

    "HDCTBET기존마스크유지":
        True,

    "HDCTBET재학습":
        False,

    "정답기반특징계산":
        False,

    "정답기반평가표본선택":
        True,

    "정답기반임계값최적화":
        False,

    "신규모델학습":
        False,

    "팀원모델통합":
        False,

    "자동환자제외수":
        0,

    "자동특징선택":
        False,

    "CTA혈관분할확정":
        False,

    "CTA혈관폐색확정":
        False,

    "최종학습마스크승인":
        False,

    "최종학습특징승인":
        False,

    "실제CTP관측범위확정":
        False,

    "기술적조건충족":
        technical_ok,

    "STEP27_95자동실행":
        False,

    "종합판정": (
        "PASS_TECHNICAL_EXPLORATORY_REVIEW"
        if technical_ok
        else "FAIL_OR_REVIEW_REQUIRED"
    ),

    "결과폴더":
        str(OUT)
}

save_json(
    summary,
    "24_최종검증요약.json"
)

print("\n" + "=" * 90)
print("STEP 27-94 최종 결과")
print("=" * 90)

print(
    json.dumps(
        summary,
        ensure_ascii=False,
        indent=2
    )
)

print("\n[전체 뇌 후보의 특징별 AUROC / AP]")

print(
    voxel_summary_df.loc[
        voxel_summary_df["평가영역"]
        == "WHOLE_BRAIN_CANDIDATE",
        [
            "특징",
            "평가가능환자수",
            "환자평균AUROC",
            "환자평균AP",
            "환자평균AP기준선",
            "평균전체병변평가가능비율_pct"
        ]
    ].to_string(index=False)
)

print("\n[CTP 평가 불가 영역의 특징별 AUROC / AP]")

print(
    voxel_summary_df.loc[
        voxel_summary_df["평가영역"]
        == "CTP_UNEVALUABLE_WITHIN_BRAIN",
        [
            "특징",
            "평가가능환자수",
            "환자평균AUROC",
            "환자평균AP",
            "환자평균AP기준선"
        ]
    ].to_string(index=False)
)

print("\n결과 저장 폴더:", OUT)

print("\n주의사항:")
print("본 결과는 개발군 탐색적 특징 분석입니다.")
print("실제 병변 예측 모델의 성능이 아닙니다.")
print("CTA 조영 강도는 혈관 폐색 진단 결과가 아닙니다.")
print("정답 기반 평가 영역은 학습 특징으로 사용하지 않습니다.")
print("최종 모델 성능 및 과적합 여부는 이후 검증합니다.")
print("27-95는 자동 실행하지 않습니다.")

require(
    technical_ok,
    "27-94 기술적 필수조건 미충족"
)
