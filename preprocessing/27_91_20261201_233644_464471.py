
from pathlib import Path
from datetime import datetime

import gc
import json
import hashlib
import traceback
import re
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
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch


# =============================================================================
# 0. 기본 설정
# =============================================================================

STEP = "27-91"
CODE_VERSION = "27-91-v1"

BASE = Path(
    r"D:\Brain(Dataset)\Brain\ISLES24_outputs_v7"
    r"\atlas_batch\20261105_231601"
)

DATA = Path(r"D:\Brain(Dataset)\Brain")

SPLIT_DIR = BASE / (
    "27_25_exploratory_baseline_20261115_042915_671523"
)

SOURCE90C = BASE / (
    "27_90C_hdctbet_perfusion_reconstruction_"
    "20261201_211329_306776"
)

SOURCE90 = BASE / (
    "27_90_relative_perfusion_candidate_audit_"
    "20261130_184019_682392"
)

SOURCE89B = BASE / (
    "27_89B_4D_CTP_coverage_audit_"
    "20261129_212440_978559"
)

SOURCE_CODE90C = (
    BASE / "27_90C_실행코드"
    / "27_90C_20261201_211328_479845.py"
)

EXPECTED_CODE90C_SHA = (
    "487cfba6a066b67c9ad1dfb33b60df227"
    "1489b73f0147322da550556e9e3930c"
)

SPLIT_FILE = SPLIT_DIR / "27_25_patient_split.csv"
FOLD_FILE = SPLIT_DIR / "27_25_development_folds.csv"

SUMMARY90C = SOURCE90C / "26_최종검증요약.json"
CONFIG90C = SOURCE90C / "00_실행설정.json"
NIFTI_MANIFEST = SOURCE90C / "15_생성NIfTI_저장경로.csv"
INPUT_MANIFEST = SOURCE90C / "02_입력영상_경로검증.csv"
PRESERVATION90C = SOURCE90C / "18_입력자료_SHA256보존검증.csv"
QC_CONDITIONS90C = SOURCE90C / "24_최종필수조건검증.csv"

MAPS = ["CBF", "CBV", "MTT", "Tmax"]

DIRECTION = {
    "CBF": "LOW",
    "CBV": "LOW",
    "MTT": "HIGH",
    "Tmax": "HIGH"
}

LEVELS = {
    "BROAD": 0.25,
    "PRIMARY": 0.15,
    "STRICT": 0.10
}

POLICIES = [
    "NO_COVERAGE_RESTRICTION",
    "INTERSECTION",
    "DYNAMIC",
    "GEOMETRY"
]

VALIDITY_POLICIES = [
    "FINITE_ONLY",
    "FINITE_EXCLUDING_SPECIAL",
    "POSITIVE_EXCLUDING_SPECIAL"
]

PRIMARY_POLICY = "INTERSECTION"
PRIMARY_VALIDITY = "FINITE_EXCLUDING_SPECIAL"
PRIMARY_LEVEL = "PRIMARY"

MIN_REFERENCE_VOXELS = 1000
SPECIAL_VALUE = 65504.0

# 후보 기준을 병변 결과에 맞추어 최적화하지 않습니다.
# 각각 1개 이상, 2개 이상, 3개 이상, 4개 이상 지도에서
# 이상으로 분류되는 경우를 고정된 비교 기준으로 사용합니다.
COUNT_THRESHOLDS = [1, 2, 3, 4]

SCORE_THRESHOLDS = [0.25, 0.50, 0.75, 1.00]

PRIORITY_SUBJECTS = {
    "sub-stroke0001",
    "sub-stroke0005",
    "sub-stroke0027",
    "sub-stroke0037",
    "sub-stroke0045",
    "sub-stroke0049",
    "sub-stroke0052",
    "sub-stroke0079",
    "sub-stroke0091",
    "sub-stroke0094",
    "sub-stroke0097",
    "sub-stroke0113",
    "sub-stroke0183"
}

# 민감도 정책마다 전체 voxel AUROC를 계산하면
# 반복 정렬 비용이 커지므로 주 분석에서만 계산합니다.
RUN_PRIMARY_VOXEL_METRICS = True

# 모든 환자에 대하여 정량 분석을 수행하고,
# 우선 검토 환자 13명만 QC 이미지를 저장합니다.
SAVE_ALL_QC = False

# 고정된 기준으로 환자 단위 bootstrap을 수행합니다.
BOOTSTRAP_REPEATS = 2000
RANDOM_SEED = 2791

STAMP = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

OUT = BASE / (
    "27_91_reference_lesion_overlap_audit_" + STAMP
)

OUT.mkdir(parents=True, exist_ok=False)

QC_DIR = OUT / "lesion_overlap_QC"
QC_DIR.mkdir()

print("=" * 90)
print("STEP 27-91. REFERENCE LESION OVERLAP AUDIT")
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


def save_csv(rows, filename, columns=None):

    if isinstance(rows, pd.DataFrame):
        df = rows
    else:
        df = pd.DataFrame(rows, columns=columns)

    df.to_csv(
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


def sha256_file(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):

            h.update(block)

    return h.hexdigest()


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


def ratio(a, b):

    return float(a / b) if b else None


def pct(a, b):

    return float(100 * a / b) if b else None


def mean_or_none(values):

    x = np.asarray(
        [
            v for v in values
            if v is not None and np.isfinite(v)
        ],
        dtype=np.float64
    )

    return float(x.mean()) if x.size else None


def nvox(mask):

    return int(np.count_nonzero(mask))


def dice_from_counts(a, b, intersection):

    return ratio(
        2 * intersection,
        a + b
    )


def assert_unique(df, columns, message):

    require(
        not df.duplicated(columns).any(),
        message
    )


def finite_list(values):

    return [
        float(v) for v in values
        if v is not None and np.isfinite(v)
    ]


# =============================================================================
# 2. 기존 환자 분할 검증
# =============================================================================

print("\n[1] 기존 환자 분할 검증")

for path in [
    SPLIT_FILE,
    FOLD_FILE,
    SUMMARY90C,
    CONFIG90C,
    NIFTI_MANIFEST,
    INPUT_MANIFEST,
    PRESERVATION90C,
    QC_CONDITIONS90C,
    SOURCE_CODE90C
]:

    require(
        path.is_file(),
        f"필수 파일 없음: {path}"
    )

split_df = read_csv(SPLIT_FILE)
fold_df = read_csv(FOLD_FILE)

split_df["subject"] = (
    split_df["subject"].map(normalize_subject)
)

fold_df["subject"] = (
    fold_df["subject"].map(normalize_subject)
)

assert_unique(
    split_df,
    ["subject"],
    "환자 분할 중복"
)

assert_unique(
    fold_df,
    ["subject"],
    "Fold 환자 중복"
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

require(
    len(split_df) == 89
    and len(dev) == 71
    and len(holdout) == 18
    and not dev.intersection(holdout),
    "기존 환자 분할 불일치"
)

require(
    len(fold_df) == 71
    and set(fold_df["subject"]) == dev,
    "기존 개발군 Fold 불일치"
)

require(
    set(fold_df["validation_fold"]) == {1, 2, 3, 4, 5},
    "5-Fold 번호 불일치"
)

fold_sizes = (
    fold_df["validation_fold"]
    .value_counts()
    .sort_index()
    .tolist()
)

require(
    fold_sizes == [15, 14, 14, 14, 14],
    "기존 Fold 환자 수 불일치"
)

fold_map = (
    fold_df.set_index("subject")["validation_fold"]
    .to_dict()
)

print("개발군:", len(dev))
print("보관군:", len(holdout))

for fold in range(1, 6):

    n = int(
        (fold_df["validation_fold"] == fold).sum()
    )

    print(
        f"Fold {fold}: Train {71-n}, Validation {n}"
    )

save_csv(
    [
        {
            "환자": s,
            "validation_fold": int(fold_map[s]),
            "분석용도": "개발군 탐색적 비교 평가"
        }
        for s in sorted(dev)
    ],
    "01_개발군_분할검증.csv"
)


# =============================================================================
# 3. 실제 27-90C 결과 및 실행 코드 검증
# =============================================================================

print("\n[2] 27-90C 실제 결과 및 정책 검증")

summary90c = read_json(SUMMARY90C)
config90c = read_json(CONFIG90C)

source_sha = sha256_file(SOURCE_CODE90C)

require(
    source_sha == EXPECTED_CODE90C_SHA,
    "27-90C 실제 실행 코드 SHA256 불일치"
)

checks90c = {
    "STEP": summary90c.get("STEP") == "27-90C",

    "개발군71명":
        summary90c.get("개발군수") == 71,

    "보관군18명":
        summary90c.get("보관군수") == 18,

    "성공71명":
        summary90c.get("검사성공환자수") == 71,

    "오류0명":
        summary90c.get("검사오류환자수") == 0,

    "기술적조건":
        summary90c.get("기술적조건충족") is True,

    "NIfTI1278개":
        summary90c.get("생성NIfTI수") == 1278,

    "관측후보외점수0":
        summary90c.get("관측후보밖유한점수수") == 0,

    "평가불가점수0":
        summary90c.get("평가불가유한점수수") == 0,

    "보관군미접근":
        summary90c.get("보관군영상접근수") == 0,

    "기존자료보존":
        summary90c.get("입력자료변경없음") is True,

    "정답미사용":
        summary90c.get("최종병변정답사용") is False,

    "DWI미사용":
        summary90c.get("DWI영상사용") is False,

    "ADC미사용":
        summary90c.get("ADC영상사용") is False,

    "신규모델미학습":
        summary90c.get("신규모델학습") is False,

    "팀원모델미통합":
        summary90c.get("팀원모델통합") is False,

    "후속탐색검증준비":
        summary90c.get("STEP27_91탐색검증준비") is True,

    "주관측정책":
        config90c.get("주관측정책") == PRIMARY_POLICY,

    "주유효값정책":
        config90c.get("주유효값정책") == PRIMARY_VALIDITY,

    "분위수정책":
        config90c.get("분위수수준") == LEVELS,

    "관류방향":
        config90c.get("이상방향") == DIRECTION,

    "최소참조voxel":
        config90c.get("최소참조voxel수")
        == MIN_REFERENCE_VOXELS
}

for name, passed in checks90c.items():

    print(
        "PASS:" if passed else "FAIL:",
        name
    )

save_csv(
    [
        {
            "검증항목": k,
            "통과": v
        }
        for k, v in checks90c.items()
    ],
    "02_이전단계_검증.csv"
)

require(
    all(checks90c.values()),
    "27-90C 연계 조건 미충족"
)

previous_conditions = read_csv(QC_CONDITIONS90C)

require(
    len(previous_conditions) == 17
    and previous_conditions["통과"]
    .astype(str).str.lower().eq("true").all(),
    "27-90C 필수조건 기록 불일치"
)


# =============================================================================
# 4. 저장 영상 경로 및 원본 SHA256 기록 구성
# =============================================================================

print("\n[3] 영상 manifest 및 접근 제한 검증")

input_df = read_csv(INPUT_MANIFEST)
nifti_df = read_csv(NIFTI_MANIFEST)
preservation_df = read_csv(PRESERVATION90C)

input_df["환자"] = (
    input_df["환자"].map(normalize_subject)
)

nifti_df["환자"] = (
    nifti_df["환자"].map(normalize_subject)
)

require(
    set(input_df["환자"]) == dev
    and set(nifti_df["환자"]) == dev,
    "27-90C 영상 환자 구성 불일치"
)

assert_unique(
    input_df,
    ["환자", "역할"],
    "입력 manifest 중복"
)

assert_unique(
    nifti_df,
    ["환자", "역할"],
    "결과 manifest 중복"
)

require(
    len(input_df) == 852
    and len(nifti_df) == 1278,
    "27-90C manifest 행 수 불일치"
)

require(
    nifti_df["저장값재현"]
    .astype(str).str.lower().eq("true").all(),
    "27-90C NIfTI 저장 검증 기록 불일치"
)

input_index = input_df.set_index(["환자", "역할"])
nifti_index = nifti_df.set_index(["환자", "역할"])

preservation_df = preservation_df.loc[
    preservation_df["환자"].notna()
].copy()

preservation_df["환자"] = (
    preservation_df["환자"].map(normalize_subject)
)

assert_unique(
    preservation_df,
    ["환자", "역할"],
    "기존 입력 SHA 기록 중복"
)

preservation_index = preservation_df.set_index(
    ["환자", "역할"]
)

require(
    preservation_df["변경없음"]
    .astype(str).str.lower().eq("true").all(),
    "이전 단계 입력 자료 변경 기록 존재"
)

ACCESS_LOG = []
INPUT_HASHES = {}
REFERENCE_MANIFEST = []
GRID_ROWS = []

ALLOWED_INPUT_ROLES = {
    "NCCT",
    "OLD250",
    "ATLAS",
    "Brainnetome",
    "CBF",
    "CBV",
    "MTT",
    "Tmax",
    "GEOMETRY",
    "DYNAMIC",
    "INTERSECTION",
    "HDCTBET"
}

ALLOWED_OUTPUT_ROLES = {
    "brain_domain_hdctbet",
    "ctp_geometry_within_brain",
    "ctp_dynamic_within_brain",
    "ctp_intersection_within_brain",
    "perfusion_unknown",
    "outside_observation_candidate",
    "invalid_inside_observation",
    "valid_map_count_PRIMARY",
    "abnormal_map_count_PRIMARY",
    "relative_abnormality_score_PRIMARY"
}

ALLOWED_OUTPUT_ROLES |= {
    f"{k}_valid_PRIMARY" for k in MAPS
}

ALLOWED_OUTPUT_ROLES |= {
    f"{k}_relative_abnormal_PRIMARY" for k in MAPS
}


def reference_path(subject):

    return (
        DATA
        / "train"
        / "derivatives"
        / subject
        / "ses-02"
        / f"{subject}_ses-02_space-ncct_lesion-msk.nii.gz"
    ).resolve()


def validate_path(path, subject, role, source):

    require(
        subject in dev and subject not in holdout,
        f"허용되지 않은 환자: {subject}"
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
        f"환자 ID 경로 불일치: {p}"
    )

    require(
        p.is_file()
        and p.name.lower().endswith(".nii.gz"),
        f"허용된 NIfTI 파일 없음: {p}"
    )

    if source == "REFERENCE":

        require(
            role == "FINAL_LESION"
            and p == reference_path(subject),
            f"허용되지 않은 정답 경로: {p}"
        )

    else:

        require(
            not any(
                word in str(p).lower()
                for word in [
                    "ses-02",
                    "dwi",
                    "adc",
                    "lesion",
                    "infarct"
                ]
            ),
            f"평가 정답의 특징 경로 접근 금지: {p}"
        )

        if source == "90C_INPUT":

            require(
                role in ALLOWED_INPUT_ROLES,
                f"허용되지 않은 입력 역할: {role}"
            )

            expected = Path(
                input_index.loc[
                    (subject, role), "경로"
                ]
            ).resolve()

            require(
                p == expected,
                "기존 입력 manifest 경로 불일치"
            )

        elif source == "90C_OUTPUT":

            require(
                role in ALLOWED_OUTPUT_ROLES
                and SOURCE90C.resolve() in p.parents,
                "27-90C 결과 경로 불일치"
            )

            expected = Path(
                nifti_index.loc[
                    (subject, role), "경로"
                ]
            ).resolve()

            require(
                p == expected,
                "27-90C 출력 manifest 경로 불일치"
            )

        else:

            raise RuntimeError(
                f"허용되지 않은 출처: {source}"
            )

    return p


def input_path(subject, role):

    return validate_path(
        input_index.loc[(subject, role), "경로"],
        subject,
        role,
        "90C_INPUT"
    )


def output_path(subject, role):

    return validate_path(
        nifti_index.loc[(subject, role), "경로"],
        subject,
        role,
        "90C_OUTPUT"
    )


for subject in sorted(dev):

    current_input_roles = set(
        input_df.loc[
            input_df["환자"] == subject,
            "역할"
        ]
    )

    current_output_roles = set(
        nifti_df.loc[
            nifti_df["환자"] == subject,
            "역할"
        ]
    )

    require(
        current_input_roles == ALLOWED_INPUT_ROLES,
        f"{subject}: 입력 역할 구성 불일치"
    )

    require(
        current_output_roles == ALLOWED_OUTPUT_ROLES,
        f"{subject}: 저장 결과 역할 구성 불일치"
    )

    for role in sorted(ALLOWED_INPUT_ROLES):

        input_path(subject, role)

    for role in sorted(ALLOWED_OUTPUT_ROLES):

        output_path(subject, role)

    # 정답 경로는 개발군의 지정된 파일만 확인합니다.
    p = validate_path(
        reference_path(subject),
        subject,
        "FINAL_LESION",
        "REFERENCE"
    )

    REFERENCE_MANIFEST.append({
        "환자": subject,
        "역할": "FINAL_LESION",
        "경로": str(p),
        "용도": "평가 정답 전용"
    })

save_csv(
    REFERENCE_MANIFEST,
    "03_최종병변정답_경로검증.csv"
)

print("개발군 정답 파일 경로:", len(REFERENCE_MANIFEST))
print("보관군 정답 및 영상 접근 금지: PASS")


# =============================================================================
# 5. NIfTI 로딩 및 입력 자료 무결성 검증
# =============================================================================

def load_image(
    path,
    subject,
    role,
    source,
    ref=None
):

    p = validate_path(
        path,
        subject,
        role,
        source
    )

    key = (subject, role, source)

    current_sha = sha256_file(p)

    if source == "90C_INPUT":

        expected_sha = str(
            preservation_index.loc[
                (subject, role),
                "기존SHA256"
            ]
        ).lower()

        require(
            current_sha == expected_sha,
            f"{subject} {role}: 이전 입력 SHA 불일치"
        )

    elif source == "90C_OUTPUT":

        expected_sha = str(
            nifti_index.loc[
                (subject, role),
                "SHA256"
            ]
        ).lower()

        require(
            current_sha == expected_sha,
            f"{subject} {role}: 저장 결과 SHA 불일치"
        )

    if key in INPUT_HASHES:

        require(
            INPUT_HASHES[key]["SHA256"] == current_sha,
            "반복 로딩 중 입력 변경 감지"
        )

    INPUT_HASHES[key] = {
        "경로": str(p),
        "SHA256": current_sha
    }

    ACCESS_LOG.append({
        "환자": subject,
        "역할": role,
        "출처": source,
        "경로": str(p),
        "접근종류": "SHA256_AND_NIFTI_READ",
        "정답평가전용": source == "REFERENCE"
    })

    img = nib.load(str(p))

    require(
        len(img.shape) == 3,
        f"{subject} {role}: 3D 영상 아님"
    )

    require(
        np.isfinite(img.affine).all(),
        f"{subject} {role}: affine 오류"
    )

    require(
        img.header.get_xyzt_units()[0] == "mm",
        f"{subject} {role}: 공간 단위 불일치"
    )

    shape_ok = (
        True if ref is None
        else img.shape == ref.shape
    )

    affine_ok = (
        True if ref is None
        else bool(
            np.allclose(
                img.affine,
                ref.affine,
                atol=1e-4,
                rtol=0
            )
        )
    )

    require(
        shape_ok and affine_ok,
        f"{subject} {role}: NCCT 격자 불일치"
    )

    GRID_ROWS.append({
        "환자": subject,
        "역할": role,
        "출처": source,
        "shape": str(img.shape),
        "orientation": "".join(
            nib.aff2axcodes(img.affine)
        ),
        "shape일치": shape_ok,
        "affine일치": affine_ok,
        "qform_code": int(img.header["qform_code"]),
        "sform_code": int(img.header["sform_code"])
    })

    arr = img.get_fdata(
        dtype=np.float32,
        caching="unchanged"
    )

    return img, arr


def load_input(subject, role, ref=None):

    return load_image(
        input_path(subject, role),
        subject,
        role,
        "90C_INPUT",
        ref
    )


def load_output(subject, role, ref):

    return load_image(
        output_path(subject, role),
        subject,
        role,
        "90C_OUTPUT",
        ref
    )


def binary_array(arr, name):

    require(
        np.isfinite(arr).all()
        and np.isin(arr, [0, 1]).all(),
        f"{name}: 비이진 마스크"
    )

    return arr > 0


def load_input_binary(subject, role, ref):

    _, arr = load_input(subject, role, ref)

    return binary_array(arr, role)


def load_output_binary(subject, role, ref):

    _, arr = load_output(subject, role, ref)

    return binary_array(arr, role)


def load_count(subject, role, ref):

    _, arr = load_output(subject, role, ref)

    require(
        np.isfinite(arr).all()
        and np.isin(arr, [0, 1, 2, 3, 4]).all(),
        f"{role}: 지도 개수 범위 오류"
    )

    return arr.astype(np.uint8)


def load_reference(subject, ref):

    _, arr = load_image(
        reference_path(subject),
        subject,
        "FINAL_LESION",
        "REFERENCE",
        ref
    )

    return binary_array(
        arr,
        "FINAL_LESION"
    )


# =============================================================================
# 6. 27-90C와 동일한 상대 관류 계산
# =============================================================================

def special_mask(arr):

    return (
        (arr == SPECIAL_VALUE)
        | (arr == -SPECIAL_VALUE)
    )


def validity_mask(arr, domain, policy):

    valid = domain & np.isfinite(arr)

    if policy in [
        "FINITE_EXCLUDING_SPECIAL",
        "POSITIVE_EXCLUDING_SPECIAL"
    ]:

        valid &= ~special_mask(arr)

    if policy == "POSITIVE_EXCLUDING_SPECIAL":

        valid &= arr > 0

    return valid


def relative_abnormality(
    arr,
    valid,
    map_name,
    fraction
):

    abnormal = np.zeros(
        arr.shape,
        dtype=bool
    )

    if nvox(valid) < MIN_REFERENCE_VOXELS:

        return (
            abnormal,
            None,
            "INSUFFICIENT_REFERENCE"
        )

    values = arr[valid]

    lo, hi = np.percentile(values, [1, 99])

    if not np.isfinite([lo, hi]).all():

        return (
            abnormal,
            None,
            "INVALID_REFERENCE"
        )

    if hi <= lo:

        return (
            abnormal,
            None,
            "CONSTANT_REFERENCE"
        )

    q = (
        fraction * 100
        if DIRECTION[map_name] == "LOW"
        else (1 - fraction) * 100
    )

    threshold = float(
        np.percentile(values, q)
    )

    if DIRECTION[map_name] == "LOW":

        abnormal = valid & (arr < threshold)

    else:

        abnormal = valid & (arr > threshold)

    return abnormal, threshold, "EVALUABLE"


def score_from_counts(valid_count, abnormal_count):

    require(
        not (abnormal_count > valid_count).any(),
        "이상 지도 수가 유효 지도 수를 초과"
    )

    score = np.full(
        valid_count.shape,
        np.nan,
        dtype=np.float32
    )

    np.divide(
        abnormal_count,
        valid_count,
        out=score,
        where=valid_count > 0
    )

    require(
        not np.isfinite(
            score[valid_count == 0]
        ).any(),
        "분모 0 위치에 유한 점수 생성"
    )

    require(
        np.isfinite(
            score[valid_count > 0]
        ).all(),
        "유효 위치의 점수 오류"
    )

    return score


def build_candidate(
    perfusion,
    domain,
    fraction,
    validity_policy,
    keep_map_masks=False
):

    vc = np.zeros(
        domain.shape,
        dtype=np.uint8
    )

    ac = np.zeros(
        domain.shape,
        dtype=np.uint8
    )

    map_masks = {}
    thresholds = {}

    for k in MAPS:

        arr = perfusion[k]

        valid = validity_mask(
            arr,
            domain,
            validity_policy
        )

        ab, threshold, status = (
            relative_abnormality(
                arr,
                valid,
                k,
                fraction
            )
        )

        if status != "EVALUABLE":

            valid = np.zeros(
                domain.shape,
                dtype=bool
            )

        require(
            not (ab & ~valid).any(),
            f"{k}: 유효 영역 외부 이상 후보"
        )

        vc += valid.astype(np.uint8)
        ac += ab.astype(np.uint8)

        thresholds[k] = {
            "threshold": threshold,
            "status": status
        }

        if keep_map_masks:

            map_masks[k] = {
                "valid": valid,
                "abnormal": ab
            }

    score = score_from_counts(vc, ac)

    require(
        not (
            np.isfinite(score) & ~domain
        ).any(),
        "관측 후보 외부 점수 생성"
    )

    return vc, ac, score, map_masks, thresholds


# =============================================================================
# 7. 병변 중첩 평가 지표
# =============================================================================

def overlap_metrics(
    candidate,
    lesion,
    evaluable,
    voxel_ml
):

    require(
        not (candidate & ~evaluable).any(),
        "평가 가능 영역 외부의 후보 검출"
    )

    total_lesion = nvox(lesion)

    lesion_evaluable = lesion & evaluable

    lesion_eval_n = nvox(lesion_evaluable)

    candidate_n = nvox(candidate)

    tp = nvox(candidate & lesion_evaluable)

    fp = candidate_n - tp

    fn = lesion_eval_n - tp

    tn = (
        nvox(evaluable)
        - tp - fp - fn
    )

    require(
        min(tp, fp, fn, tn) >= 0,
        "혼동행렬 계산 오류"
    )

    return {
        "전체정답병변voxel수": total_lesion,
        "평가가능병변voxel수": lesion_eval_n,
        "평가가능voxel수": nvox(evaluable),
        "이상후보voxel수": candidate_n,
        "중첩voxel수": tp,

        "전체정답병변부피_mL":
            total_lesion * voxel_ml,

        "평가가능병변부피_mL":
            lesion_eval_n * voxel_ml,

        "이상후보부피_mL":
            candidate_n * voxel_ml,

        "중첩부피_mL":
            tp * voxel_ml,

        "전체병변중평가가능비율_pct":
            pct(lesion_eval_n, total_lesion),

        # 전체 병변을 분모로 한 중첩률
        "전체병변포착률_pct":
            pct(tp, total_lesion),

        # 평가 가능한 정답 병변만 분모로 한 recall
        "평가가능병변Recall":
            ratio(tp, tp + fn),

        "Precision":
            ratio(tp, tp + fp),

        "Specificity":
            ratio(tn, tn + fp),

        "Dice_평가가능영역":
            dice_from_counts(
                candidate_n,
                lesion_eval_n,
                tp
            ),

        # 관측되지 않은 정답 병변도 분모에 포함하는
        # 탐색적 공간 포착 지표
        "Dice_전체정답기준":
            dice_from_counts(
                candidate_n,
                total_lesion,
                tp
            ),

        "Jaccard_평가가능영역":
            ratio(tp, tp + fp + fn),

        "FP부피_mL":
            fp * voxel_ml,

        "FN부피_mL":
            fn * voxel_ml,

        "평가불가병변부피_mL":
            (total_lesion - lesion_eval_n)
            * voxel_ml,

        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn
    }


def domain_overlap(
    domain,
    lesion,
    voxel_ml
):

    lesion_n = nvox(lesion)

    included_n = nvox(domain & lesion)

    return {
        "영역voxel수": nvox(domain),

        "영역부피_mL":
            nvox(domain) * voxel_ml,

        "전체병변voxel수": lesion_n,

        "포함병변voxel수": included_n,

        "포함병변부피_mL":
            included_n * voxel_ml,

        "누락병변부피_mL":
            (lesion_n - included_n) * voxel_ml,

        "전체병변포함률_pct":
            pct(included_n, lesion_n)
    }


def distribution_stats(x):

    x = np.asarray(x)

    if x.size == 0:

        return {
            "n": 0,
            "mean": None,
            "median": None,
            "p10": None,
            "p90": None
        }

    return {
        "n": int(x.size),
        "mean": float(x.mean()),
        "median": float(np.median(x)),
        "p10": float(np.percentile(x, 10)),
        "p90": float(np.percentile(x, 90))
    }


# 통합 점수는 0~4개의 지도 개수 비율로 구성되므로
# 가능한 점수별 개수를 집계하여 정확한 AUROC/AP를 계산합니다.
# 수백만 voxel의 반복 정렬을 피하기 위한 구현입니다.

def discrete_rank_metrics(score, lesion, evaluable):

    x = score[evaluable]

    y = lesion[evaluable]

    require(
        np.isfinite(x).all(),
        "순위 평가 입력에 비유한 점수"
    )

    pos = int(y.sum())

    neg = int(y.size - pos)

    result = {
        "평가voxel수": int(y.size),
        "양성voxel수": pos,
        "음성voxel수": neg,
        "양성비율_AP기준선": ratio(pos, y.size),
        "AUROC": None,
        "AP": None,
        "AP기준선대비배수": None,
        "평가상태": "UNDEFINED"
    }

    if not pos or not neg:

        return result

    levels, inverse = np.unique(
        x,
        return_inverse=True
    )

    positive = np.bincount(
        inverse[y],
        minlength=len(levels)
    ).astype(np.float64)

    negative = np.bincount(
        inverse[~y],
        minlength=len(levels)
    ).astype(np.float64)

    lower_negative = (
        np.cumsum(negative) - negative
    )

    auc = np.sum(
        positive
        * (lower_negative + 0.5 * negative)
    ) / (pos * neg)

    cum_positive = np.cumsum(positive[::-1])

    cum_total = np.cumsum(
        (positive + negative)[::-1]
    )

    precision = (
        cum_positive / cum_total
    )

    recall_increment = positive[::-1] / pos

    ap = float(
        np.sum(
            precision * recall_increment
        )
    )

    baseline = pos / y.size

    result.update({
        "AUROC": float(auc),
        "AP": ap,
        "AP기준선대비배수":
            float(ap / baseline),

        "평가상태": "EVALUABLE"
    })

    return result


# =============================================================================
# 8. 합성 데이터 검증
# =============================================================================

print("\n[4] 합성 데이터 기반 분석 검증")

synthetic_rows = []

test_lesion = np.array(
    [1, 1, 1, 0, 0, 0],
    dtype=bool
)

test_eval = np.array(
    [1, 1, 0, 1, 1, 0],
    dtype=bool
)

test_candidate = np.array(
    [1, 0, 0, 1, 0, 0],
    dtype=bool
)

test_result = overlap_metrics(
    test_candidate,
    test_lesion,
    test_eval,
    0.001
)

synthetic_rows.append({
    "검증": "전체병변과평가가능병변분모분리",
    "통과": bool(
        np.isclose(
            test_result["전체병변포착률_pct"],
            100 / 3
        )
        and np.isclose(
            test_result["평가가능병변Recall"],
            0.5
        )
    )
})

synthetic_rows.append({
    "검증": "TP_FP_FN_TN검증",
    "통과": (
        test_result["TP"] == 1
        and test_result["FP"] == 1
        and test_result["FN"] == 1
        and test_result["TN"] == 1
    )
})

v = np.array([0, 4, 4, 1], dtype=np.uint8)
a = np.array([0, 0, 2, 1], dtype=np.uint8)

s = score_from_counts(v, a)

synthetic_rows.append({
    "검증": "Unknown_NaN유지",
    "통과": bool(
        np.allclose(
            s,
            [np.nan, 0, 0.5, 1],
            equal_nan=True
        )
    )
})

test_score = np.array(
    [0, 0.25, 0.5, 0.5, 0.75, 1],
    dtype=np.float32
)

test_label = np.array(
    [0, 0, 1, 0, 1, 1],
    dtype=bool
)

test_rank = discrete_rank_metrics(
    test_score,
    test_label,
    np.ones(6, dtype=bool)
)

synthetic_rows.append({
    "검증": "AUROC_AP_sklearn동등성",
    "통과": bool(
        np.isclose(
            test_rank["AUROC"],
            roc_auc_score(test_label, test_score)
        )
        and np.isclose(
            test_rank["AP"],
            average_precision_score(
                test_label,
                test_score
            )
        )
    )
})

empty = np.zeros(6, dtype=bool)

empty_result = overlap_metrics(
    empty,
    empty,
    np.ones(6, dtype=bool),
    0.001
)

synthetic_rows.append({
    "검증": "빈병변분모0결측유지",
    "통과": (
        empty_result["전체병변포착률_pct"] is None
        and empty_result["평가가능병변Recall"] is None
    )
})

test_rank_empty = discrete_rank_metrics(
    test_score,
    empty,
    np.ones(6, dtype=bool)
)

synthetic_rows.append({
    "검증": "단일클래스AUROC_AP결측유지",
    "통과": (
        test_rank_empty["AUROC"] is None
        and test_rank_empty["AP"] is None
    )
})

synthetic_ok = all(
    r["통과"] for r in synthetic_rows
)

save_csv(
    synthetic_rows,
    "04_합성데이터_검증.csv"
)

require(
    synthetic_ok,
    "합성 데이터 분석 검증 실패"
)

print("합성 데이터 검증: PASS")


# =============================================================================
# 9. 병변 연결성분 분석
# =============================================================================

def lesion_size_group(volume_ml):

    if volume_ml <= 1.0:

        return "LE_1ML"

    elif volume_ml <= 5.0:

        return "GT_1_LE_5ML"

    else:

        return "GT_5ML"


def component_analysis(
    subject,
    lesion,
    brain,
    old,
    geometry,
    dynamic,
    observation,
    valid_count,
    abnormal_count,
    score,
    voxel_ml
):

    # 27-89 단계와 동일한 3D 26-connectivity
    structure = np.ones(
        (3, 3, 3),
        dtype=bool
    )

    labels, count = ndi.label(
        lesion,
        structure=structure
    )

    sizes = np.bincount(
        labels.reshape(-1)
    )

    boxes = ndi.find_objects(labels)

    evaluable = valid_count > 0

    rows = []

    for component_id in range(1, count + 1):

        box = boxes[component_id - 1]

        local = (
            labels[box] == component_id
        )

        size = int(sizes[component_id])

        volume_ml = size * voxel_ml

        old_n = nvox(local & old[box])

        brain_n = nvox(local & brain[box])

        geo_n = nvox(
            local & geometry[box]
        )

        dyn_n = nvox(
            local & dynamic[box]
        )

        obs_n = nvox(
            local & observation[box]
        )

        ev_n = nvox(
            local & evaluable[box]
        )

        complete_n = nvox(
            local & (valid_count[box] == 4)
        )

        positive_n = nvox(
            local & (abnormal_count[box] >= 1)
        )

        double_n = nvox(
            local & (abnormal_count[box] >= 2)
        )

        local_scores = score[box][
            local & evaluable[box]
        ]

        row = {
            "환자": subject,
            "validation_fold": int(fold_map[subject]),
            "연결성분ID": component_id,
            "병변voxel수": size,
            "병변부피_mL": volume_ml,
            "크기구간": lesion_size_group(volume_ml),

            "기존250포함voxel수": old_n,
            "HDCTBET포함voxel수": brain_n,

            "기존250포함률_pct": pct(old_n, size),
            "HDCTBET포함률_pct": pct(brain_n, size),

            "Geometry포함률_pct": pct(geo_n, size),
            "Dynamic포함률_pct": pct(dyn_n, size),

            "관측교집합포함률_pct":
                pct(obs_n, size),

            "평가가능포함률_pct":
                pct(ev_n, size),

            "4지도평가가능포함률_pct":
                pct(complete_n, size),

            "평가가능voxel수": ev_n,

            "이상1개이상중첩voxel수": positive_n,

            "이상2개이상중첩voxel수": double_n,

            "이상1개이상포착률_pct":
                pct(positive_n, size),

            "이상2개이상포착률_pct":
                pct(double_n, size),

            "평가가능중이상1개이상포착률_pct":
                pct(positive_n, ev_n),

            "후보와1voxel이상중첩":
                positive_n > 0,

            "후보와병변20pct이상중첩":
                positive_n / size >= 0.20,

            "후보와병변50pct이상중첩":
                positive_n / size >= 0.50,

            "완전평가불가":
                ev_n == 0,

            "HDCTBET완전누락":
                brain_n == 0,

            "평가가능병변평균점수":
                float(local_scores.mean())
                if local_scores.size else None,

            "평가가능병변최대점수":
                float(local_scores.max())
                if local_scores.size else None
        }

        rows.append(row)

    require(
        sum(r["병변voxel수"] for r in rows)
        == nvox(lesion),
        "병변 연결성분 총 voxel 수 불일치"
    )

    del labels

    return rows


# =============================================================================
# 10. ROI별 실제 병변 중첩
# =============================================================================

def roi_analysis(
    subject,
    atlas_name,
    labels,
    lesion,
    brain,
    observation,
    evaluable,
    candidate,
    score,
    voxel_ml
):

    require(
        np.isfinite(labels).all()
        and (labels >= 0).all()
        and np.array_equal(labels, np.rint(labels)),
        f"{atlas_name}: Atlas 라벨 오류"
    )

    label = labels.astype(
        np.int32
    ).reshape(-1)

    max_label = int(label.max())

    require(
        max_label <= 10000,
        "Atlas 라벨 범위 오류"
    )

    def counts(mask):

        return np.bincount(
            label[mask.reshape(-1)],
            minlength=max_label + 1
        )

    total = np.bincount(
        label,
        minlength=max_label + 1
    )

    lesion_count = counts(lesion)

    brain_count = counts(brain)

    obs_count = counts(observation)

    ev_count = counts(evaluable)

    lesion_brain = counts(lesion & brain)

    lesion_obs = counts(lesion & observation)

    lesion_ev = counts(lesion & evaluable)

    cand_count = counts(candidate)

    overlap = counts(candidate & lesion)

    flat_score = score.reshape(-1)

    finite = np.isfinite(flat_score)

    score_sum = np.bincount(
        label[finite],
        weights=flat_score[finite],
        minlength=max_label + 1
    )

    rows = []

    for roi in np.flatnonzero(total):

        roi = int(roi)

        if roi == 0:
            continue

        n = int(total[roi])

        l = int(lesion_count[roi])

        e = int(ev_count[roi])

        le = int(lesion_ev[roi])

        c = int(cand_count[roi])

        tp = int(overlap[roi])

        rows.append({
            "환자": subject,
            "validation_fold": int(fold_map[subject]),
            "Atlas종류": atlas_name,
            "ROI라벨": roi,

            "전체ROIvoxel수": n,

            "전체ROI부피_mL":
                n * voxel_ml,

            "정답병변voxel수": l,

            "정답병변부피_mL":
                l * voxel_ml,

            "최종경색ROI비율":
                ratio(l, n),

            "뇌마스크포함voxel수":
                int(brain_count[roi]),

            "관측후보voxel수":
                int(obs_count[roi]),

            "평가가능voxel수": e,

            "전체ROI중평가가능비율_pct":
                pct(e, n),

            "뇌마스크내병변voxel수":
                int(lesion_brain[roi]),

            "관측후보내병변voxel수":
                int(lesion_obs[roi]),

            "평가가능병변voxel수": le,

            "평가불가병변voxel수":
                l - le,

            "관류이상후보voxel수": c,

            "실제병변중첩voxel수": tp,

            "전체병변포착률_pct":
                pct(tp, l),

            "평가가능병변Recall":
                ratio(tp, le),

            "Precision":
                ratio(tp, c),

            "평가가능영역평균이상점수":
                ratio(float(score_sum[roi]), e),

            "평가가능영역이상후보비율":
                ratio(c, e),

            "ROI완전평가불가": e == 0,

            "병변포함ROI": l > 0,

            "정답사용용도":
                "탐색적 평가 전용"
        })

    return rows


# =============================================================================
# 11. 시각적 QC
# =============================================================================

def canonical_view(arr, img):

    current = nib.orientations.io_orientation(
        img.affine
    )

    target = nib.orientations.axcodes2ornt(
        ("R", "A", "S")
    )

    transform = nib.orientations.ornt_transform(
        current,
        target
    )

    return nib.orientations.apply_orientation(
        arr,
        transform
    )


def slice_2d(arr, axis, idx):

    return np.take(
        arr,
        idx,
        axis=axis
    ).T


def draw_contour(
    ax,
    mask,
    color,
    linewidth=0.9
):

    if mask.any() and not mask.all():

        ax.contour(
            mask.astype(np.uint8),
            levels=[0.5],
            colors=[color],
            linewidths=linewidth,
            origin="lower"
        )


def choose_qc_slices(brain, lesion, axis):

    other = tuple(
        i for i in range(3)
        if i != axis
    )

    brain_counts = brain.sum(axis=other)

    lesion_counts = lesion.sum(axis=other)

    active = np.flatnonzero(
        brain_counts >= max(
            1,
            brain_counts.max() * 0.05
        )
    )

    indices = set(
        int(round(x))
        for x in np.quantile(
            active,
            [0.15, 0.50, 0.85]
        )
    )

    # 정답 기반 단면 선택은 QC 표시 전용이며
    # 전처리와 후보 계산에는 영향을 주지 않습니다.
    if lesion_counts.max() > 0:

        indices.add(
            int(np.argmax(lesion_counts))
        )

        lesion_active = np.flatnonzero(
            lesion_counts > 0
        )

        indices.add(
            int(lesion_active[0])
        )

        indices.add(
            int(lesion_active[-1])
        )

    return sorted(indices)


def save_qc(
    subject,
    ref,
    ct,
    old,
    brain,
    observation,
    lesion,
    evaluable,
    score,
    candidate
):

    arrays = {
        "ct": ct,
        "old": old,
        "brain": brain,
        "observation": observation,
        "lesion": lesion,
        "evaluable": evaluable,
        "score": score,
        "candidate": candidate
    }

    a = {
        k: canonical_view(v, ref)
        for k, v in arrays.items()
    }

    spacing = nib.affines.voxel_sizes(
        nib.as_closest_canonical(ref).affine
    )

    heat_cmap = plt.get_cmap("inferno").copy()
    heat_cmap.set_bad((0, 0, 0, 0))

    overlap_cmap = ListedColormap(
        ["#ff4545", "#f5c542", "#27d17c"]
    )

    overlap_cmap.set_bad((0, 0, 0, 0))

    qc_rows = []

    for axis, axis_name in [
        (0, "Sagittal"),
        (1, "Coronal"),
        (2, "Axial")
    ]:

        indices = choose_qc_slices(
            a["brain"],
            a["lesion"],
            axis
        )

        remaining = [
            i for i in range(3)
            if i != axis
        ]

        aspect = (
            spacing[remaining[1]]
            / spacing[remaining[0]]
        )

        fig, axes = plt.subplots(
            len(indices),
            7,
            figsize=(19, 2.8 * len(indices)),
            squeeze=False
        )

        titles = [
            "NCCT",
            "Original 250",
            "HD-CTBET",
            "CTP observation",
            "Relative abnormality",
            "Final reference lesion",
            "Spatial overlap"
        ]

        for j, title in enumerate(titles):

            axes[0, j].set_title(
                title,
                fontsize=10
            )

        for i, idx in enumerate(indices):

            sl = {
                k: slice_2d(v, axis, idx)
                for k, v in a.items()
            }

            for ax in axes[i]:

                ax.imshow(
                    sl["ct"],
                    cmap="gray",
                    vmin=0,
                    vmax=100,
                    aspect=aspect,
                    origin="lower",
                    interpolation="nearest"
                )

                ax.axis("off")

            draw_contour(
                axes[i, 1],
                sl["old"],
                "lime"
            )

            draw_contour(
                axes[i, 2],
                sl["brain"],
                "lime"
            )

            draw_contour(
                axes[i, 3],
                sl["observation"],
                "cyan"
            )

            heat = np.ma.masked_where(
                ~np.isfinite(sl["score"])
                | (sl["score"] <= 0),
                sl["score"]
            )

            visible_heat = (
                ~np.ma.getmaskarray(heat)
            )

            require(
                not (
                    visible_heat
                    & ~sl["evaluable"]
                ).any(),
                "QC 평가불가 영역에 이상점수 표시"
            )

            axes[i, 4].imshow(
                heat,
                cmap=heat_cmap,
                vmin=0,
                vmax=1,
                alpha=0.7,
                aspect=aspect,
                origin="lower",
                interpolation="nearest"
            )

            draw_contour(
                axes[i, 5],
                sl["lesion"],
                "red",
                linewidth=1.3
            )

            # 1: 정답 병변만 존재
            # 2: 관류 이상 후보만 존재
            # 3: 중첩 영역

            overlap = np.zeros(
                sl["lesion"].shape,
                dtype=np.uint8
            )

            overlap[
                sl["lesion"] & ~sl["candidate"]
            ] = 1

            overlap[
                sl["candidate"] & ~sl["lesion"]
            ] = 2

            overlap[
                sl["candidate"] & sl["lesion"]
            ] = 3

            # 평가 불가 병변은 별도 청색 외곽선으로 구분
            unknown_lesion = (
                sl["lesion"] & ~sl["evaluable"]
            )

            overlap[unknown_lesion] = 0

            axes[i, 6].imshow(
                np.ma.masked_equal(overlap, 0),
                cmap=overlap_cmap,
                vmin=1,
                vmax=3,
                alpha=0.65,
                origin="lower",
                aspect=aspect,
                interpolation="nearest"
            )

            draw_contour(
                axes[i, 6],
                unknown_lesion,
                "#4da6ff",
                linewidth=1.3
            )

            axes[i, 0].text(
                0.02,
                0.02,
                f"Slice {idx}",
                transform=axes[i, 0].transAxes,
                color="white",
                fontsize=8
            )

            qc_rows.append({
                "환자": subject,
                "방향": axis_name,
                "단면": idx,
                "정답병변voxel수": nvox(sl["lesion"]),
                "평가불가병변voxel수": nvox(
                    unknown_lesion
                ),
                "관측외부heatvoxel수": nvox(
                    visible_heat & ~sl["observation"]
                ),
                "평가불가heatvoxel수": nvox(
                    visible_heat & ~sl["evaluable"]
                )
            })

        fig.suptitle(
            f"{subject} | {axis_name} | RAS+\n"
            "Exploratory relative perfusion vs final lesion "
            "- not a prediction model",
            fontsize=13
        )

        fig.legend(
            handles=[
                Patch(
                    color="#ff4545",
                    label="Reference only (evaluable)"
                ),
                Patch(
                    color="#f5c542",
                    label="Candidate only"
                ),
                Patch(
                    color="#27d17c",
                    label="Overlap"
                ),
                Patch(
                    color="#4da6ff",
                    label="Unevaluable reference lesion"
                )
            ],
            loc="lower center",
            ncol=2,
            fontsize=9
        )

        fig.tight_layout(
            rect=[0, 0.06, 1, 0.94]
        )

        fig.savefig(
            QC_DIR / (
                f"{subject}_{axis_name}"
                "_lesion_overlap_QC.png"
            ),
            dpi=130,
            bbox_inches="tight"
        )

        plt.close(fig)

    return qc_rows


# =============================================================================
# 12. 결과 기록 및 실행 설정
# =============================================================================

patient_rows = []
domain_rows = []
map_rows = []
count_rows = []
score_rows = []
rank_rows = []
distribution_rows = []
component_rows = []
sensitivity_rows = []
roi_rows = []
reproduction_rows = []
qc_rows = []
error_rows = []

protected_files = [
    SPLIT_FILE,
    FOLD_FILE,
    SUMMARY90C,
    CONFIG90C,
    INPUT_MANIFEST,
    NIFTI_MANIFEST,
    PRESERVATION90C,
    QC_CONDITIONS90C,
    SOURCE_CODE90C
]

protected_hashes = {
    str(p): sha256_file(p)
    for p in protected_files
}

save_json(
    {
        "STEP": STEP,
        "코드버전": CODE_VERSION,
        "SOURCE90C": str(SOURCE90C),
        "SOURCE_CODE90C_SHA256": source_sha,
        "개발군수": 71,
        "보관군수": 18,
        "관측정책": POLICIES,
        "주관측정책": PRIMARY_POLICY,
        "유효값정책": VALIDITY_POLICIES,
        "주유효값정책": PRIMARY_VALIDITY,
        "상대분위수": LEVELS,
        "지도개수기준": COUNT_THRESHOLDS,
        "점수기준": SCORE_THRESHOLDS,
        "연결성분정의": "3D_26_CONNECTIVITY",
        "병변정답용도": "EXPLORATORY_EVALUATION_ONLY",
        "정답기반임계값최적화": False,
        "모델학습": False,
        "자동환자제외": False,
        "팀원모델통합": False,
        "최종학습마스크승인": False,
        "실제CTP관측범위확정": False,
        "관류물리단위확정": False,
        "임상core_penumbra분류": False
    },
    "00_실행설정.json"
)


# =============================================================================
# 13. 환자별 실제 분석
# =============================================================================

def process_patient(subject):

    # -------------------------------------------------------------------------
    # 13-1. 평가 정답을 제외한 영상 및 저장 후보 먼저 준비
    # -------------------------------------------------------------------------

    ref, ct = load_input(
        subject,
        "NCCT"
    )

    require(
        np.isfinite(ct).all(),
        "NCCT 비유한 값 존재"
    )

    voxel_ml = float(
        abs(np.linalg.det(ref.affine[:3, :3]))
        / 1000
    )

    require(
        voxel_ml > 0 and np.isfinite(voxel_ml),
        "voxel 부피 오류"
    )

    old = load_input_binary(
        subject,
        "OLD250",
        ref
    )

    original_brain = load_input_binary(
        subject,
        "HDCTBET",
        ref
    )

    brain = load_output_binary(
        subject,
        "brain_domain_hdctbet",
        ref
    )

    require(
        np.array_equal(
            original_brain,
            brain
        ),
        "HD-CTBET 원본과 27-90C 저장 뇌 영역 불일치"
    )

    require(
        brain.any() and old.any(),
        "빈 뇌 마스크"
    )

    geometry_raw = load_input_binary(
        subject,
        "GEOMETRY",
        ref
    )

    dynamic_raw = load_input_binary(
        subject,
        "DYNAMIC",
        ref
    )

    intersection_raw = load_input_binary(
        subject,
        "INTERSECTION",
        ref
    )

    require(
        np.array_equal(
            geometry_raw & dynamic_raw,
            intersection_raw
        ),
        "CTP 관측 교집합 불일치"
    )

    geometry = load_output_binary(
        subject,
        "ctp_geometry_within_brain",
        ref
    )

    dynamic = load_output_binary(
        subject,
        "ctp_dynamic_within_brain",
        ref
    )

    observation = load_output_binary(
        subject,
        "ctp_intersection_within_brain",
        ref
    )

    require(
        np.array_equal(
            geometry,
            brain & geometry_raw
        )
        and np.array_equal(
            dynamic,
            brain & dynamic_raw
        )
        and np.array_equal(
            observation,
            brain & intersection_raw
        ),
        "27-90C 관측 후보 재현 불일치"
    )

    valid_count = load_count(
        subject,
        "valid_map_count_PRIMARY",
        ref
    )

    abnormal_count = load_count(
        subject,
        "abnormal_map_count_PRIMARY",
        ref
    )

    _, score = load_output(
        subject,
        "relative_abnormality_score_PRIMARY",
        ref
    )

    unknown = load_output_binary(
        subject,
        "perfusion_unknown",
        ref
    )

    outside_observation = load_output_binary(
        subject,
        "outside_observation_candidate",
        ref
    )

    invalid_inside = load_output_binary(
        subject,
        "invalid_inside_observation",
        ref
    )

    evaluable = valid_count > 0

    require(
        not (evaluable & ~observation).any(),
        "관측 교집합 외부 평가 가능 영역"
    )

    require(
        np.array_equal(
            unknown,
            brain & ~evaluable
        ),
        "Unknown 영역 재현 불일치"
    )

    require(
        np.array_equal(
            outside_observation,
            brain & ~observation
        )
        and np.array_equal(
            invalid_inside,
            observation & ~evaluable
        ),
        "Unknown 구성 요소 불일치"
    )

    require(
        np.array_equal(
            unknown,
            outside_observation | invalid_inside
        ),
        "Unknown 구성 영역 불일치"
    )

    require(
        np.array_equal(
            score_from_counts(
                valid_count,
                abnormal_count
            ),
            score,
            equal_nan=True
        ),
        "기존 통합 이상 점수 재현 실패"
    )

    perfusion = {}

    for k in MAPS:

        _, perfusion[k] = load_input(
            subject,
            k,
            ref
        )

    _, atlas = load_input(
        subject,
        "ATLAS",
        ref
    )

    _, bna = load_input(
        subject,
        "Brainnetome",
        ref
    )

    domains = {
        "NO_COVERAGE_RESTRICTION": brain,
        "INTERSECTION": observation,
        "DYNAMIC": dynamic,
        "GEOMETRY": geometry
    }

    # -------------------------------------------------------------------------
    # 13-2. 기존 주 분석 결과 정확히 재현
    # -------------------------------------------------------------------------

    vc, ac, recreated_score, primary_maps, thresholds = (
        build_candidate(
            perfusion,
            observation,
            LEVELS[PRIMARY_LEVEL],
            PRIMARY_VALIDITY,
            keep_map_masks=True
        )
    )

    count_mismatch = nvox(vc != valid_count)

    abnormal_mismatch = nvox(ac != abnormal_count)

    score_mismatch = nvox(
        ~(
            (recreated_score == score)
            | (
                np.isnan(recreated_score)
                & np.isnan(score)
            )
        )
    )

    require(
        count_mismatch == 0
        and abnormal_mismatch == 0
        and score_mismatch == 0,
        "27-90C 주 분석 voxel 단위 재현 실패"
    )

    del vc, ac, recreated_score

    for k in MAPS:

        previous_valid = load_output_binary(
            subject,
            f"{k}_valid_PRIMARY",
            ref
        )

        previous_abnormal = load_output_binary(
            subject,
            f"{k}_relative_abnormal_PRIMARY",
            ref
        )

        valid_mismatch = nvox(
            previous_valid
            != primary_maps[k]["valid"]
        )

        map_mismatch = nvox(
            previous_abnormal
            != primary_maps[k]["abnormal"]
        )

        reproduction_rows.append({
            "환자": subject,
            "관류지도": k,
            "유효마스크불일치voxel수":
                valid_mismatch,
            "이상마스크불일치voxel수":
                map_mismatch,
            "통합유효개수불일치voxel수":
                count_mismatch,
            "통합이상개수불일치voxel수":
                abnormal_mismatch,
            "통합점수불일치voxel수":
                score_mismatch,
            "재현성통과": (
                valid_mismatch == 0
                and map_mismatch == 0
                and count_mismatch == 0
                and abnormal_mismatch == 0
                and score_mismatch == 0
            )
        })

        require(
            valid_mismatch == 0
            and map_mismatch == 0,
            f"{k}: 27-90C 지도별 후보 재현 실패"
        )

        del previous_valid
        del previous_abnormal

    print("27-90C 주 분석 재현: PASS")

    # -------------------------------------------------------------------------
    # 13-3. 주 후보 계산 완료 후 평가 정답 로딩
    # -------------------------------------------------------------------------

    lesion = load_reference(
        subject,
        ref
    )

    lesion_n = nvox(lesion)

    lesion_ml = lesion_n * voxel_ml

    primary_candidate = (
        evaluable & (abnormal_count >= 1)
    )

    require(
        not (
            primary_candidate & ~evaluable
        ).any(),
        "주 후보 영역 불일치"
    )

    # -------------------------------------------------------------------------
    # 13-4. 뇌 영역 및 관측 후보별 병변 포함률
    # -------------------------------------------------------------------------

    comparison_domains = {
        "ORIGINAL_250": old,
        "HDCTBET": brain,

        "ARTERIAL_ATLAS": atlas > 0,

        "BRAINNETOME_ATLAS": bna > 0,

        "GEOMETRY_RAW_CANDIDATE":
            geometry_raw,

        "DYNAMIC_RAW_CANDIDATE":
            dynamic_raw,

        "INTERSECTION_RAW_CANDIDATE":
            intersection_raw,

        "OLD250_WITHIN_INTERSECTION":
            old & intersection_raw,

        "HDCTBET_WITHIN_GEOMETRY":
            geometry,

        "HDCTBET_WITHIN_DYNAMIC":
            dynamic,

        "HDCTBET_WITHIN_INTERSECTION":
            observation,

        "ANY_MAP_EVALUABLE":
            evaluable,

        "ALL_4_MAPS_EVALUABLE":
            valid_count == 4,

        "UNKNOWN_WITHIN_BRAIN":
            unknown,

        "OUTSIDE_HDCTBET":
            ~brain,

        "OUTSIDE_OBSERVATION_WITHIN_BRAIN":
            outside_observation,

        "INVALID_INSIDE_OBSERVATION":
            invalid_inside,

        "NEWLY_ADDED_BRAIN":
            brain & ~old,

        "REMOVED_FROM_ORIGINAL":
            old & ~brain
    }

    for name, domain in comparison_domains.items():

        domain_rows.append({
            "환자": subject,
            "validation_fold": int(fold_map[subject]),
            "분석영역": name,
            **domain_overlap(
                domain,
                lesion,
                voxel_ml
            )
        })

    del comparison_domains

    # 서로 배타적인 정답 병변의 공간적 분해
    lesion_outside_brain = nvox(lesion & ~brain)

    lesion_outside_obs = nvox(
        lesion & outside_observation
    )

    lesion_invalid_inside = nvox(
        lesion & invalid_inside
    )

    lesion_evaluable = nvox(
        lesion & evaluable
    )

    require(
        lesion_outside_brain
        + lesion_outside_obs
        + lesion_invalid_inside
        + lesion_evaluable
        == lesion_n,
        "전체 병변 공간 분해 불일치"
    )

    # -------------------------------------------------------------------------
    # 13-5. 개별 관류지도 평가
    # -------------------------------------------------------------------------

    for k in MAPS:

        vm = primary_maps[k]["valid"]

        ab = primary_maps[k]["abnormal"]

        map_rows.append({
            "환자": subject,
            "validation_fold": int(fold_map[subject]),
            "관류지도": k,
            "평가상태": thresholds[k]["status"],
            "상대임계값": thresholds[k]["threshold"],
            **overlap_metrics(
                ab,
                lesion,
                vm,
                voxel_ml
            )
        })

        # 관류지도 원본값의 병변 내부/외부 비교
        # HIGH/LOW 방향을 임의로 변경하지 않습니다.

        x_in = perfusion[k][lesion & vm]

        x_out = perfusion[k][~lesion & vm]

        in_stats = distribution_stats(x_in)

        out_stats = distribution_stats(x_out)

        distribution_rows.append({
            "환자": subject,
            "특징": k,
            "비교영역": "MAP_SPECIFIC_EVALUABLE",
            **{
                f"병변내_{key}": value
                for key, value in in_stats.items()
            },
            **{
                f"병변외_{key}": value
                for key, value in out_stats.items()
            }
        })

        del x_in, x_out

    # -------------------------------------------------------------------------
    # 13-6. 이상 지도 개수별 중첩
    # -------------------------------------------------------------------------

    for threshold in COUNT_THRESHOLDS:

        candidate = (
            evaluable
            & (abnormal_count >= threshold)
        )

        count_rows.append({
            "환자": subject,
            "validation_fold": int(fold_map[subject]),
            "비교기준": "ANY_EVALUABLE_MAP",
            "최소이상지도수": threshold,
            **overlap_metrics(
                candidate,
                lesion,
                evaluable,
                voxel_ml
            )
        })

        # 지도 4개가 모두 평가 가능한 동일 영역 비교
        complete = valid_count == 4

        complete_candidate = (
            complete
            & (abnormal_count >= threshold)
        )

        count_rows.append({
            "환자": subject,
            "validation_fold": int(fold_map[subject]),
            "비교기준": "ALL_4_MAPS_EVALUABLE",
            "최소이상지도수": threshold,
            **overlap_metrics(
                complete_candidate,
                lesion,
                complete,
                voxel_ml
            )
        })

    # -------------------------------------------------------------------------
    # 13-7. 통합 상대 관류 점수별 중첩
    # -------------------------------------------------------------------------

    for threshold in SCORE_THRESHOLDS:

        candidate = (
            evaluable
            & (score >= threshold)
        )

        score_rows.append({
            "환자": subject,
            "validation_fold": int(fold_map[subject]),
            "비교기준": "ANY_EVALUABLE_MAP",
            "점수기준": threshold,
            **overlap_metrics(
                candidate,
                lesion,
                evaluable,
                voxel_ml
            )
        })

        complete = valid_count == 4

        complete_candidate = (
            complete
            & (score >= threshold)
        )

        score_rows.append({
            "환자": subject,
            "validation_fold": int(fold_map[subject]),
            "비교기준": "ALL_4_MAPS_EVALUABLE",
            "점수기준": threshold,
            **overlap_metrics(
                complete_candidate,
                lesion,
                complete,
                voxel_ml
            )
        })

    # -------------------------------------------------------------------------
    # 13-8. 환자별 voxel 순위 성능
    # -------------------------------------------------------------------------

    if RUN_PRIMARY_VOXEL_METRICS:

        for name, eval_mask in [
            ("ANY_EVALUABLE_MAP", evaluable),
            ("ALL_4_MAPS_EVALUABLE", valid_count == 4)
        ]:

            rank_rows.append({
                "환자": subject,
                "validation_fold": int(fold_map[subject]),
                "비교기준": name,
                **discrete_rank_metrics(
                    score,
                    lesion,
                    eval_mask
                )
            })

    for name, eval_mask in [
        ("ANY_EVALUABLE_MAP", evaluable),
        ("ALL_4_MAPS_EVALUABLE", valid_count == 4)
    ]:

        positive = score[
            lesion & eval_mask
        ]

        negative = score[
            ~lesion & eval_mask
        ]

        positive_stats = distribution_stats(positive)

        negative_stats = distribution_stats(negative)

        positive_mean = positive_stats["mean"]

        negative_mean = negative_stats["mean"]

        distribution_rows.append({
            "환자": subject,
            "특징": "INTEGRATED_SCORE",
            "비교영역": name,
            **{
                f"병변내_{k}": v
                for k, v in positive_stats.items()
            },
            **{
                f"병변외_{k}": v
                for k, v in negative_stats.items()
            },
            "병변내외평균차이": (
                positive_mean - negative_mean
                if positive_mean is not None
                and negative_mean is not None
                else None
            )
        })

        del positive, negative

    # -------------------------------------------------------------------------
    # 13-9. 병변 크기별 연결성분 평가
    # -------------------------------------------------------------------------

    current_components = component_analysis(
        subject,
        lesion,
        brain,
        old,
        geometry,
        dynamic,
        observation,
        valid_count,
        abnormal_count,
        score,
        voxel_ml
    )

    component_rows.extend(current_components)

    print(
        "병변 연결성분:",
        len(current_components)
    )

    # -------------------------------------------------------------------------
    # 13-10. 관측 정책 및 상대 분위수 민감도
    # -------------------------------------------------------------------------

    # 중요:
    # 모든 후보는 고정된 관류 계산 함수로 생성합니다.
    # lesion은 후보 생성 함수에 전달하지 않습니다.
    # 병변 결과에 따라 정책이나 임계값을 변경하지 않습니다.

    sensitivity_settings = []

    for policy in POLICIES:

        for level, fraction in LEVELS.items():

            sensitivity_settings.append(
                (
                    policy,
                    level,
                    fraction,
                    PRIMARY_VALIDITY
                )
            )

    for vp in [
        "FINITE_ONLY",
        "POSITIVE_EXCLUDING_SPECIAL"
    ]:

        sensitivity_settings.append(
            (
                PRIMARY_POLICY,
                PRIMARY_LEVEL,
                LEVELS[PRIMARY_LEVEL],
                vp
            )
        )

    for policy, level, fraction, vp in sensitivity_settings:

        is_primary = (
            policy == PRIMARY_POLICY
            and level == PRIMARY_LEVEL
            and vp == PRIMARY_VALIDITY
        )

        if is_primary:

            vcount = valid_count
            acount = abnormal_count
            ss = score

        else:

            vcount, acount, ss, _, _ = (
                build_candidate(
                    perfusion,
                    domains[policy],
                    fraction,
                    vp,
                    keep_map_masks=False
                )
            )

        ev = vcount > 0

        candidate = (
            ev & (acount >= 1)
        )

        common = (
            ev & evaluable
        )

        common_candidate = (
            candidate & common
        )

        common_primary = (
            primary_candidate & common
        )

        native_metrics = overlap_metrics(
            candidate,
            lesion,
            ev,
            voxel_ml
        )

        common_metrics = overlap_metrics(
            common_candidate,
            lesion,
            common,
            voxel_ml
        )

        primary_common_metrics = overlap_metrics(
            common_primary,
            lesion,
            common,
            voxel_ml
        )

        sensitivity_rows.append({
            "환자": subject,
            "validation_fold": int(fold_map[subject]),
            "관측정책": policy,
            "상대수준": level,
            "분위수비율": fraction,
            "유효값정책": vp,

            "기존주분석": is_primary,

            "비교영역": "NATIVE_POLICY_DOMAIN",

            **native_metrics
        })

        sensitivity_rows.append({
            "환자": subject,
            "validation_fold": int(fold_map[subject]),
            "관측정책": policy,
            "상대수준": level,
            "분위수비율": fraction,
            "유효값정책": vp,

            "기존주분석": is_primary,

            "비교영역": "COMMON_WITH_PRIMARY",

            **common_metrics,

            "공통영역_주분석Recall":
                primary_common_metrics[
                    "평가가능병변Recall"
                ],

            "공통영역_주분석Precision":
                primary_common_metrics[
                    "Precision"
                ],

            "공통영역_주분석Dice":
                primary_common_metrics[
                    "Dice_평가가능영역"
                ],

            "공통영역평균점수차이": (
                float(
                    np.abs(
                        ss[common]
                        - score[common]
                    ).mean()
                )
                if common.any() else None
            )
        })

        del vcount, acount, ss
        del ev, candidate, common
        del common_candidate, common_primary

    print("고정 민감도 정책 비교: 완료")

    # -------------------------------------------------------------------------
    # 13-11. 해부학적 ROI별 비교
    # -------------------------------------------------------------------------

    roi_rows.extend(
        roi_analysis(
            subject,
            "ARTERIAL",
            atlas,
            lesion,
            brain,
            observation,
            evaluable,
            primary_candidate,
            score,
            voxel_ml
        )
    )

    roi_rows.extend(
        roi_analysis(
            subject,
            "BRAINNETOME",
            bna,
            lesion,
            brain,
            observation,
            evaluable,
            primary_candidate,
            score,
            voxel_ml
        )
    )

    # -------------------------------------------------------------------------
    # 13-12. 대표 사례 QC 생성
    # -------------------------------------------------------------------------

    if SAVE_ALL_QC or subject in PRIORITY_SUBJECTS:

        qc_rows.extend(
            save_qc(
                subject,
                ref,
                ct,
                old,
                brain,
                observation,
                lesion,
                evaluable,
                score,
                primary_candidate
            )
        )

    # -------------------------------------------------------------------------
    # 13-13. 환자별 최종 요약
    # -------------------------------------------------------------------------

    old_included = nvox(lesion & old)

    new_included = nvox(lesion & brain)

    old_pct = pct(old_included, lesion_n)

    new_pct = pct(new_included, lesion_n)

    primary_overlap = overlap_metrics(
        primary_candidate,
        lesion,
        evaluable,
        voxel_ml
    )

    patient_rows.append({
        "환자": subject,
        "validation_fold": int(fold_map[subject]),

        "정답병변voxel수": lesion_n,

        "정답병변부피_mL": lesion_ml,

        "정답병변연결성분수":
            len(current_components),

        "기존250병변포함률_pct": old_pct,

        "HDCTBET병변포함률_pct": new_pct,

        "신규기존병변포함률차이_pp": (
            new_pct - old_pct
            if new_pct is not None
            and old_pct is not None
            else None
        ),

        "신규마스크추가병변부피_mL":
            nvox(lesion & brain & ~old) * voxel_ml,

        "신규마스크제외병변부피_mL":
            nvox(lesion & old & ~brain) * voxel_ml,

        "HDCTBET밖병변부피_mL":
            lesion_outside_brain * voxel_ml,

        "뇌내관측후보밖병변부피_mL":
            lesion_outside_obs * voxel_ml,

        "관측후보내평가불가병변부피_mL":
            lesion_invalid_inside * voxel_ml,

        "평가가능병변부피_mL":
            lesion_evaluable * voxel_ml,

        "관측교집합병변포함률_pct":
            pct(
                nvox(lesion & observation),
                lesion_n
            ),

        "평가가능병변포함률_pct":
            pct(lesion_evaluable, lesion_n),

        "Unknown내병변부피_mL":
            nvox(lesion & unknown) * voxel_ml,

        "Unknown내병변비율_pct":
            pct(nvox(lesion & unknown), lesion_n),

        "전체병변중주후보포착률_pct":
            primary_overlap[
                "전체병변포착률_pct"
            ],

        "주후보평가가능병변Recall":
            primary_overlap[
                "평가가능병변Recall"
            ],

        "주후보Precision":
            primary_overlap["Precision"],

        "주후보Dice_평가가능영역":
            primary_overlap[
                "Dice_평가가능영역"
            ],

        "주후보부피_mL":
            primary_overlap[
                "이상후보부피_mL"
            ],

        "주후보중첩부피_mL":
            primary_overlap[
                "중첩부피_mL"
            ],

        "빈병변정답": lesion_n == 0,

        "병변공간분해검증": True,

        "27_90C재현성검증": True,

        "처리상태": "SUCCESS"
    })

    print(
        "실제 병변 부피:",
        round(lesion_ml, 4),
        "mL"
    )

    print(
        "기존 250 병변 포함률:",
        old_pct
    )

    print(
        "HD-CTBET 병변 포함률:",
        new_pct
    )

    print(
        "평가 가능 병변 포함률:",
        pct(lesion_evaluable, lesion_n)
    )

    print(
        "전체 병변 중 상대 관류 후보 포착률:",
        primary_overlap[
            "전체병변포착률_pct"
        ]
    )

    print("환자 처리: SUCCESS")


# =============================================================================
# 14. 개발군 전체 실행
# =============================================================================

print("\n[5] 개발군 71명 실제 병변 비교 시작")

for index, subject in enumerate(
    sorted(dev),
    start=1
):

    print("\n" + "-" * 90)
    print(f"[{index}/71] {subject}")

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

        # 오류가 발생한 환자를 자동 제외한 후
        # 성공으로 처리하지 않습니다.

        if isinstance(e, MemoryError):

            print("메모리 오류: 후속 환자 처리 중단")
            break

    finally:

        plt.close("all")
        gc.collect()

        save_csv(
            patient_rows,
            "05_환자별_병변중첩결과_진행중.csv"
        )

        save_csv(
            error_rows,
            "99_처리오류.csv",
            columns=["환자", "오류", "상세"]
        )


# =============================================================================
# 15. 환자별 정량 결과 저장
# =============================================================================

print("\n[6] 전체 정량 결과 저장")

save_csv(
    patient_rows,
    "05_환자별_병변중첩결과.csv"
)

save_csv(
    domain_rows,
    "06_영역별_병변포함률.csv"
)

save_csv(
    map_rows,
    "07_관류지도별_병변중첩.csv"
)

save_csv(
    count_rows,
    "08_이상지도개수별_병변중첩.csv"
)

save_csv(
    score_rows,
    "09_통합이상점수별_병변중첩.csv"
)

save_csv(
    rank_rows,
    "10_환자별_voxel_AUROC_AP.csv"
)

save_csv(
    distribution_rows,
    "11_병변내외_관류분포비교.csv"
)

save_csv(
    component_rows,
    "12_병변연결성분별_분석.csv"
)

save_csv(
    sensitivity_rows,
    "13_관측및유효값정책_민감도분석.csv"
)

save_csv(
    roi_rows,
    "14_ROI별_실제병변중첩.csv"
)

save_csv(
    reproduction_rows,
    "15_27_90C_주분석_재현성검증.csv"
)

save_csv(
    GRID_ROWS,
    "16_영상격자검증.csv"
)

save_csv(
    qc_rows,
    "17_QC표시안전성검증.csv"
)


# =============================================================================
# 16. 전체 개발군 종합 통계
# =============================================================================

print("\n[7] 환자 및 연결성분 단위 종합 통계")


def grouped_metric_summary(
    rows,
    group_cols,
    metric_cols
):

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)

    results = []

    for keys, group in df.groupby(
        group_cols,
        dropna=False
    ):

        if not isinstance(keys, tuple):

            keys = (keys,)

        row = dict(zip(group_cols, keys))

        row["행수"] = len(group)

        row["환자수"] = (
            group["환자"].nunique()
        )

        for metric in metric_cols:

            if metric not in group.columns:
                continue

            x = pd.to_numeric(
                group[metric],
                errors="coerce"
            ).dropna()

            row[f"{metric}_유효수"] = len(x)

            row[f"{metric}_평균"] = (
                float(x.mean()) if len(x) else None
            )

            row[f"{metric}_중앙값"] = (
                float(x.median()) if len(x) else None
            )

            row[f"{metric}_최소"] = (
                float(x.min()) if len(x) else None
            )

            row[f"{metric}_최대"] = (
                float(x.max()) if len(x) else None
            )

        results.append(row)

    return pd.DataFrame(results)


domain_summary = grouped_metric_summary(
    domain_rows,
    ["분석영역"],
    [
        "전체병변포함률_pct",
        "포함병변부피_mL",
        "누락병변부피_mL"
    ]
)

save_csv(
    domain_summary,
    "18_영역별_병변포함률_종합요약.csv"
)

metric_cols = [
    "전체병변중평가가능비율_pct",
    "전체병변포착률_pct",
    "평가가능병변Recall",
    "Precision",
    "Specificity",
    "Dice_평가가능영역",
    "Dice_전체정답기준",
    "FP부피_mL",
    "FN부피_mL"
]

save_csv(
    grouped_metric_summary(
        map_rows,
        ["관류지도"],
        metric_cols
    ),
    "19_관류지도별_종합요약.csv"
)

save_csv(
    grouped_metric_summary(
        count_rows,
        ["비교기준", "최소이상지도수"],
        metric_cols
    ),
    "20_이상지도개수별_종합요약.csv"
)

save_csv(
    grouped_metric_summary(
        score_rows,
        ["비교기준", "점수기준"],
        metric_cols
    ),
    "21_통합점수별_종합요약.csv"
)

save_csv(
    grouped_metric_summary(
        rank_rows,
        ["비교기준"],
        [
            "AUROC",
            "AP",
            "양성비율_AP기준선",
            "AP기준선대비배수"
        ]
    ),
    "22_voxel_순위성능_종합요약.csv"
)

save_csv(
    grouped_metric_summary(
        sensitivity_rows,
        [
            "관측정책",
            "상대수준",
            "유효값정책",
            "비교영역"
        ],
        metric_cols + [
            "공통영역_주분석Recall",
            "공통영역_주분석Precision",
            "공통영역_주분석Dice",
            "공통영역평균점수차이"
        ]
    ),
    "23_민감도분석_종합요약.csv"
)


# =============================================================================
# 17. 병변 크기별 탐지 특성 종합
# =============================================================================

component_summary = []

if component_rows:

    comp_df = pd.DataFrame(component_rows)

    for size_group, g in comp_df.groupby(
        "크기구간"
    ):

        total_n = int(
            g["병변voxel수"].sum()
        )

        captured_n = int(
            g["이상1개이상중첩voxel수"].sum()
        )

        total_volume = float(
            g["병변부피_mL"].sum()
        )

        component_summary.append({
            "크기구간": size_group,

            "연결성분수": len(g),

            "환자수": g["환자"].nunique(),

            "전체병변부피_mL": total_volume,

            "기존250평균포함률_pct":
                float(g["기존250포함률_pct"].mean()),

            "HDCTBET평균포함률_pct":
                float(g["HDCTBET포함률_pct"].mean()),

            "관측교집합평균포함률_pct":
                float(
                    g["관측교집합포함률_pct"].mean()
                ),

            "평가가능평균포함률_pct":
                float(
                    g["평가가능포함률_pct"].mean()
                ),

            "후보1voxel이상중첩수":
                int(
                    g["후보와1voxel이상중첩"].sum()
                ),

            "후보1voxel이상중첩률_pct":
                pct(
                    int(
                        g["후보와1voxel이상중첩"].sum()
                    ),
                    len(g)
                ),

            "후보20pct이상중첩수":
                int(
                    g[
                        "후보와병변20pct이상중첩"
                    ].sum()
                ),

            "후보50pct이상중첩수":
                int(
                    g[
                        "후보와병변50pct이상중첩"
                    ].sum()
                ),

            "완전평가불가연결성분수":
                int(g["완전평가불가"].sum()),

            "HDCTBET완전누락연결성분수":
                int(g["HDCTBET완전누락"].sum()),

            "연결성분평균포착률_pct":
                float(
                    g["이상1개이상포착률_pct"].mean()
                ),

            "voxel가중포착률_pct":
                pct(captured_n, total_n)
        })

save_csv(
    component_summary,
    "24_병변크기별_종합요약.csv"
)


# =============================================================================
# 18. 환자 단위 bootstrap
# =============================================================================

print("\n[8] 환자 단위 불확실성 분석")

rng = np.random.default_rng(RANDOM_SEED)

bootstrap_rows = []


def patient_bootstrap(
    values,
    metric,
    group
):

    x = np.asarray(
        finite_list(values),
        dtype=np.float64
    )

    if x.size < 2:

        return {
            "비교그룹": group,
            "지표": metric,
            "유효환자수": int(x.size),
            "평균": float(x.mean()) if x.size else None,
            "CI95_lower": None,
            "CI95_upper": None,
            "bootstrap반복수": 0
        }

    sampled_indices = rng.integers(
        0,
        len(x),
        size=(BOOTSTRAP_REPEATS, len(x))
    )

    sampled_means = (
        x[sampled_indices].mean(axis=1)
    )

    lo, hi = np.percentile(
        sampled_means,
        [2.5, 97.5]
    )

    return {
        "비교그룹": group,
        "지표": metric,
        "유효환자수": int(x.size),
        "평균": float(x.mean()),
        "CI95_lower": float(lo),
        "CI95_upper": float(hi),
        "bootstrap반복수": BOOTSTRAP_REPEATS
    }


if patient_rows:

    patient_df = pd.DataFrame(patient_rows)

    for metric in [
        "기존250병변포함률_pct",
        "HDCTBET병변포함률_pct",
        "신규기존병변포함률차이_pp",
        "관측교집합병변포함률_pct",
        "평가가능병변포함률_pct",
        "전체병변중주후보포착률_pct",
        "주후보Precision",
        "주후보Dice_평가가능영역"
    ]:

        bootstrap_rows.append(
            patient_bootstrap(
                patient_df[metric].tolist(),
                metric,
                "PATIENT_LEVEL"
            )
        )

if rank_rows:

    rank_df = pd.DataFrame(rank_rows)

    for name, group in rank_df.groupby(
        "비교기준"
    ):

        for metric in ["AUROC", "AP"]:

            bootstrap_rows.append(
                patient_bootstrap(
                    group[metric].tolist(),
                    metric,
                    name
                )
            )

save_csv(
    bootstrap_rows,
    "25_환자단위_bootstrap_CI.csv"
)


# =============================================================================
# 19. 기존 자료 보존 및 실제 영상 접근 검증
# =============================================================================

print("\n[9] 기존 입력 자료 보존 및 접근 감사")

preservation_rows = []

for key, record in INPUT_HASHES.items():

    subject, role, source = key

    p = validate_path(
        record["경로"],
        subject,
        role,
        source
    )

    current_sha = sha256_file(p)

    preservation_rows.append({
        "환자": subject,
        "역할": role,
        "출처": source,
        "경로": str(p),
        "기존SHA256": record["SHA256"],
        "현재SHA256": current_sha,
        "변경없음": (
            current_sha == record["SHA256"]
        )
    })

    ACCESS_LOG.append({
        "환자": subject,
        "역할": role,
        "출처": source,
        "경로": str(p),
        "접근종류": "POST_EXECUTION_SHA256",
        "정답평가전용": source == "REFERENCE"
    })

for p, old_sha in protected_hashes.items():

    current_sha = sha256_file(Path(p))

    preservation_rows.append({
        "환자": None,
        "역할": "기존설정및검증기록",
        "출처": "PROTECTED_METADATA",
        "경로": p,
        "기존SHA256": old_sha,
        "현재SHA256": current_sha,
        "변경없음": current_sha == old_sha
    })

save_csv(
    preservation_rows,
    "26_입력자료_SHA256보존검증.csv"
)

save_csv(
    ACCESS_LOG,
    "27_실제영상접근기록.csv"
)

unchanged = all(
    r["변경없음"]
    for r in preservation_rows
)

holdout_access = sum(
    r["환자"] in holdout
    for r in ACCESS_LOG
)

outside_access = sum(
    r["환자"] not in dev
    for r in ACCESS_LOG
)

reference_reads = [
    r for r in ACCESS_LOG
    if r["출처"] == "REFERENCE"
    and r["접근종류"] == "SHA256_AND_NIFTI_READ"
]

reference_subjects = {
    r["환자"] for r in reference_reads
}

invalid_reference_roles = sum(
    r["출처"] == "REFERENCE"
    and r["역할"] != "FINAL_LESION"
    for r in ACCESS_LOG
)

forbidden_feature_reads = sum(
    r["출처"] != "REFERENCE"
    and any(
        token in r["경로"].lower()
        for token in [
            "ses-02",
            "dwi",
            "adc",
            "lesion",
            "infarct"
        ]
    )
    for r in ACCESS_LOG
)

# 각 환자의 주 분석 입력 및 기존 후보 읽기가
# 실제 병변 정답 읽기보다 먼저 수행되었는지 검사합니다.

order_ok = True

for subject in sorted(dev):

    reads = [
        r for r in ACCESS_LOG
        if r["환자"] == subject
        and r["접근종류"] == "SHA256_AND_NIFTI_READ"
    ]

    ref_positions = [
        i for i, r in enumerate(reads)
        if r["출처"] == "REFERENCE"
    ]

    if len(ref_positions) != 1:

        order_ok = False
        continue

    if ref_positions[0] != len(reads) - 1:

        order_ok = False

print("보관군 영상 접근:", holdout_access)
print("허용 외 환자 접근:", outside_access)
print("평가 정답 로딩 환자:", len(reference_subjects))
print("정답 로딩 순서 검증:", order_ok)
print("입력 자료 변경 없음:", unchanged)


# =============================================================================
# 20. 최종 필수조건 검증
# =============================================================================

print("\n[10] 최종 필수조건 검증")

successful_subjects = {
    r["환자"] for r in patient_rows
}

reproduction_ok = (
    len(reproduction_rows) == 71 * 4
    and all(
        r["재현성통과"]
        for r in reproduction_rows
    )
)

qc_image_count = len(
    list(QC_DIR.glob("*.png"))
)

expected_qc = (
    71 * 3
    if SAVE_ALL_QC
    else len(PRIORITY_SUBJECTS & dev) * 3
)

component_voxel_sum = sum(
    r["병변voxel수"]
    for r in component_rows
)

reference_voxel_sum = sum(
    r["정답병변voxel수"]
    for r in patient_rows
)

conditions = [
    {
        "검증항목": "기존27_90C검증",
        "통과": all(checks90c.values())
    },
    {
        "검증항목": "합성데이터검증",
        "통과": synthetic_ok
    },
    {
        "검증항목": "개발군71명처리",
        "통과": (
            len(patient_rows) == 71
            and successful_subjects == dev
        )
    },
    {
        "검증항목": "처리오류0건",
        "통과": len(error_rows) == 0
    },
    {
        "검증항목": "주분석완전재현",
        "통과": reproduction_ok
    },
    {
        "검증항목": "영역별분석행수",
        "통과": len(domain_rows) == 71 * 19
    },
    {
        "검증항목": "지도별분석행수",
        "통과": len(map_rows) == 71 * 4
    },
    {
        "검증항목": "이상지도개수비교행수",
        "통과": len(count_rows) == 71 * 4 * 2
    },
    {
        "검증항목": "통합점수비교행수",
        "통과": len(score_rows) == 71 * 4 * 2
    },
    {
        "검증항목": "민감도분석행수",
        "통과": len(sensitivity_rows) == 71 * 14 * 2
    },
    {
        "검증항목": "순위평가행수",
        "통과": (
            len(rank_rows) == 71 * 2
            if RUN_PRIMARY_VOXEL_METRICS
            else len(rank_rows) == 0
        )
    },
    {
        "검증항목": "병변연결성분voxel보존",
        "통과": (
            component_voxel_sum
            == reference_voxel_sum
        )
    },
    {
        "검증항목": "전체병변공간분해",
        "통과": (
            len(patient_rows) == 71
            and all(
                r["병변공간분해검증"]
                for r in patient_rows
            )
        )
    },
    {
        "검증항목": "평가정답71명",
        "통과": (
            len(reference_reads) == 71
            and reference_subjects == dev
        )
    },
    {
        "검증항목": "정답로딩순서검증",
        "통과": order_ok
    },
    {
        "검증항목": "보관군미접근",
        "통과": holdout_access == 0
    },
    {
        "검증항목": "허용외환자미접근",
        "통과": outside_access == 0
    },
    {
        "검증항목": "정답영상역할제한",
        "통과": invalid_reference_roles == 0
    },
    {
        "검증항목": "미래영상특징사용금지",
        "통과": forbidden_feature_reads == 0
    },
    {
        "검증항목": "QC이미지수",
        "통과": qc_image_count == expected_qc
    },
    {
        "검증항목": "QC평가불가표시금지",
        "통과": (
            len(qc_rows) > 0
            and all(
                r["평가불가heatvoxel수"] == 0
                and r["관측외부heatvoxel수"] == 0
                for r in qc_rows
            )
        )
    },
    {
        "검증항목": "기존입력자료보존",
        "통과": unchanged
    }
]

technical_ok = all(
    r["통과"] for r in conditions
)

for row in conditions:

    print(
        "[PASS]" if row["통과"] else "[FAIL]",
        row["검증항목"]
    )

save_csv(
    conditions,
    "28_최종필수조건검증.csv"
)


# =============================================================================
# 21. 후속 연구 정책
# =============================================================================

save_json(
    {
        "STEP": STEP,

        "analysis_status":
            "EXPLORATORY_REFERENCE_OVERLAP_AUDIT",

        "technical_validation_passed":
            technical_ok,

        "reference_lesion_used_for_evaluation":
            True,

        "reference_lesion_used_for_candidate_generation":
            False,

        "reference_based_threshold_optimization":
            False,

        "clinical_perfusion_thresholds_confirmed":
            False,

        "actual_ctp_coverage_confirmed":
            False,

        "unknown_treated_as_normal":
            False,

        "hard_exclusion_by_ctp":
            False,

        "final_brain_mask_approved":
            False,

        "automatic_patient_exclusion":
            False,

        "holdout_access_allowed":
            False,

        "team_model_integration":
            False,

        "model_training_approved":
            False,

        "STEP27_92_automatic_execution":
            False,

        "next_step":
            "27-92_SMALL_LESION_SIGNAL_AUDIT",

        "next_step_requires_result_review":
            True,

        "notes": [
            "병변 포착률은 학습된 모델의 탐지 민감도가 아님",
            "상대 관류 이상 점수는 뇌경색 발생 확률이 아님",
            "연결성분은 독립적인 임상 병변 개수를 의미하지 않음",
            "병변 내부외부 비교는 개발군 탐색 분석임",
            "정책별 성능을 보고 최종 평가셋을 사용하지 않음",
            "후속 모델 선택과 성능 평가는 환자 단위 분할 적용",
            "기존 HD-CTBET 품질 경고 유지"
        ]
    },
    "29_후속연구정책.json"
)


# =============================================================================
# 22. 최종 결과 요약
# =============================================================================

rank_primary = [
    r for r in rank_rows
    if r["비교기준"] == "ANY_EVALUABLE_MAP"
]

mean_auc = mean_or_none(
    [r["AUROC"] for r in rank_primary]
)

mean_ap = mean_or_none(
    [r["AP"] for r in rank_primary]
)

old_mean = mean_or_none([
    r["기존250병변포함률_pct"]
    for r in patient_rows
])

new_mean = mean_or_none([
    r["HDCTBET병변포함률_pct"]
    for r in patient_rows
])

delta_mean = mean_or_none([
    r["신규기존병변포함률차이_pp"]
    for r in patient_rows
])

total_lesion_ml = sum(
    r["정답병변부피_mL"]
    for r in patient_rows
)

total_eval_lesion_ml = sum(
    r["평가가능병변부피_mL"]
    for r in patient_rows
)

total_overlap_ml = sum(
    r["주후보중첩부피_mL"]
    for r in patient_rows
)

summary = {
    "STEP": STEP,
    "코드버전": CODE_VERSION,

    "개발군수": len(dev),
    "보관군수": len(holdout),

    "검사성공환자수": len(patient_rows),
    "검사오류환자수": len(error_rows),

    "병변정답평가환자수":
        len(reference_subjects),

    "빈병변정답환자수": sum(
        r["빈병변정답"]
        for r in patient_rows
    ),

    "정답전체병변부피_mL":
        float(total_lesion_ml),

    "병변연결성분수":
        len(component_rows),

    "1mL이하연결성분수": sum(
        r["크기구간"] == "LE_1ML"
        for r in component_rows
    ),

    "1_5mL연결성분수": sum(
        r["크기구간"] == "GT_1_LE_5ML"
        for r in component_rows
    ),

    "5mL초과연결성분수": sum(
        r["크기구간"] == "GT_5ML"
        for r in component_rows
    ),

    "기존250평균병변포함률_pct":
        old_mean,

    "HDCTBET평균병변포함률_pct":
        new_mean,

    "HDCTBET평균병변포함률개선_pp":
        delta_mean,

    "HDCTBET병변포함률증가환자수": sum(
        r["신규기존병변포함률차이_pp"] is not None
        and r["신규기존병변포함률차이_pp"] > 0
        for r in patient_rows
    ),

    "HDCTBET병변포함률감소환자수": sum(
        r["신규기존병변포함률차이_pp"] is not None
        and r["신규기존병변포함률차이_pp"] < 0
        for r in patient_rows
    ),

    "평균관측교집합병변포함률_pct":
        mean_or_none([
            r["관측교집합병변포함률_pct"]
            for r in patient_rows
        ]),

    "평균평가가능병변포함률_pct":
        mean_or_none([
            r["평가가능병변포함률_pct"]
            for r in patient_rows
        ]),

    "부피가중평가가능병변포함률_pct":
        pct(
            total_eval_lesion_ml,
            total_lesion_ml
        ),

    "평균Unknown내병변비율_pct":
        mean_or_none([
            r["Unknown내병변비율_pct"]
            for r in patient_rows
        ]),

    "평균전체병변중주후보포착률_pct":
        mean_or_none([
            r["전체병변중주후보포착률_pct"]
            for r in patient_rows
        ]),

    "부피가중전체병변포착률_pct":
        pct(
            total_overlap_ml,
            total_lesion_ml
        ),

    "평균주후보Precision":
        mean_or_none([
            r["주후보Precision"]
            for r in patient_rows
        ]),

    "평균주후보Dice_평가가능영역":
        mean_or_none([
            r["주후보Dice_평가가능영역"]
            for r in patient_rows
        ]),

    "환자평균voxel_AUROC":
        mean_auc,

    "환자평균voxel_AP":
        mean_ap,

    "환자평균AP기준선":
        mean_or_none([
            r["양성비율_AP기준선"]
            for r in rank_primary
            if r["평가상태"] == "EVALUABLE"
        ]),

    "voxel_AUROC_AP평가가능환자수": sum(
        r["평가상태"] == "EVALUABLE"
        for r in rank_primary
    ),

    "ROI비교행수":
        len(roi_rows),

    "민감도분석행수":
        len(sensitivity_rows),

    "QC이미지수":
        qc_image_count,

    "27_90C주분석재현":
        reproduction_ok,

    "정답로딩순서검증":
        order_ok,

    "보관군영상접근수":
        holdout_access,

    "허용외환자접근수":
        outside_access,

    "금지특징영상접근수":
        forbidden_feature_reads,

    "입력자료변경없음":
        unchanged,

    "병변정답평가사용":
        True,

    "정답기반후보생성":
        False,

    "정답기반임계값최적화":
        False,

    "신규모델학습":
        False,

    "팀원모델통합":
        False,

    "최종학습마스크승인":
        False,

    "환자자동제외수":
        0,

    "실제CTP관측범위확정":
        False,

    "기술적조건충족":
        technical_ok,

    "STEP27_92자동실행":
        False,

    "종합판정": (
        "PASS_TECHNICAL_EXPLORATORY_REVIEW"
        if technical_ok
        else "FAIL_OR_REVIEW_REQUIRED"
    ),

    "결과폴더": str(OUT)
}

save_json(
    summary,
    "30_최종검증요약.json"
)

print("\n" + "=" * 90)
print("STEP 27-91. 최종 검증 요약")
print("=" * 90)

print(
    json.dumps(
        summary,
        ensure_ascii=False,
        indent=2
    )
)

print("\n결과 저장 폴더:")
print(OUT)

print("\n주의사항:")
print("본 결과는 개발군의 탐색적 공간 중첩 분석입니다.")
print("상대 관류 후보 포착률은 학습 모델의 탐지 성능이 아닙니다.")
print("정답 기반 임계값 최적화 및 신규 모델 학습을 수행하지 않았습니다.")
print("최종 학습 마스크와 실제 CTP 관측 범위는 미확정 상태입니다.")
print("STEP 27-92는 결과 검토 후 진행합니다.")

require(
    technical_ok,
    "STEP 27-91 기술적 필수조건 미충족"
)
