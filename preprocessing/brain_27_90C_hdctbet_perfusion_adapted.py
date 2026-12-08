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

# 노트북의 그림 표시 설정과 무관하게 파일 저장용 백엔드를 사용합니다.
os.environ["MPLBACKEND"] = "Agg"
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch


# =============================================================================
# 0. 기본 설정
# =============================================================================

STEP = "27-90C"

CODE_VERSION = "27-90C-v1-환경맞춤"

BASE = Path(
    r"D:\Brain(Dataset)\Brain\ISLES24_outputs_v7"
    r"\atlas_batch\20261105_231601"
)

DATA = Path(
    r"D:\Brain(Dataset)\Brain"
)

SPLIT_DIR = BASE / (
    "27_25_exploratory_baseline_"
    "20261115_042915_671523"
)

SPLIT_FILE = (
    SPLIT_DIR / "27_25_patient_split.csv"
)

FOLD_FILE = (
    SPLIT_DIR / "27_25_development_folds.csv"
)

OLD90 = BASE / (
    "27_90_relative_perfusion_candidate_audit_"
    "20261130_184019_682392"
)

COVERAGE_DIR = BASE / (
    "27_89B_4D_CTP_coverage_audit_"
    "20261129_212440_978559"
)

POLICY_DIR = BASE / (
    "27_89D_final_perfusion_policy_audit_"
    "20261130_170935_283436"
)

# 27-90B에서 개발군 71명의 마스크 생성이 완료된 결과를 사용합니다.
FULL_OVERRIDE = BASE / "27_90B_1_brain_domain_reconstruction_full_20261201_154050_295369"

# 실제 결과를 확인한 후 정한 탐색적 실행 설정
# 최종 학습 마스크 승인과는 별개임
ALLOW_EXPLORATORY_ANALYSIS = True

MAPS = ["CBF", "CBV", "MTT", "Tmax"]

POLICIES = [
    "NO_COVERAGE_RESTRICTION",
    "INTERSECTION",
    "DYNAMIC",
    "GEOMETRY"
]

PRIMARY_POLICY = "INTERSECTION"

# 환자 내부 분위수 기반 탐색적 기준
# 임상적 core / penumbra 기준이 아님
#
# CBF, CBV: 상대적으로 낮은 값
# MTT, Tmax: 상대적으로 높은 값

LEVELS = {
    "BROAD": 0.25,
    "PRIMARY": 0.15,
    "STRICT": 0.10
}

DIRECTION = {
    "CBF": "LOW",
    "CBV": "LOW",
    "MTT": "HIGH",
    "Tmax": "HIGH"
}

# 통계 계산을 위한 최소 voxel 수
MIN_REFERENCE_VOXELS = 1000

# 임상적 임계값이 아니라 특수값 후보
SPECIAL_VALUE = 65504.0

# 27-90C의 주 유효값 정책:
# 비유한 값 및 특수값 후보 제외
#
# 양수 제한과 0/음수 제외는 민감도 분석만 수행
# 기존 원본값 수정 금지
VALIDITY_POLICIES = [
    "FINITE_ONLY",
    "FINITE_EXCLUDING_SPECIAL",
    "POSITIVE_EXCLUDING_SPECIAL"
]

PRIMARY_VALIDITY = "FINITE_EXCLUDING_SPECIAL"

# 주요 QC 대상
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

# 주 분석 결과는 모든 환자 저장
# 민감도 분석은 정량 결과 위주 저장
SAVE_PRIMARY_NIFTI = True

SAVE_SENSITIVITY_NIFTI = False

SAVE_ALL_QC = True

STAMP = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

OUT = BASE / (
    "27_90C_hdctbet_perfusion_reconstruction_"
    + STAMP
)

OUT.mkdir(
    parents=True,
    exist_ok=False
)

NIFTI_DIR = OUT / "perfusion_candidates"

QC_DIR = OUT / "relative_perfusion_QC"

NIFTI_DIR.mkdir()
QC_DIR.mkdir()

print("=" * 90)
print("27-90C. HD-CTBET 뇌 마스크 기반 상대 관류 재구축")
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

        df = pd.DataFrame(
            rows,
            columns=columns
        )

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


def pct(a, b):

    return (
        float(100 * a / b)
        if b else None
    )


def mean_or_none(values):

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


def finite_number(value):

    value = float(value)

    return value if np.isfinite(value) else None


def dice(a, b):

    denom = int(a.sum()) + int(b.sum())

    if denom == 0:
        return None

    return float(
        2 * int((a & b).sum()) / denom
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


require(
    ALLOW_EXPLORATORY_ANALYSIS,
    "탐색적 관류 분석이 승인되지 않았습니다."
)


# =============================================================================
# 2. 기존 환자 분할 및 Fold 검증
# =============================================================================

print("\n[1] 기존 환자 분할 검증")

for p in [
    SPLIT_FILE,
    FOLD_FILE,
    OLD90,
    COVERAGE_DIR,
    POLICY_DIR
]:

    require(
        p.exists(),
        f"필수 경로 없음: {p}"
    )

split_df = read_csv(SPLIT_FILE)
fold_df = read_csv(FOLD_FILE)

split_df["subject"] = (
    split_df["subject"].map(normalize_subject)
)

fold_df["subject"] = (
    fold_df["subject"].map(normalize_subject)
)

require(
    len(split_df) == 89
    and not split_df["subject"].duplicated().any(),
    "환자 분할 중복 또는 수 불일치"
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

require(
    not dev.intersection(holdout),
    "개발군과 보관군 중복"
)

require(
    len(fold_df) == 71
    and set(fold_df["subject"]) == dev
    and not fold_df["subject"].duplicated().any(),
    "Fold 환자 구성 불일치"
)

require(
    set(fold_df["validation_fold"])
    == {1, 2, 3, 4, 5},
    "5-Fold 구성 불일치"
)

fold_map = (
    fold_df.set_index("subject")[
        "validation_fold"
    ].to_dict()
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
            "split": "개발자료",
            "validation_fold": int(fold_map[s])
        }

        for s in sorted(dev)
    ],
    "01_개발군_분할검증.csv"
)


# =============================================================================
# 3. 성공한 HD-CTBET FULL 결과 확인
# =============================================================================

print("\n[2] HD-CTBET 전체 실행 결과 검증")

if FULL_OVERRIDE:

    full_candidates = [
        Path(FULL_OVERRIDE)
    ]

else:

    full_candidates = sorted(
        set(
            BASE.glob(
                "27_90B_1_brain_domain_reconstruction_full_*"
            )
        ).union(
            BASE.glob(
                "27_90B_brain_domain_reconstruction_full_*"
            )
        )
    )

valid_full = []

for folder in full_candidates:

    p = folder / "13_최종검증요약.json"

    if not p.is_file():
        if FULL_OVERRIDE is not None:
            raise FileNotFoundError(f"27-90B FULL 요약 파일을 찾지 못했습니다. {p}")
        continue

    s = read_json(p)

    checks = [
        s.get("실행모드") == "FULL",
        s.get("모델") == "HD-CTBET",
        s.get("개발군수") == 71,
        s.get("보관군수") == 18,
        s.get("실행대상환자수") == 71,
        s.get("검사성공환자수") == 71,
        s.get("검사오류환자수") == 0,
        s.get("생성마스크수") == 71,
        s.get("QC이미지수") == 213,
        s.get("기술적조건충족") is True,
        s.get("보관군영상접근수") == 0,
        s.get("허용외환자접근수") == 0,
        s.get("최종병변정답사용") is False,
        s.get("DWI영상사용") is False,
        s.get("ADC영상사용") is False,
        s.get("입력자료변경수") == 0,
        s.get("신규모델학습") is False,
        s.get("팀원모델통합") is False
    ]

    if all(checks):

        valid_full.append(
            (folder, s)
        )

require(
    len(valid_full) == 1,
    f"지정한 27-90B FULL 결과가 71명 완료 조건을 충족하는지 확인하세요. {FULL_OVERRIDE}"
    if FULL_OVERRIDE is not None
    else "성공한 FULL 결과를 하나로 확정할 수 없습니다. FULL_OVERRIDE를 지정하세요."
)

FULL, FULL_SUMMARY = valid_full[0]

FULL_MASK_FILE = (
    FULL / "10_신규마스크_저장경로.csv"
)

FULL_PATIENT_FILE = (
    FULL / "04_환자별_검사결과.csv"
)

for p in [
    FULL_MASK_FILE,
    FULL_PATIENT_FILE
]:

    require(
        p.is_file(),
        f"FULL 필수 결과 없음: {p}"
    )

mask_df = read_csv(FULL_MASK_FILE)

quality_df = read_csv(FULL_PATIENT_FILE)

for df in [mask_df, quality_df]:

    df["환자"] = (
        df["환자"].map(normalize_subject)
    )

    require(
        len(df) == 71
        and set(df["환자"]) == dev
        and not df["환자"].duplicated().any(),
        "FULL 환자 구성 불일치"
    )

require(
    {
        "환자",
        "신규마스크경로",
        "신규마스크SHA256"
    }.issubset(mask_df.columns),
    "FULL 마스크 기록 컬럼 불일치"
)

mask_df = mask_df.set_index("환자")

quality_df = quality_df.set_index("환자")

print("HD-CTBET FULL:", FULL)
print("신규 마스크:", len(mask_df))

print(
    "기존 품질 경고 환자:",
    FULL_SUMMARY.get("품질경고환자수")
)

print("최종 학습 마스크 승인: 미확정 유지")


# =============================================================================
# 4. CTP 관측 후보 경로 확인
# =============================================================================

print("\n[3] 기존 CTP 관측 후보 확인")

COVERAGE_FILE = (
    COVERAGE_DIR / "09_후보마스크_저장경로.csv"
)

require(
    COVERAGE_FILE.is_file(),
    "27-89B 관측 후보 저장 경로 기록 없음"
)

coverage_df = read_csv(COVERAGE_FILE)

require(
    {
        "환자",
        "후보마스크",
        "경로"
    }.issubset(coverage_df.columns),
    "CTP 후보 기록 컬럼 불일치"
)

coverage_df["환자"] = (
    coverage_df["환자"].map(normalize_subject)
)

require(
    set(coverage_df["환자"]) == dev,
    "CTP 후보 환자 구성 불일치"
)

needed_coverage = {
    "geometry_candidate",
    "dynamic_candidate",
    "geometry_dynamic_intersection"
}

coverage_df = coverage_df.loc[
    coverage_df["후보마스크"].isin(
        needed_coverage
    )
].copy()

require(
    len(coverage_df) == 213
    and not coverage_df.duplicated(
        ["환자", "후보마스크"]
    ).any(),
    "필수 CTP 후보 구성 불일치"
)

for subject in sorted(dev):

    require(
        set(
            coverage_df.loc[
                coverage_df["환자"] == subject,
                "후보마스크"
            ]
        ) == needed_coverage,
        f"{subject}: CTP 후보 누락"
    )

coverage_df = coverage_df.set_index(
    ["환자", "후보마스크"]
)

print("CTP 후보 3종 / 71명: PASS")


# =============================================================================
# 5. 영상 접근 제한 및 입력 경로 구성
# =============================================================================

print("\n[4] 영상 접근 제한 및 입력 경로 검증")

FORBIDDEN = [
    "ses-02",
    "dwi",
    "adc",
    "lesion",
    "infarct",
    "병변"
]

ALLOWED_ROLES = {
    "NCCT",
    "HDCTBET",
    "OLD250",
    "ATLAS",
    "Brainnetome",
    "CBF",
    "CBV",
    "MTT",
    "Tmax",
    "GEOMETRY",
    "DYNAMIC",
    "INTERSECTION"
}

access_log = []
input_paths = []
input_hashes = {}

OLD_MASK_FILE = (
    OLD90 / "11_생성NIfTI_저장경로.csv"
)

old_df = read_csv(OLD_MASK_FILE)

require(
    {
        "환자",
        "역할",
        "경로"
    }.issubset(old_df.columns),
    "기존 마스크 경로 기록 컬럼 누락"
)

old_df["환자"] = (
    old_df["환자"].map(normalize_subject)
)

old_df = old_df.loc[
    (
        old_df["역할"]
        == "INDEPENDENT_DOMAIN_CANDIDATE"
    )
    & old_df["경로"].map(
        lambda p: Path(str(p)).name
        == "intracranial_candidate_250.nii.gz"
    )
].copy()

require(
    len(old_df) == 71
    and set(old_df["환자"]) == dev
    and not old_df["환자"].duplicated().any(),
    "기존 250 마스크 구성 불일치"
)

old_df = old_df.set_index("환자")


def validate_path(path, subject, role):

    require(
        subject in dev
        and subject not in holdout,
        f"허용되지 않은 환자: {subject}"
    )

    require(
        role in ALLOWED_ROLES,
        f"허용되지 않은 영상 역할: {role}"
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
            for token in FORBIDDEN
        ),
        f"금지 영상 경로: {p}"
    )

    require(
        p.is_file(),
        f"입력 영상 없음: {p}"
    )

    require(
        p.name.lower().endswith(".nii.gz"),
        f"허용되지 않은 파일 형식: {p}"
    )

    if role == "HDCTBET":

        require(
            FULL.resolve() in p.parents,
            "FULL 폴더 외부 HD-CTBET 마스크"
        )

    elif role == "OLD250":

        require(
            OLD90.resolve() in p.parents,
            "기존 마스크 경로 오류"
        )

    elif role in [
        "GEOMETRY",
        "DYNAMIC",
        "INTERSECTION"
    ]:

        require(
            COVERAGE_DIR.resolve() in p.parents,
            "CTP 후보 경로 오류"
        )

    elif role == "NCCT":

        require(
            p == (
                DATA
                / "train"
                / "raw_data"
                / subject
                / "ses-01"
                / f"{subject}_ses-01_ncct.nii.gz"
            ).resolve(),
            "NCCT 원본 경로 불일치"
        )

    elif role in MAPS:

        require(
            p == (
                DATA
                / "train"
                / "derivatives"
                / subject
                / "ses-01"
                / "perfusion-maps"
                / (
                    f"{subject}_ses-01_space-ncct_"
                    f"{role.lower()}.nii.gz"
                )
            ).resolve(),
            f"{role} 정합 영상 경로 불일치"
        )

    elif role in ["ATLAS", "Brainnetome"]:

        expected_name = (
            "arterial_affine_space-ncct.nii.gz"
            if role == "ATLAS"
            else "brainnetome_affine_space-ncct.nii.gz"
        )

        require(
            p == (
                BASE / subject / expected_name
            ).resolve(),
            "Atlas 경로 불일치"
        )

    return p


def tracked_hash(path, subject, role, purpose):

    p = validate_path(
        path,
        subject,
        role
    )

    access_log.append({
        "환자": subject,
        "역할": role,
        "경로": str(p),
        "접근종류": purpose
    })

    return sha256_file(p)


def get_paths(subject):

    p = {
        "NCCT": (
            DATA
            / "train"
            / "raw_data"
            / subject
            / "ses-01"
            / f"{subject}_ses-01_ncct.nii.gz"
        ),

        "HDCTBET": Path(
            mask_df.loc[
                subject,
                "신규마스크경로"
            ]
        ),

        "OLD250": Path(
            old_df.loc[subject, "경로"]
        ),

        "ATLAS": (
            BASE / subject
            / "arterial_affine_space-ncct.nii.gz"
        ),

        "Brainnetome": (
            BASE / subject
            / "brainnetome_affine_space-ncct.nii.gz"
        )
    }

    for k in MAPS:

        p[k] = (
            DATA
            / "train"
            / "derivatives"
            / subject
            / "ses-01"
            / "perfusion-maps"
            / (
                f"{subject}_ses-01_space-ncct_"
                f"{k.lower()}.nii.gz"
            )
        )

    for role, candidate in [
        ("GEOMETRY", "geometry_candidate"),
        ("DYNAMIC", "dynamic_candidate"),
        (
            "INTERSECTION",
            "geometry_dynamic_intersection"
        )
    ]:

        p[role] = Path(
            coverage_df.loc[
                (subject, candidate),
                "경로"
            ]
        )

    return {
        role: validate_path(
            path,
            subject,
            role
        )

        for role, path in p.items()
    }


# 실제 영상 로딩 전 경로만 검증
manifest = {}

for subject in sorted(dev):

    paths = get_paths(subject)

    manifest[subject] = paths

    for role, path in paths.items():

        input_paths.append({
            "환자": subject,
            "역할": role,
            "경로": str(path)
        })

require(
    len(input_paths) == 71 * len(ALLOWED_ROLES),
    "입력 영상 manifest 구성 불일치"
)

save_csv(
    input_paths,
    "02_입력영상_경로검증.csv"
)

print("허용 입력 영상 경로:", len(input_paths))
print("보관군 영상 경로 제외: PASS")


# =============================================================================
# 6. NIfTI 로딩 및 격자 검증
# =============================================================================

grid_rows = []


def load_image(path, subject, role, reference=None):

    p = validate_path(
        path,
        subject,
        role
    )

    before = tracked_hash(
        p,
        subject,
        role,
        "PRE_READ_SHA256"
    )

    input_hashes[(subject, role)] = {
        "경로": str(p),
        "SHA256": before
    }

    if role == "HDCTBET":

        expected = str(
            mask_df.loc[
                subject,
                "신규마스크SHA256"
            ]
        ).lower()

        require(
            before == expected,
            f"{subject}: FULL 마스크 SHA256 불일치"
        )

    access_log.append({
        "환자": subject,
        "역할": role,
        "경로": str(p),
        "접근종류": "NIFTI_HEADER_VOXEL_READ"
    })

    img = nib.load(str(p))

    require(
        len(img.shape) == 3,
        f"{subject} {role}: 3D 영상 아님"
    )

    require(
        np.isfinite(img.affine).all(),
        f"{subject} {role}: 비유한 affine"
    )

    require(
        img.header.get_xyzt_units()[0] == "mm",
        f"{subject} {role}: 공간 단위 불일치"
    )

    shape_ok = True
    affine_ok = True

    if reference is not None:

        shape_ok = (
            img.shape == reference.shape
        )

        affine_ok = bool(
            np.allclose(
                img.affine,
                reference.affine,
                atol=1e-4,
                rtol=0
            )
        )

    require(
        shape_ok and affine_ok,
        f"{subject} {role}: NCCT 격자 불일치"
    )

    grid_rows.append({
        "환자": subject,
        "역할": role,
        "shape": str(img.shape),
        "orientation": "".join(
            nib.aff2axcodes(img.affine)
        ),
        "공간단위": img.header.get_xyzt_units()[0],
        "qform_code": int(
            img.header["qform_code"]
        ),
        "sform_code": int(
            img.header["sform_code"]
        ),
        "shape일치": shape_ok,
        "affine일치": affine_ok
    })

    arr = img.get_fdata(
        dtype=np.float32,
        caching="unchanged"
    )

    return img, arr


def load_binary(path, subject, role, reference):

    img, arr = load_image(
        path,
        subject,
        role,
        reference
    )

    require(
        np.isfinite(arr).all(),
        f"{subject} {role}: 비유한 마스크"
    )

    require(
        np.isin(arr, [0, 1]).all(),
        f"{subject} {role}: 비이진 마스크"
    )

    result = arr > 0

    del arr, img

    return result


# =============================================================================
# 7. 관류지도별 유효값 정책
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


def value_statistics(arr, domain):

    n = int(domain.sum())

    finite = domain & np.isfinite(arr)

    special = finite & special_mask(arr)

    x = arr[finite]

    return {
        "영역voxel수": n,

        "finite_voxel수": int(finite.sum()),

        "NaN_voxel수": int(
            (domain & np.isnan(arr)).sum()
        ),

        "Inf_voxel수": int(
            (domain & np.isinf(arr)).sum()
        ),

        "특수65504_voxel수": int(
            special.sum()
        ),

        "zero_voxel수": int(
            (finite & (arr == 0)).sum()
        ),

        "negative_voxel수": int(
            (finite & (arr < 0)).sum()
        ),

        "zero비율_pct": pct(
            int((finite & (arr == 0)).sum()),
            int(finite.sum())
        ),

        "negative비율_pct": pct(
            int((finite & (arr < 0)).sum()),
            int(finite.sum())
        ),

        "최솟값": (
            float(x.min()) if x.size else None
        ),

        "최댓값": (
            float(x.max()) if x.size else None
        ),

        "중앙값": (
            float(np.median(x))
            if x.size else None
        ),

        "p01": (
            float(np.percentile(x, 1))
            if x.size else None
        ),

        "p99": (
            float(np.percentile(x, 99))
            if x.size else None
        )
    }


# =============================================================================
# 8. 환자 내부 상대 기준 및 이상 후보
# =============================================================================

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

    n = int(valid.sum())

    if n < MIN_REFERENCE_VOXELS:

        return (
            abnormal,
            None,
            "INSUFFICIENT_REFERENCE"
        )

    values = arr[valid]

    lo, hi = np.percentile(
        values,
        [1, 99]
    )

    # 일정 신호에서 인위적 이상 영역 생성 금지
    if not np.isfinite([lo, hi]).all():

        return abnormal, None, "INVALID_REFERENCE"

    if hi <= lo:

        return abnormal, None, "CONSTANT_REFERENCE"

    q = (
        fraction * 100

        if DIRECTION[map_name] == "LOW"

        else (1 - fraction) * 100
    )

    threshold = float(
        np.percentile(values, q)
    )

    if DIRECTION[map_name] == "LOW":

        abnormal = valid & (
            arr < threshold
        )

    else:

        abnormal = valid & (
            arr > threshold
        )

    require(
        not (abnormal & ~valid).any(),
        "유효 영역 밖 이상 후보 발생"
    )

    return abnormal, threshold, "EVALUABLE"


# =============================================================================
# 9. 안전한 관류 이상 점수 계산
# =============================================================================

def score_from_counts(valid_count, abnormal_count):

    require(
        valid_count.shape == abnormal_count.shape,
        "평가 개수와 이상 개수 shape 불일치"
    )

    require(
        not (abnormal_count > valid_count).any(),
        "이상 지도 수가 평가 가능 지도 수를 초과"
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
        "평가 불가 영역에 유한 점수 발생"
    )

    require(
        np.isfinite(
            score[valid_count > 0]
        ).all(),
        "평가 가능 영역에 비유한 점수 발생"
    )

    require(
        not (
            (score[valid_count > 0] < 0)
            | (score[valid_count > 0] > 1)
        ).any(),
        "관류 이상 점수 범위 오류"
    )

    return score


# =============================================================================
# 10. 합성 데이터 기반 안전성 검증
# =============================================================================

print("\n[5] 관류 계산 및 결측값 처리 합성 검증")

synthetic_rows = []

v = np.array(
    [0, 1, 2, 4, 0],
    dtype=np.uint8
)

a = np.array(
    [0, 0, 1, 4, 0],
    dtype=np.uint8
)

s = score_from_counts(v, a)

expected = np.array(
    [np.nan, 0, 0.5, 1, np.nan],
    dtype=np.float32
)

score_test = bool(
    np.allclose(
        s,
        expected,
        equal_nan=True
    )
)

synthetic_rows.append({
    "검증": "분모0_NaN유지",
    "통과": score_test
})

arr_test = np.array(
    [
        np.nan,
        np.inf,
        -np.inf,
        65504,
        -65504,
        -10,
        0,
        10
    ],
    dtype=np.float32
)

dom_test = np.ones(
    arr_test.shape,
    dtype=bool
)

expected_counts = {
    "FINITE_ONLY": 5,
    "FINITE_EXCLUDING_SPECIAL": 3,
    "POSITIVE_EXCLUDING_SPECIAL": 1
}

for policy in VALIDITY_POLICIES:

    actual = int(
        validity_mask(
            arr_test,
            dom_test,
            policy
        ).sum()
    )

    synthetic_rows.append({
        "검증": policy,
        "통과": (
            actual == expected_counts[policy]
        )
    })

# 경계 밖 영역에 값이 존재해도
# 평가 가능 영역에 포함하지 않는지 확인
outside_test = np.array(
    [True, False, True, False]
)

arr2 = np.array(
    [10, 20, 30, 40],
    dtype=np.float32
)

valid2 = validity_mask(
    arr2,
    outside_test,
    PRIMARY_VALIDITY
)

synthetic_rows.append({
    "검증": "관측후보밖_유효값차단",
    "통과": bool(
        np.array_equal(
            valid2,
            outside_test
        )
    )
})

constant_arr = np.ones(
    (20, 20, 20),
    dtype=np.float32
)

constant_valid = np.ones(
    constant_arr.shape,
    dtype=bool
)

constant_ab, _, constant_status = (
    relative_abnormality(
        constant_arr,
        constant_valid,
        "CBF",
        0.15
    )
)

synthetic_rows.append({
    "검증": "일정신호_이상후보생성금지",
    "통과": (
        constant_status
        == "CONSTANT_REFERENCE"

        and not constant_ab.any()
    )
})

save_csv(
    synthetic_rows,
    "03_합성데이터_안전성검증.csv"
)

synthetic_ok = all(
    row["통과"]
    for row in synthetic_rows
)

require(
    synthetic_ok,
    "합성 데이터 안전성 검증 실패"
)

print("합성 데이터 검증: PASS")


# =============================================================================
# 11. 신규 NIfTI 저장 및 재로딩 검증
# =============================================================================

nifti_records = []


def save_nifti(arr, ref, subject, name, dtype):

    folder = NIFTI_DIR / subject

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    path = folder / f"{name}.nii.gz"

    require(
        not path.exists(),
        f"신규 결과 파일 중복: {path}"
    )

    arr = arr.astype(
        dtype,
        copy=False
    )

    header = ref.header.copy()

    header.set_data_dtype(dtype)

    header.set_slope_inter(
        1.0,
        0.0
    )

    image = nib.Nifti1Image(
        arr,
        ref.affine,
        header=header
    )

    image.set_qform(
        ref.affine,
        code=1
    )

    image.set_sform(
        ref.affine,
        code=1
    )

    nib.save(
        image,
        str(path)
    )

    loaded = nib.load(
        str(path)
    )

    require(
        loaded.shape == ref.shape
        and np.allclose(
            loaded.affine,
            ref.affine,
            atol=1e-4,
            rtol=0
        ),
        "저장 결과 격자 불일치"
    )

    check = np.asarray(
        loaded.dataobj
    )

    require(
        np.array_equal(
            arr,
            check,
            equal_nan=True
        ),
        f"NIfTI 저장값 불일치: {name}"
    )

    nifti_records.append({
        "환자": subject,
        "역할": name,
        "경로": str(path),
        "dtype": str(arr.dtype),
        "SHA256": sha256_file(path),
        "저장값재현": True
    })

    del image, loaded, check

    return path


# =============================================================================
# 12. QC 이미지 생성 함수
# =============================================================================

qc_records = []

# 중요:
# NaN을 색상 범위 아래 값으로 바꾸지 않는다.
# 관측 불가 영역은 별도 회색 표시로 관리한다.
# score=0인 영역과 NaN인 영역을 명확히 구분한다.

HEAT_CMAP = plt.get_cmap(
    "inferno"
).copy()

HEAT_CMAP.set_bad(
    (0, 0, 0, 0)
)

UNKNOWN_CMAP = ListedColormap(
    ["#858b94"]
)

UNKNOWN_CMAP.set_bad(
    (0, 0, 0, 0)
)


def canonical_view(arr, img):

    current_ornt = (
        nib.orientations.io_orientation(
            img.affine
        )
    )

    target_ornt = (
        nib.orientations.axcodes2ornt(
            ("R", "A", "S")
        )
    )

    transform = (
        nib.orientations.ornt_transform(
            current_ornt,
            target_ornt
        )
    )

    # 시각화 전용 축 순서 변경
    # interpolation / resampling 없음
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


def contour(ax, arr, color, width=0.8):

    arr = np.asarray(arr)

    if arr.any() and not arr.all():

        ax.contour(
            arr.astype(np.uint8),
            levels=[0.5],
            colors=[color],
            linewidths=width,
            origin="lower"
        )


def choose_slices(brain, axis):

    other = tuple(
        i for i in range(3)
        if i != axis
    )

    counts = brain.sum(axis=other)

    require(
        counts.max() > 0,
        "QC 단면 선택 실패"
    )

    # 아주 작은 최외곽 단면 제외
    active = np.flatnonzero(
        counts >= max(
            1,
            counts.max() * 0.05
        )
    )

    require(
        active.size > 0,
        "QC 유효 단면 없음"
    )

    idx = np.quantile(
        active,
        [0.1, 0.3, 0.5, 0.7, 0.9]
    )

    return sorted(
        set(
            int(round(x))
            for x in idx
        )
    )


def save_qc(
    subject,
    ref,
    ct,
    old,
    brain,
    atlas,
    geometry,
    dynamic,
    observation,
    valid_count,
    score
):

    arrays = {
        "ct": ct,
        "old": old,
        "brain": brain,
        "atlas": atlas,
        "geometry": geometry,
        "dynamic": dynamic,
        "observation": observation,
        "count": valid_count,
        "score": score
    }

    arr = {
        key: canonical_view(value, ref)

        for key, value in arrays.items()
    }

    spacing = nib.affines.voxel_sizes(
        nib.as_closest_canonical(
            ref
        ).affine
    )

    for axis, axis_name in [
        (0, "Sagittal"),
        (1, "Coronal"),
        (2, "Axial")
    ]:

        indices = choose_slices(
            arr["brain"],
            axis
        )

        # 기존 오류 사례 추가 검토
        if (
            subject == "sub-stroke0094"
            and axis_name == "Axial"
            and arr["brain"].shape[2] > 54
        ):

            indices = sorted(
                set(indices + [54])
            )

        fig, axes = plt.subplots(
            len(indices),
            7,
            figsize=(19, 2.8 * len(indices)),
            squeeze=False
        )

        names = [
            "NCCT",
            "Original 250",
            "HD-CTBET",
            "CTP candidates",
            "Observation intersection",
            "Evaluable maps (0-4)",
            "Relative abnormality"
        ]

        for j, title in enumerate(names):

            axes[0, j].set_title(
                title,
                fontsize=10
            )

        remaining_axes = [
            i for i in range(3)
            if i != axis
        ]

        aspect = (
            spacing[remaining_axes[1]]
            / spacing[remaining_axes[0]]
        )

        for i, idx in enumerate(indices):

            sl = {
                k: slice_2d(v, axis, idx)

                for k, v in arr.items()
            }

            for j in range(7):

                ax = axes[i, j]

                ax.imshow(
                    sl["ct"],
                    cmap="gray",
                    vmin=0,
                    vmax=100,
                    origin="lower",
                    aspect=aspect,
                    interpolation="nearest"
                )

                ax.axis("off")

            axes[i, 0].text(
                0.02,
                0.02,
                f"Slice {idx}",
                transform=axes[i, 0].transAxes,
                color="white",
                fontsize=8
            )

            contour(
                axes[i, 1],
                sl["old"],
                "lime"
            )

            contour(
                axes[i, 2],
                sl["brain"],
                "lime"
            )

            contour(
                axes[i, 2],
                sl["atlas"],
                "cyan",
                0.5
            )

            contour(
                axes[i, 3],
                sl["geometry"],
                "cyan"
            )

            contour(
                axes[i, 3],
                sl["dynamic"],
                "magenta"
            )

            contour(
                axes[i, 4],
                sl["observation"],
                "#00e5b0"
            )

            # 평가 가능 지도 수가 0인 위치는 회색
            unknown = (
                sl["brain"]
                & (sl["count"] == 0)
            )

            unknown_overlay = np.ma.masked_where(
                ~unknown,
                np.ones(
                    unknown.shape,
                    dtype=np.float32
                )
            )

            for j in [5, 6]:

                axes[i, j].imshow(
                    unknown_overlay,
                    cmap=UNKNOWN_CMAP,
                    vmin=0,
                    vmax=1,
                    alpha=0.45,
                    origin="lower",
                    aspect=aspect,
                    interpolation="nearest"
                )

            count_overlay = np.ma.masked_where(
                sl["count"] == 0,
                sl["count"]
            )

            axes[i, 5].imshow(
                count_overlay,
                cmap="viridis",
                vmin=1,
                vmax=4,
                alpha=0.65,
                origin="lower",
                aspect=aspect,
                interpolation="nearest"
            )

            # 양수 이상 점수만 heat overlay
            # NaN 및 0은 색상 표시 대상에서 제외
            heat = np.ma.masked_where(
                ~np.isfinite(sl["score"])
                | (sl["score"] <= 0),
                sl["score"]
            )

            axes[i, 6].imshow(
                heat,
                cmap=HEAT_CMAP,
                vmin=0,
                vmax=1,
                alpha=0.70,
                origin="lower",
                aspect=aspect,
                interpolation="nearest"
            )

            # 실제 표시 대상이 관측 후보 밖에 없는지 검사
            visible_heat = (
                ~np.ma.getmaskarray(heat)
            )

            outside_heat = int(
                (
                    visible_heat
                    & ~sl["observation"]
                ).sum()
            )

            unknown_heat = int(
                (
                    visible_heat
                    & (sl["count"] == 0)
                ).sum()
            )

            require(
                outside_heat == 0
                and unknown_heat == 0,
                f"{subject} {axis_name} {idx}: "
                "QC 색상 표시 영역 오류"
            )

            qc_records.append({
                "환자": subject,
                "방향": axis_name,
                "단면": idx,
                "관측후보밖heatvoxel수": outside_heat,
                "평가불가heatvoxel수": unknown_heat,
                "색상검증": True
            })

        fig.suptitle(
            f"{subject} | {axis_name} | RAS+\n"
            "HD-CTBET perfusion reconstruction "
            "- exploratory, not clinical core/penumbra",
            fontsize=13
        )

        legend = [
            Patch(
                color="lime",
                label="Brain candidate"
            ),
            Patch(
                color="cyan",
                label="Arterial atlas / geometry"
            ),
            Patch(
                color="magenta",
                label="Dynamic candidate"
            ),
            Patch(
                color="#00e5b0",
                label="Observation intersection"
            ),
            Patch(
                color="#858b94",
                label="Unknown / no evaluable maps"
            )
        ]

        fig.legend(
            handles=legend,
            loc="lower center",
            ncol=3,
            fontsize=9
        )

        fig.tight_layout(
            rect=[0, 0.05, 1, 0.94]
        )

        path = QC_DIR / (
            f"{subject}_{axis_name}_relative_perfusion_QC.png"
        )

        fig.savefig(
            path,
            dpi=130,
            bbox_inches="tight"
        )

        plt.close(fig)

    del arr, arrays


# =============================================================================
# 13. 결과 기록 준비
# =============================================================================

patient_rows = []
coverage_rows = []
value_rows = []
validity_rows = []
relative_rows = []
score_rows = []
roi_rows = []
old_new_rows = []
unknown_rows = []
error_rows = []

protected_files = [
    SPLIT_FILE,
    FOLD_FILE,
    FULL / "13_최종검증요약.json",
    FULL_MASK_FILE,
    FULL_PATIENT_FILE,
    COVERAGE_FILE,
    OLD_MASK_FILE
]

protected_hashes = {
    str(p): sha256_file(p)
    for p in protected_files
}

config = {
    "STEP": STEP,
    "코드버전": CODE_VERSION,
    "FULL폴더": str(FULL),
    "기존27_90폴더": str(OLD90),
    "CTP후보폴더": str(COVERAGE_DIR),
    "기존정책폴더": str(POLICY_DIR),
    "개발군수": 71,
    "보관군수": 18,
    "관측정책": POLICIES,
    "주관측정책": PRIMARY_POLICY,
    "유효값정책": VALIDITY_POLICIES,
    "주유효값정책": PRIMARY_VALIDITY,
    "분위수수준": LEVELS,
    "이상방향": DIRECTION,
    "최소참조voxel수": MIN_REFERENCE_VOXELS,
    "관류물리단위확정": False,
    "임상임계값사용": False,
    "실제CTP관측범위확정": False,
    "HDCTBET원본수정": False,
    "최종학습마스크승인": False,
    "최종병변정답사용": False,
    "팀원모델통합": False,
    "신규모델학습": False
}

save_json(
    config,
    "00_실행설정.json"
)


# =============================================================================
# 14. 개발군 환자별 관류 분석
# =============================================================================

print("\n[6] 개발군 71명 관류 분석 시작")

for index, subject in enumerate(
    sorted(dev),
    start=1
):

    print("\n" + "-" * 90)
    print(f"[{index}/71] {subject}")

    try:

        paths = manifest[subject]

        ref, ct = load_image(
            paths["NCCT"],
            subject,
            "NCCT"
        )

        require(
            np.isfinite(ct).all(),
            "NCCT 비유한 값 발견"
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
            "voxel 부피 계산 오류"
        )

        # ---------------------------------------------------------------------
        # 14-1. 기존 및 신규 뇌 마스크
        # ---------------------------------------------------------------------

        brain = load_binary(
            paths["HDCTBET"],
            subject,
            "HDCTBET",
            ref
        )

        old = load_binary(
            paths["OLD250"],
            subject,
            "OLD250",
            ref
        )

        require(
            brain.any() and old.any(),
            "빈 뇌 분석 마스크"
        )

        _, atlas = load_image(
            paths["ATLAS"],
            subject,
            "ATLAS",
            ref
        )

        _, bna = load_image(
            paths["Brainnetome"],
            subject,
            "Brainnetome",
            ref
        )

        for name, label_arr in [
            ("ATLAS", atlas),
            ("Brainnetome", bna)
        ]:

            require(
                np.isfinite(label_arr).all()
                and (label_arr >= 0).all()
                and np.array_equal(
                    label_arr,
                    np.rint(label_arr)
                ),
                f"{name}: Atlas 라벨 값 오류"
            )

        brain_n = int(brain.sum())
        old_n = int(old.sum())

        high_hu_n = int(
            (brain & (ct >= 250)).sum()
        )

        # ---------------------------------------------------------------------
        # 14-2. 기존 CTP 관측 후보 검증
        # ---------------------------------------------------------------------

        geometry = load_binary(
            paths["GEOMETRY"],
            subject,
            "GEOMETRY",
            ref
        )

        dynamic = load_binary(
            paths["DYNAMIC"],
            subject,
            "DYNAMIC",
            ref
        )

        recorded_intersection = load_binary(
            paths["INTERSECTION"],
            subject,
            "INTERSECTION",
            ref
        )

        intersection = geometry & dynamic

        require(
            np.array_equal(
                intersection,
                recorded_intersection
            ),
            "기존 intersection 후보 재현 불일치"
        )

        domains = {
            "NO_COVERAGE_RESTRICTION": brain,
            "INTERSECTION": brain & intersection,
            "DYNAMIC": brain & dynamic,
            "GEOMETRY": brain & geometry
        }

        primary_domain = domains[
            PRIMARY_POLICY
        ]

        require(
            all(
                not (domain & ~brain).any()

                for domain in domains.values()
            ),
            "뇌 마스크 외 분석 영역 발생"
        )

        for policy, domain in domains.items():

            n = int(domain.sum())

            coverage_rows.append({
                "환자": subject,
                "관측정책": policy,
                "뇌전체voxel수": brain_n,
                "관측후보voxel수": n,
                "관측후보부피_mL": n * voxel_ml,
                "뇌중관측후보비율_pct": pct(
                    n,
                    brain_n
                ),
                "미관측후보부피_mL": (
                    (brain_n - n) * voxel_ml
                )
            })

        added = brain & ~old
        removed = old & ~brain

        old_new_rows.append({
            "환자": subject,

            "기존250부피_mL": old_n * voxel_ml,

            "신규HDCTBET부피_mL": brain_n * voxel_ml,

            "기존신규Dice": dice(old, brain),

            "신규추가부피_mL": int(
                added.sum()
            ) * voxel_ml,

            "신규제외부피_mL": int(
                removed.sum()
            ) * voxel_ml,

            "기존마스크내관측교집합부피_mL": int(
                (old & intersection).sum()
            ) * voxel_ml,

            "신규마스크내관측교집합부피_mL": int(
                primary_domain.sum()
            ) * voxel_ml,

            "추가영역중관측교집합부피_mL": int(
                (added & intersection).sum()
            ) * voxel_ml,

            "제외영역중관측교집합부피_mL": int(
                (removed & intersection).sum()
            ) * voxel_ml
        })

        # ---------------------------------------------------------------------
        # 14-3. 관류지도 준비
        # ---------------------------------------------------------------------

        perfusion = {}

        for k in MAPS:

            _, arr = load_image(
                paths[k],
                subject,
                k,
                ref
            )

            perfusion[k] = arr

            regions = {
                "BRAIN": brain,
                "INTERSECTION": primary_domain,
                "DYNAMIC_ONLY": (
                    brain & dynamic & ~geometry
                ),
                "GEOMETRY_ONLY": (
                    brain & geometry & ~dynamic
                ),
                "OUTSIDE_BOTH": (
                    brain & ~geometry & ~dynamic
                )
            }

            for region_name, region in regions.items():

                value_rows.append({
                    "환자": subject,
                    "관류지도": k,
                    "분석영역": region_name,
                    **value_statistics(
                        arr,
                        region
                    )
                })

            print(
                "관류지도 로딩 완료:",
                k
            )

        # ---------------------------------------------------------------------
        # 14-4. 관측 후보별 / 유효값 정책별 비교
        # ---------------------------------------------------------------------

        for policy, domain in domains.items():

            for k in MAPS:

                arr = perfusion[k]

                for vp in VALIDITY_POLICIES:

                    valid = validity_mask(
                        arr,
                        domain,
                        vp
                    )

                    validity_rows.append({
                        "환자": subject,
                        "관측정책": policy,
                        "관류지도": k,
                        "유효값정책": vp,
                        "관측후보voxel수": int(
                            domain.sum()
                        ),
                        "유효voxel수": int(
                            valid.sum()
                        ),
                        "유효부피_mL": int(
                            valid.sum()
                        ) * voxel_ml,
                        "관측후보중유효비율_pct": pct(
                            int(valid.sum()),
                            int(domain.sum())
                        ),
                        "뇌전체중유효비율_pct": pct(
                            int(valid.sum()),
                            brain_n
                        )
                    })

                    del valid

        # ---------------------------------------------------------------------
        # 14-5. 동일한 유효값 정책으로
        # 관측 후보별 상대 이상 영역 계산
        # ---------------------------------------------------------------------

        primary_score = None
        primary_valid_count = None
        primary_abnormal_count = None

        primary_map_masks = {}

        for policy, domain in domains.items():

            for level_name, fraction in LEVELS.items():

                valid_count = np.zeros(
                    ref.shape,
                    dtype=np.uint8
                )

                abnormal_count = np.zeros(
                    ref.shape,
                    dtype=np.uint8
                )

                for k in MAPS:

                    arr = perfusion[k]

                    valid = validity_mask(
                        arr,
                        domain,
                        PRIMARY_VALIDITY
                    )

                    abnormal, threshold, status = (
                        relative_abnormality(
                            arr,
                            valid,
                            k,
                            fraction
                        )
                    )

                    effective_valid = (
                        valid

                        if status == "EVALUABLE"

                        else np.zeros(
                            ref.shape,
                            dtype=bool
                        )
                    )

                    valid_count += (
                        effective_valid.astype(
                            np.uint8
                        )
                    )

                    abnormal_count += (
                        abnormal.astype(
                            np.uint8
                        )
                    )

                    valid_n = int(
                        effective_valid.sum()
                    )

                    abnormal_n = int(
                        abnormal.sum()
                    )

                    relative_rows.append({
                        "환자": subject,
                        "관측정책": policy,
                        "유효값정책": PRIMARY_VALIDITY,
                        "상대수준": level_name,
                        "관류지도": k,
                        "방향": DIRECTION[k],
                        "분위수비율": fraction,
                        "상대임계값": threshold,
                        "원시유효voxel수": int(
                            valid.sum()
                        ),
                        "평가가능voxel수": valid_n,
                        "이상후보voxel수": abnormal_n,
                        "이상후보부피_mL": (
                            abnormal_n * voxel_ml
                        ),
                        "평가가능중이상비율_pct": pct(
                            abnormal_n,
                            valid_n
                        ),
                        "평가상태": status
                    })

                    if (
                        policy == PRIMARY_POLICY
                        and level_name == "PRIMARY"
                    ):

                        primary_map_masks[k] = {
                            "valid": effective_valid.copy(),
                            "abnormal": abnormal.copy()
                        }

                    del valid, abnormal
                    del effective_valid

                score = score_from_counts(
                    valid_count,
                    abnormal_count
                )

                outside_valid = int(
                    (
                        (valid_count > 0)
                        & ~domain
                    ).sum()
                )

                outside_score = int(
                    (
                        np.isfinite(score)
                        & ~domain
                    ).sum()
                )

                unknown_finite = int(
                    (
                        (valid_count == 0)
                        & np.isfinite(score)
                    ).sum()
                )

                require(
                    outside_valid == 0
                    and outside_score == 0
                    and unknown_finite == 0,
                    "관측 후보 외부 점수 생성 오류"
                )

                evaluable = valid_count > 0

                positive = (
                    evaluable
                    & (score > 0)
                )

                complete = valid_count == 4

                score_rows.append({
                    "환자": subject,
                    "관측정책": policy,
                    "상대수준": level_name,
                    "평가가능voxel수": int(
                        evaluable.sum()
                    ),
                    "4지도평가가능voxel수": int(
                        complete.sum()
                    ),
                    "이상1개이상voxel수": int(
                        positive.sum()
                    ),
                    "이상1개이상부피_mL": int(
                        positive.sum()
                    ) * voxel_ml,
                    "뇌중평가가능비율_pct": pct(
                        int(evaluable.sum()),
                        brain_n
                    ),
                    "관측후보중평가가능비율_pct": pct(
                        int(evaluable.sum()),
                        int(domain.sum())
                    ),
                    "평균이상점수": (
                        float(
                            score[evaluable].mean()
                        )

                        if evaluable.any()
                        else None
                    ),
                    "뇌내평가불가부피_mL": int(
                        (brain & ~evaluable).sum()
                    ) * voxel_ml,
                    "관측후보밖유효voxel수": outside_valid,
                    "관측후보밖점수voxel수": outside_score,
                    "평가불가유한점수voxel수": unknown_finite
                })

                if (
                    policy == PRIMARY_POLICY
                    and level_name == "PRIMARY"
                ):

                    primary_score = score

                    primary_valid_count = valid_count

                    primary_abnormal_count = abnormal_count

                else:

                    if SAVE_SENSITIVITY_NIFTI:

                        save_nifti(
                            score,
                            ref,
                            subject,
                            f"{policy}_{level_name}_score",
                            np.float32
                        )

                    del score
                    del valid_count, abnormal_count

                del evaluable, positive, complete

        require(
            primary_score is not None
            and primary_valid_count is not None
            and primary_abnormal_count is not None,
            "주 관류 분석 결과 없음"
        )

        # ---------------------------------------------------------------------
        # 14-6. 주 분석의 유효값 정책 민감도
        # ---------------------------------------------------------------------

        for vp in [
            "FINITE_ONLY",
            "POSITIVE_EXCLUDING_SPECIAL"
        ]:

            vc = np.zeros(
                ref.shape,
                dtype=np.uint8
            )

            ac = np.zeros(
                ref.shape,
                dtype=np.uint8
            )

            for k in MAPS:

                vm = validity_mask(
                    perfusion[k],
                    primary_domain,
                    vp
                )

                ab, threshold, status = (
                    relative_abnormality(
                        perfusion[k],
                        vm,
                        k,
                        LEVELS["PRIMARY"]
                    )
                )

                if status != "EVALUABLE":

                    vm = np.zeros(
                        ref.shape,
                        dtype=bool
                    )

                vc += vm.astype(np.uint8)
                ac += ab.astype(np.uint8)

                relative_rows.append({
                    "환자": subject,
                    "관측정책": PRIMARY_POLICY,
                    "유효값정책": vp,
                    "상대수준": "PRIMARY",
                    "관류지도": k,
                    "방향": DIRECTION[k],
                    "분위수비율": LEVELS["PRIMARY"],
                    "상대임계값": threshold,
                    "원시유효voxel수": None,
                    "평가가능voxel수": int(
                        vm.sum()
                    ),
                    "이상후보voxel수": int(
                        ab.sum()
                    ),
                    "이상후보부피_mL": int(
                        ab.sum()
                    ) * voxel_ml,
                    "평가가능중이상비율_pct": pct(
                        int(ab.sum()),
                        int(vm.sum())
                    ),
                    "평가상태": status
                })

                del vm, ab

            sensitivity_score = score_from_counts(
                vc,
                ac
            )

            common = (
                np.isfinite(primary_score)
                & np.isfinite(sensitivity_score)
            )

            current_positive = (
                np.isfinite(sensitivity_score)
                & (sensitivity_score > 0)
            )

            baseline_positive = (
                np.isfinite(primary_score)
                & (primary_score > 0)
            )

            score_rows.append({
                "환자": subject,
                "관측정책": (
                    f"{PRIMARY_POLICY}_{vp}"
                ),
                "상대수준": "PRIMARY",
                "평가가능voxel수": int(
                    (vc > 0).sum()
                ),
                "4지도평가가능voxel수": int(
                    (vc == 4).sum()
                ),
                "이상1개이상voxel수": int(
                    current_positive.sum()
                ),
                "이상1개이상부피_mL": int(
                    current_positive.sum()
                ) * voxel_ml,
                "주정책과공통평가voxel수": int(
                    common.sum()
                ),
                "공통영역평균점수차이": (
                    float(
                        np.abs(
                            primary_score[common]
                            - sensitivity_score[common]
                        ).mean()
                    )

                    if common.any()
                    else None
                ),
                "공통영역이상후보Dice": dice(
                    baseline_positive & common,
                    current_positive & common
                ),
                "관측후보밖점수voxel수": int(
                    (
                        np.isfinite(sensitivity_score)
                        & ~primary_domain
                    ).sum()
                ),
                "평가불가유한점수voxel수": int(
                    (
                        np.isfinite(sensitivity_score)
                        & (vc == 0)
                    ).sum()
                )
            })

            require(
                not (
                    np.isfinite(sensitivity_score)
                    & ~primary_domain
                ).any(),
                "민감도 정책 관측 외부 점수"
            )

            del vc, ac, sensitivity_score
            del common, current_positive
            del baseline_positive

        # ---------------------------------------------------------------------
        # 14-7. 관측 불가 영역 분리
        # ---------------------------------------------------------------------

        evaluable = primary_valid_count > 0

        unknown = (
            brain & ~evaluable
        )

        outside_observation = (
            brain & ~primary_domain
        )

        invalid_inside_observation = (
            primary_domain & ~evaluable
        )

        require(
            np.array_equal(
                unknown,
                outside_observation
                | invalid_inside_observation
            ),
            "Unknown 영역 구성 불일치"
        )

        require(
            not (
                np.isfinite(primary_score)
                & unknown
            ).any(),
            "Unknown 영역에 유한 이상 점수 존재"
        )

        require(
            not (
                unknown & evaluable
            ).any(),
            "Unknown과 평가 가능 영역 중복"
        )

        unknown_rows.append({
            "환자": subject,
            "뇌전체voxel수": brain_n,
            "평가가능voxel수": int(
                evaluable.sum()
            ),
            "Unknownvoxel수": int(
                unknown.sum()
            ),
            "관측후보밖voxel수": int(
                outside_observation.sum()
            ),
            "관측후보내평가불가voxel수": int(
                invalid_inside_observation.sum()
            ),
            "Unknown부피_mL": int(
                unknown.sum()
            ) * voxel_ml,
            "Unknown비율_pct": pct(
                int(unknown.sum()),
                brain_n
            ),
            "Unknown유한점수voxel수": int(
                (
                    unknown
                    & np.isfinite(primary_score)
                ).sum()
            )
        })

        # ---------------------------------------------------------------------
        # 14-8. Atlas별 ROI 관류 특징
        #
        # 전체 ROI를 분모로 유지한다.
        # 미관측 영역을 정상값으로 처리하지 않는다.
        # ---------------------------------------------------------------------

        for atlas_name, labels in [
            ("ARTERIAL", atlas),
            ("BRAINNETOME", bna)
        ]:

            # bincount를 이용하여 ROI마다
            # 전체 3D 영상을 반복 순회하지 않는다.
            label = labels.astype(
                np.int32,
                copy=False
            ).reshape(-1)

            max_label = int(label.max())

            require(
                max_label <= 10000,
                f"비정상 Atlas 라벨: {max_label}"
            )

            total = np.bincount(
                label,
                minlength=max_label + 1
            )

            in_brain = np.bincount(
                label[brain.reshape(-1)],
                minlength=max_label + 1
            )

            observed = np.bincount(
                label[
                    primary_domain.reshape(-1)
                ],
                minlength=max_label + 1
            )

            ev = np.bincount(
                label[evaluable.reshape(-1)],
                minlength=max_label + 1
            )

            flat_score = primary_score.reshape(-1)

            finite_score = np.isfinite(
                flat_score
            )

            score_sum = np.bincount(
                label[finite_score],
                weights=flat_score[finite_score],
                minlength=max_label + 1
            )

            positive_mask = (
                finite_score
                & (flat_score > 0)
            )

            positive_count = np.bincount(
                label[positive_mask],
                minlength=max_label + 1
            )

            roi_map_stats = {}

            for k in MAPS:

                vm = primary_map_masks[
                    k
                ]["valid"].reshape(-1)

                ab = primary_map_masks[
                    k
                ]["abnormal"].reshape(-1)

                values = perfusion[k].reshape(-1)

                n_valid = np.bincount(
                    label[vm],
                    minlength=max_label + 1
                )

                n_abnormal = np.bincount(
                    label[ab],
                    minlength=max_label + 1
                )

                sum_values = np.bincount(
                    label[vm],
                    weights=values[vm],
                    minlength=max_label + 1
                )

                roi_map_stats[k] = (
                    n_valid,
                    n_abnormal,
                    sum_values
                )

            for roi in np.flatnonzero(total):

                roi = int(roi)

                if roi == 0:
                    continue

                row = {
                    "환자": subject,
                    "validation_fold": int(
                        fold_map[subject]
                    ),
                    "Atlas종류": atlas_name,
                    "ROI라벨": roi,
                    "전체ROIvoxel수": int(
                        total[roi]
                    ),
                    "전체ROI부피_mL": (
                        int(total[roi])
                        * voxel_ml
                    ),
                    "뇌마스크포함voxel수": int(
                        in_brain[roi]
                    ),
                    "관측후보voxel수": int(
                        observed[roi]
                    ),
                    "평가가능voxel수": int(
                        ev[roi]
                    ),
                    "전체ROI중평가가능비율_pct": pct(
                        int(ev[roi]),
                        int(total[roi])
                    ),
                    "ROI평가가능영역평균이상점수": (
                        float(
                            score_sum[roi]
                            / ev[roi]
                        )

                        if ev[roi] else None
                    ),
                    "ROI평가가능중이상비율_pct": pct(
                        int(positive_count[roi]),
                        int(ev[roi])
                    ),
                    "ROI이상후보부피_mL": (
                        int(positive_count[roi])
                        * voxel_ml
                    ),
                    "ROI완전평가불가": (
                        ev[roi] == 0
                    )
                }

                for k in MAPS:

                    nv, na, sv = roi_map_stats[k]

                    row[f"{k}_유효voxel수"] = (
                        int(nv[roi])
                    )

                    row[f"{k}_평균"] = (
                        float(
                            sv[roi] / nv[roi]
                        )

                        if nv[roi] else None
                    )

                    row[f"{k}_이상비율_pct"] = pct(
                        int(na[roi]),
                        int(nv[roi])
                    )

                roi_rows.append(row)

            del label, total, in_brain
            del observed, ev, flat_score
            del score_sum, finite_score
            del positive_mask, positive_count
            del roi_map_stats

        # ---------------------------------------------------------------------
        # 14-9. 주 분석 NIfTI 저장
        # ---------------------------------------------------------------------

        if SAVE_PRIMARY_NIFTI:

            output_masks = {
                "brain_domain_hdctbet": brain,

                "ctp_geometry_within_brain": (
                    brain & geometry
                ),

                "ctp_dynamic_within_brain": (
                    brain & dynamic
                ),

                "ctp_intersection_within_brain": (
                    primary_domain
                ),

                "perfusion_unknown": unknown,

                "outside_observation_candidate": (
                    outside_observation
                ),

                "invalid_inside_observation": (
                    invalid_inside_observation
                )
            }

            for name, arr in output_masks.items():

                save_nifti(
                    arr,
                    ref,
                    subject,
                    name,
                    np.uint8
                )

            for k in MAPS:

                save_nifti(
                    primary_map_masks[k]["valid"],
                    ref,
                    subject,
                    f"{k}_valid_PRIMARY",
                    np.uint8
                )

                save_nifti(
                    primary_map_masks[k]["abnormal"],
                    ref,
                    subject,
                    f"{k}_relative_abnormal_PRIMARY",
                    np.uint8
                )

            save_nifti(
                primary_valid_count,
                ref,
                subject,
                "valid_map_count_PRIMARY",
                np.uint8
            )

            save_nifti(
                primary_abnormal_count,
                ref,
                subject,
                "abnormal_map_count_PRIMARY",
                np.uint8
            )

            save_nifti(
                primary_score,
                ref,
                subject,
                "relative_abnormality_score_PRIMARY",
                np.float32
            )

            del output_masks

        # ---------------------------------------------------------------------
        # 14-10. QC 이미지 생성
        # ---------------------------------------------------------------------

        if (
            SAVE_ALL_QC
            or subject in PRIORITY_SUBJECTS
        ):

            save_qc(
                subject,
                ref,
                ct,
                old,
                brain,
                atlas > 0,
                geometry,
                dynamic,
                primary_domain,
                primary_valid_count,
                primary_score
            )

        # ---------------------------------------------------------------------
        # 14-11. 기존 0094 사례 안전성 검사
        # ---------------------------------------------------------------------

        if subject == "sub-stroke0094":

            can_score = canonical_view(
                primary_score,
                ref
            )

            can_count = canonical_view(
                primary_valid_count,
                ref
            )

            can_obs = canonical_view(
                primary_domain,
                ref
            )

            can_brain = canonical_view(
                brain,
                ref
            )

            require(
                can_score.shape[2] > 54,
                "0094 Axial Slice 54 확인 불가"
            )

            z = 54

            check_0094 = {
                "환자": subject,
                "방향": "Axial",
                "RAS단면": z,

                "뇌마스크voxel수": int(
                    can_brain[:, :, z].sum()
                ),

                "관측후보voxel수": int(
                    can_obs[:, :, z].sum()
                ),

                "평가가능voxel수": int(
                    (
                        can_count[:, :, z] > 0
                    ).sum()
                ),

                "유한점수voxel수": int(
                    np.isfinite(
                        can_score[:, :, z]
                    ).sum()
                ),

                "관측후보밖유한점수수": int(
                    (
                        np.isfinite(
                            can_score[:, :, z]
                        )
                        & ~can_obs[:, :, z]
                    ).sum()
                ),

                "분모0유한점수수": int(
                    (
                        np.isfinite(
                            can_score[:, :, z]
                        )
                        & (
                            can_count[:, :, z] == 0
                        )
                    ).sum()
                )
            }

            check_0094["통과"] = (
                check_0094[
                    "관측후보밖유한점수수"
                ] == 0

                and check_0094[
                    "분모0유한점수수"
                ] == 0
            )

            save_json(
                check_0094,
                "12_0094_Slice54_오류재발방지검증.json"
            )

            require(
                check_0094["통과"],
                "0094 기존 오류 재발 가능성"
            )

            del can_score, can_count
            del can_obs, can_brain

        # ---------------------------------------------------------------------
        # 14-12. 환자별 요약 및 품질 경고 유지
        # ---------------------------------------------------------------------

        atlas_n = int(
            (atlas > 0).sum()
        )

        bna_n = int(
            (bna > 0).sum()
        )

        warning_source = quality_df.loc[
            subject
        ].to_dict()

        warning_count = warning_source.get(
            "품질경고수",
            None
        )

        patient_rows.append({
            "환자": subject,

            "validation_fold": int(
                fold_map[subject]
            ),

            "신규뇌마스크부피_mL": (
                brain_n * voxel_ml
            ),

            "동맥Atlas포함률_pct": pct(
                int(
                    (brain & (atlas > 0)).sum()
                ),
                atlas_n
            ),

            "Brainnetome포함률_pct": pct(
                int(
                    (brain & (bna > 0)).sum()
                ),
                bna_n
            ),

            "HU250이상비율_pct": pct(
                high_hu_n,
                brain_n
            ),

            "Geometry_Dynamic_Dice_뇌내": dice(
                brain & geometry,
                brain & dynamic
            ),

            "관측교집합부피_mL": int(
                primary_domain.sum()
            ) * voxel_ml,

            "뇌중관측교집합비율_pct": pct(
                int(primary_domain.sum()),
                brain_n
            ),

            "평가가능부피_mL": int(
                evaluable.sum()
            ) * voxel_ml,

            "뇌중평가가능비율_pct": pct(
                int(evaluable.sum()),
                brain_n
            ),

            "Unknown부피_mL": int(
                unknown.sum()
            ) * voxel_ml,

            "뇌중Unknown비율_pct": pct(
                int(unknown.sum()),
                brain_n
            ),

            "4지도평가가능비율_pct": pct(
                int(
                    (primary_valid_count == 4).sum()
                ),
                brain_n
            ),

            "관측후보밖유한점수수": int(
                (
                    np.isfinite(primary_score)
                    & ~primary_domain
                ).sum()
            ),

            "분모0유한점수수": int(
                (
                    np.isfinite(primary_score)
                    & (primary_valid_count == 0)
                ).sum()
            ),

            "기존품질경고수": warning_count,

            "기존QC주의사항유지": True,

            "우선시각검토대상": (
                subject in PRIORITY_SUBJECTS
            ),

            "최종학습마스크승인": False,

            "처리상태": "SUCCESS"
        })

        print(
            "신규 뇌 부피:",
            round(brain_n * voxel_ml, 2),
            "mL"
        )

        print(
            "뇌 중 CTP 관측 교집합:",
            pct(
                int(primary_domain.sum()),
                brain_n
            ),
            "%"
        )

        print(
            "평가 가능 부피:",
            round(
                int(evaluable.sum()) * voxel_ml,
                2
            ),
            "mL"
        )

        print(
            "Unknown 부피:",
            round(
                int(unknown.sum()) * voxel_ml,
                2
            ),
            "mL"
        )

        print("관측 외부 유한 점수: 0")
        print("분모 0 유한 점수: 0")
        print("환자 처리: SUCCESS")

        del ref, ct, brain, old
        del atlas, bna
        del geometry, dynamic
        del recorded_intersection
        del intersection, domains
        del primary_domain
        del perfusion
        del primary_map_masks
        del primary_score
        del primary_valid_count
        del primary_abnormal_count
        del evaluable, unknown
        del outside_observation
        del invalid_inside_observation
        del added, removed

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
                "메모리 오류 발생. "
                "후속 환자 처리 중단."
            )

            break

    finally:

        plt.close("all")

        gc.collect()

        save_csv(
            patient_rows,
            "04_환자별_관류분석결과_진행중.csv"
        )

        save_csv(
            error_rows,
            "20_처리오류.csv",
            columns=[
                "환자",
                "오류",
                "상세"
            ]
        )


# =============================================================================
# 15. 전체 정량 분석 결과 저장
# =============================================================================

print("\n[7] 전체 분석 결과 저장")

save_csv(
    patient_rows,
    "04_환자별_관류분석결과.csv"
)

save_csv(
    grid_rows,
    "05_영상격자검증.csv"
)

save_csv(
    coverage_rows,
    "06_관측후보별_분포.csv"
)

save_csv(
    value_rows,
    "07_관류지도별_값분포.csv"
)

save_csv(
    validity_rows,
    "08_유효값정책별_비교.csv"
)

save_csv(
    relative_rows,
    "09_상대관류이상후보_분석.csv"
)

save_csv(
    score_rows,
    "10_통합관류이상점수_분석.csv"
)

save_csv(
    old_new_rows,
    "11_기존신규마스크_관측범위비교.csv"
)

save_csv(
    unknown_rows,
    "13_Unknown영역_분포.csv"
)

save_csv(
    roi_rows,
    "14_ROI별_관류특징_탐색자료.csv"
)

save_csv(
    nifti_records,
    "15_생성NIfTI_저장경로.csv"
)

save_csv(
    qc_records,
    "16_QC색상표시_안전성검증.csv"
)

save_csv(
    [
        {
            "환자": subject,
            **quality_df.loc[
                subject
            ].to_dict()
        }

        for subject in sorted(dev)
    ],
    "17_기존HDCTBET_품질경고보존.csv"
)


# =============================================================================
# 16. 기존 입력 자료 보존 및 접근 감사
# =============================================================================

print("\n[8] 기존 입력 자료 보존 검증")

preservation_rows = []

for key, record in input_hashes.items():

    subject, role = key

    p = Path(record["경로"])

    actual = tracked_hash(
        p,
        subject,
        role,
        "POST_EXECUTION_SHA256"
    )

    preservation_rows.append({
        "환자": subject,
        "역할": role,
        "경로": str(p),
        "기존SHA256": record["SHA256"],
        "현재SHA256": actual,
        "변경없음": (
            record["SHA256"] == actual
        )
    })

for path_string, before in protected_hashes.items():

    p = Path(path_string)

    after = sha256_file(p)

    preservation_rows.append({
        "환자": None,
        "역할": "기존분할및결과기록",
        "경로": path_string,
        "기존SHA256": before,
        "현재SHA256": after,
        "변경없음": before == after
    })

save_csv(
    preservation_rows,
    "18_입력자료_SHA256보존검증.csv"
)

save_csv(
    access_log,
    "19_실제영상접근기록.csv"
)

unchanged = all(
    row["변경없음"]
    for row in preservation_rows
)

holdout_access = sum(
    row["환자"] in holdout
    for row in access_log
)

outside_access = sum(
    row["환자"] not in dev
    for row in access_log
)

forbidden_access = sum(
    any(
        token in row["경로"].lower()
        for token in FORBIDDEN
    )
    or row["역할"] not in ALLOWED_ROLES

    for row in access_log
)

voxel_access = [
    row for row in access_log

    if row["접근종류"]
    == "NIFTI_HEADER_VOXEL_READ"
]

actual_pairs = [
    (row["환자"], row["역할"])
    for row in voxel_access
]

expected_pairs = {
    (s, role)

    for s in dev
    for role in ALLOWED_ROLES
}

access_ok = (
    holdout_access == 0
    and outside_access == 0
    and forbidden_access == 0
    and len(actual_pairs) == len(expected_pairs)
    and set(actual_pairs) == expected_pairs
)

print("입력 자료 변경 없음:", unchanged)
print("보관군 접근:", holdout_access)
print("금지 역할/영상 접근:", forbidden_access)
print("영상 로딩 기록:", len(voxel_access))


# =============================================================================
# 17. 정책별 종합 통계
# =============================================================================

print("\n[9] 관측 및 상대 이상 정책별 종합 분석")

coverage_summary = []
relative_summary = []
validity_summary = []

if coverage_rows:

    df = pd.DataFrame(coverage_rows)

    for policy, group in df.groupby(
        "관측정책"
    ):

        x = group[
            "뇌중관측후보비율_pct"
        ].dropna()

        coverage_summary.append({
            "관측정책": policy,
            "환자수": len(group),
            "평균관측후보비율_pct": (
                float(x.mean()) if len(x) else None
            ),
            "중앙관측후보비율_pct": (
                float(x.median()) if len(x) else None
            ),
            "최소관측후보비율_pct": (
                float(x.min()) if len(x) else None
            ),
            "평균관측후보부피_mL": float(
                group[
                    "관측후보부피_mL"
                ].mean()
            )
        })

if relative_rows:

    df = pd.DataFrame(relative_rows)

    for keys, group in df.groupby(
        [
            "관측정책",
            "유효값정책",
            "상대수준",
            "관류지도"
        ]
    ):

        evaluable_group = group.loc[
            group["평가상태"] == "EVALUABLE"
        ]

        relative_summary.append({
            "관측정책": keys[0],
            "유효값정책": keys[1],
            "상대수준": keys[2],
            "관류지도": keys[3],
            "환자수": len(group),
            "평가가능환자수": len(
                evaluable_group
            ),
            "평균이상후보부피_mL": mean_or_none(
                evaluable_group[
                    "이상후보부피_mL"
                ].tolist()
            ),
            "평균이상후보비율_pct": mean_or_none(
                evaluable_group[
                    "평가가능중이상비율_pct"
                ].tolist()
            )
        })

if validity_rows:

    df = pd.DataFrame(validity_rows)

    for keys, group in df.groupby(
        [
            "관측정책",
            "유효값정책",
            "관류지도"
        ]
    ):

        validity_summary.append({
            "관측정책": keys[0],
            "유효값정책": keys[1],
            "관류지도": keys[2],
            "환자수": len(group),
            "평균관측후보중유효비율_pct": mean_or_none(
                group[
                    "관측후보중유효비율_pct"
                ].tolist()
            ),
            "평균뇌중유효비율_pct": mean_or_none(
                group[
                    "뇌전체중유효비율_pct"
                ].tolist()
            )
        })

save_csv(
    coverage_summary,
    "21_관측후보별_종합요약.csv"
)

save_csv(
    relative_summary,
    "22_상대관류이상후보_종합요약.csv"
)

save_csv(
    validity_summary,
    "23_유효값정책별_종합요약.csv"
)


# =============================================================================
# 18. 저장 결과 및 필수조건 검증
# =============================================================================

print("\n[10] 필수조건 최종 검증")

successful_subjects = {
    row["환자"]
    for row in patient_rows
}

expected_relative_rows = (
    71 * 4 * 3 * 4
    + 71 * 2 * 4
)

expected_score_rows = (
    71 * 4 * 3
    + 71 * 2
)

expected_validity_rows = (
    71 * 4 * 4 * 3
)

# 주 분석 저장:
# 영역 마스크 7개
# 지도별 유효/이상 마스크 8개
# 통합 count 및 score 3개
expected_primary_nifti = 71 * 18

qc_image_count = len(
    list(
        QC_DIR.glob("*.png")
    )
)

outside_scores = sum(
    row.get(
        "관측후보밖점수voxel수",
        0
    )

    for row in score_rows
)

unknown_scores = sum(
    row.get(
        "평가불가유한점수voxel수",
        0
    )

    for row in score_rows
)

outside_heat = sum(
    row[
        "관측후보밖heatvoxel수"
    ]

    for row in qc_records
)

unknown_heat = sum(
    row[
        "평가불가heatvoxel수"
    ]

    for row in qc_records
)

nifti_ok = (
    (
        not SAVE_PRIMARY_NIFTI
    )
    or (
        len(
            [
                row for row in nifti_records

                if row["역할"] in {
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
                }.union(
                    {
                        f"{k}_valid_PRIMARY"
                        for k in MAPS
                    }
                ).union(
                    {
                        f"{k}_relative_abnormal_PRIMARY"
                        for k in MAPS
                    }
                )
            ]
        ) == expected_primary_nifti
    )
)

check_0094_path = (
    OUT
    / "12_0094_Slice54_오류재발방지검증.json"
)

check_0094_ok = (
    check_0094_path.is_file()

    and read_json(
        check_0094_path
    ).get("통과") is True
)

conditions = [
    {
        "검증항목": "합성안전성검증",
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
        "검증항목": "관측정책행수",
        "통과": len(coverage_rows) == 71 * 4
    },
    {
        "검증항목": "유효값정책행수",
        "통과": (
            len(validity_rows)
            == expected_validity_rows
        )
    },
    {
        "검증항목": "상대이상후보행수",
        "통과": (
            len(relative_rows)
            == expected_relative_rows
        )
    },
    {
        "검증항목": "통합점수행수",
        "통과": (
            len(score_rows)
            == expected_score_rows
        )
    },
    {
        "검증항목": "입력영상격자검증",
        "통과": (
            len(grid_rows)
            == 71 * len(ALLOWED_ROLES)
        )
    },
    {
        "검증항목": "관측외부점수0건",
        "통과": outside_scores == 0
    },
    {
        "검증항목": "Unknown유한점수0건",
        "통과": unknown_scores == 0
    },
    {
        "검증항목": "관측외부heat0건",
        "통과": outside_heat == 0
    },
    {
        "검증항목": "Unknownheat0건",
        "통과": unknown_heat == 0
    },
    {
        "검증항목": "0094_Slice54_안전성",
        "통과": check_0094_ok
    },
    {
        "검증항목": "주분석NIfTI저장검증",
        "통과": nifti_ok
    },
    {
        "검증항목": "QC이미지수",
        "통과": (
            qc_image_count
            == (
                213 if SAVE_ALL_QC
                else len(
                    PRIORITY_SUBJECTS & dev
                ) * 3
            )
        )
    },
    {
        "검증항목": "입력자료보존",
        "통과": unchanged
    },
    {
        "검증항목": "영상접근제한",
        "통과": access_ok
    }
]

technical_ok = all(
    row["통과"]
    for row in conditions
)

save_csv(
    conditions,
    "24_최종필수조건검증.csv"
)

for row in conditions:

    print(
        "[PASS]" if row["통과"] else "[FAIL]",
        row["검증항목"]
    )


# =============================================================================
# 19. 후속 연구 정책 저장
# =============================================================================

next_policy = {
    "STEP": STEP,

    "analysis_status":
        "EXPLORATORY_CANDIDATE_ONLY",

    "brain_domain":
        "HDCTBET_UNMODIFIED",

    "primary_observation_candidate":
        PRIMARY_POLICY,

    "primary_validity":
        PRIMARY_VALIDITY,

    "actual_coverage_confirmed": False,

    "clinical_perfusion_thresholds_confirmed":
        False,

    "relative_score_is_infarction_probability":
        False,

    "unknown_as_normal": False,

    "unknown_as_abnormal": False,

    "invalid_values_replaced_with_zero": False,

    "use_atlas_as_hard_brain_exclusion": False,

    "whole_brain_training_hard_exclusion_by_ctp":
        False,

    "automatic_patient_exclusion": False,

    "final_training_mask_approved": False,

    "pretrained_data_independence_confirmed":
        False,

    "holdout_access_allowed": False,

    "team_model_integration": False,

    "model_training_approved": False,

    "STEP27_91_candidate_readiness":
        technical_ok,

    "STEP27_91_auto_execution": False,

    "next_step": (
        "27-91_REFERENCE_LESION_OVERLAP_AUDIT"
    ),

    "notes": [
        "상대 관류 이상 후보는 임상 core/penumbra가 아님",
        "환자 내부 분위수는 탐색적 상대 기준임",
        "관측 후보 밖은 Unknown으로 유지",
        "유효값이 없는 ROI 특징은 결측으로 유지",
        "기존 HD-CTBET 품질 경고 유지",
        "병변 정답을 이용해 전처리 임계값을 최적화하지 않음",
        "보관군은 최종 평가 전까지 접근 금지"
    ]
}

save_json(
    next_policy,
    "25_후속분석정책.json"
)


# =============================================================================
# 20. 최종 요약
# =============================================================================

summary = {

    "STEP": STEP,

    "코드버전": CODE_VERSION,

    "사용한HDCTBET_FULL폴더": str(FULL),

    "개발군수": len(dev),

    "보관군수": len(holdout),

    "검사성공환자수": len(patient_rows),

    "검사오류환자수": len(error_rows),

    "관측후보정책수": len(POLICIES),

    "관측후보비교행수": len(coverage_rows),

    "유효값정책비교행수": len(validity_rows),

    "상대관류이상후보행수": len(relative_rows),

    "통합관류이상점수행수": len(score_rows),

    "ROI특징행수": len(roi_rows),

    "신규뇌마스크평균부피_mL": mean_or_none([
        row["신규뇌마스크부피_mL"]
        for row in patient_rows
    ]),

    "평균동맥Atlas포함률_pct": mean_or_none([
        row["동맥Atlas포함률_pct"]
        for row in patient_rows
    ]),

    "평균Brainnetome포함률_pct": mean_or_none([
        row["Brainnetome포함률_pct"]
        for row in patient_rows
    ]),

    "평균뇌중관측교집합비율_pct":
        mean_or_none([
            row["뇌중관측교집합비율_pct"]
            for row in patient_rows
        ]),

    "평균뇌중평가가능비율_pct":
        mean_or_none([
            row["뇌중평가가능비율_pct"]
            for row in patient_rows
        ]),

    "평균뇌중Unknown비율_pct":
        mean_or_none([
            row["뇌중Unknown비율_pct"]
            for row in patient_rows
        ]),

    "평균4지도평가가능비율_pct":
        mean_or_none([
            row["4지도평가가능비율_pct"]
            for row in patient_rows
        ]),

    "평균Geometry_Dynamic_Dice":
        mean_or_none([
            row["Geometry_Dynamic_Dice_뇌내"]
            for row in patient_rows
        ]),

    "관측후보밖유한점수수":
        int(outside_scores),

    "평가불가유한점수수":
        int(unknown_scores),

    "관측후보밖heat표시수":
        int(outside_heat),

    "평가불가heat표시수":
        int(unknown_heat),

    "0094_Slice54_안전성검증":
        check_0094_ok,

    "생성NIfTI수": len(nifti_records),

    "QC이미지수": qc_image_count,

    "입력자료변경없음": unchanged,

    "영상접근기록검증": access_ok,

    "보관군영상접근수":
        int(holdout_access),

    "허용외환자접근수":
        int(outside_access),

    "금지영상접근수":
        int(forbidden_access),

    "실제영상로딩기록수":
        len(voxel_access),

    "기존HDCTBET품질경고유지": True,

    "HDCTBET마스크수정": False,

    "환자자동제외수": 0,

    "최종병변정답사용": False,

    "DWI영상사용": False,

    "ADC영상사용": False,

    "관류물리단위확정": False,

    "실제CTP관측범위확정": False,

    "임상core_penumbra기준사용": False,

    "최종학습영역승인": False,

    "신규모델학습": False,

    "팀원모델통합": False,

    "기술적조건충족": technical_ok,

    "STEP27_91탐색검증준비":
        technical_ok,

    "STEP27_91자동실행": False,

    "결과폴더": str(OUT),

    "종합판정": (
        "PASS_EXPLORATORY_REVIEW_BEFORE_27_91"

        if technical_ok

        else "FAIL_OR_REVIEW_REQUIRED"
    )
}

save_json(
    summary,
    "26_최종검증요약.json"
)

print("\n" + "=" * 90)
print("27-90C. 최종 검증 요약")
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

print(
    "\n주의: 상대 관류 이상 점수는 "
    "실제 뇌경색 발생 확률이 아닙니다."
)

print(
    "CTP 관측 후보 및 실제 뇌 분할 정확도는 "
    "미확정 상태입니다."
)

print(
    "최종 학습 마스크를 승인하지 않았습니다."
)

print(
    "27-91 단계는 자동 실행하지 않습니다."
)

require(
    technical_ok,
    "27-90C 기술적 필수조건 미충족"
)
