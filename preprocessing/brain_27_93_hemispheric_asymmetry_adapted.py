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

os.environ["MPLBACKEND"] = "Agg"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =============================================================================
# 0. 실행 설정
# =============================================================================

STEP = "27-93"
VERSION = "27-93-v1-환경맞춤"
SEED = 2793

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

SOURCE91 = BASE / (
    "27_91_reference_lesion_overlap_audit_"
    "20261201_233648_127384"
)

# 2026-12-02에 실제 분석이 완료된 27-92 결과와 실행본을 사용합니다.
SOURCE92 = BASE / (
    "27_92_small_lesion_perfusion_signal_"
    "20261202_101708_538240"
)

SOURCE92_CODE = (
    BASE
    / "27_92_실행코드"
    / "27_92_20261202_101707_245022.py"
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

EXPECTED_SOURCE92_SHA = (
    "779a59961824ca43a93f0b1d872f7ee28"
    "ba9f0c176463c9039a308bc572cedc8"
)

MAPS = ["CBF", "CBV", "MTT", "Tmax"]

DIRECTION = {
    "CBF": -1,
    "CBV": -1,
    "MTT": 1,
    "Tmax": 1
}

REGIONS = [
    "RING_0_2mm",
    "RING_2_5mm",
    "SAME_ARTERIAL_ROI",
    "SAME_PATIENT_RANDOM"
]

FEATURES = [
    "RAW",
    "SIGNED_DIFFERENCE",
    "NORMALIZED_DIFFERENCE",
    "ABSOLUTE_DIFFERENCE",
    "LOCAL_MEAN_2MM",
    "LOCAL_MEAN_5MM",
    "LOCAL_DIFFERENCE_2MM",
    "LOCAL_DIFFERENCE_5MM"
]

# 탐색적 고정 설정
# 실제 병변 결과에 따라 변경하지 않습니다.

PLANE_FIT_SAMPLE = 12000
PLANE_QC_SAMPLE = 12000

MAX_CONTROL = 5000
MAX_POSITIVE = 10000

BOOTSTRAP_N = 2000

# 정중면에 너무 가까운 위치는
# 좌우 대응 위치가 불명확할 수 있으므로
# 비대칭 특징 계산에서만 제외합니다.
# 환자 및 전체 뇌 영역은 제외하지 않습니다.

MIDLINE_MARGIN_MM = 2.0

# 국소 평균 계산 시 필요한 유효 voxel 비율
MIN_LOCAL_SUPPORT = 0.50

# 관류값의 물리 단위가 확정되지 않았으므로
# 환자 내부 값의 크기로 정규화 상수를 결정합니다.
NORMALIZATION_EPS_FRACTION = 0.05

# 정중면 후보의 기술적 경고 기준
# 임상적 정합 승인 기준이 아닙니다.
PLANE_WARNING_OVERLAP = 0.85

PRIORITY_SUBJECTS = {
    "sub-stroke0005",
    "sub-stroke0037",
    "sub-stroke0052",
    "sub-stroke0079",
    "sub-stroke0094",
    "sub-stroke0097",
    "sub-stroke0113"
}

STAMP = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

OUT = BASE / (
    "27_93_hemispheric_asymmetry_audit_"
    + STAMP
)

if not BASE.is_dir():
    raise FileNotFoundError(f"기존 결과 폴더를 찾지 못했습니다. {BASE}")

OUT.mkdir(exist_ok=False)

QC_DIR = OUT / "hemisphere_QC"
QC_DIR.mkdir()

print("=" * 90)
print("27-93. 좌우 반구 비대칭 관류 특징 검증")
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


def save_csv(rows, filename):

    if not isinstance(rows, pd.DataFrame):
        rows = pd.DataFrame(rows)

    rows.to_csv(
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


def nvox(mask):

    return int(np.count_nonzero(mask))


def pct(a, b):

    return float(100 * a / b) if b else np.nan


def finite_or_none(x):

    return float(x) if np.isfinite(x) else None


def assert_unique(df, cols, message):

    require(
        not df.duplicated(cols).any(),
        message
    )


def sample_indices(indices, limit, rng):

    indices = np.asarray(indices)

    if len(indices) <= limit:
        return indices

    selected = rng.choice(
        len(indices),
        size=limit,
        replace=False
    )

    return indices[selected]


def size_group(volume_ml):

    if volume_ml <= 1.0:
        return "<=1mL"

    if volume_ml <= 5.0:
        return "1-5mL"

    return ">5mL"


def flat_to_xyz(flat, shape):

    return np.column_stack(
        np.unravel_index(flat, shape)
    ).astype(np.int32)


def get_values(arr, coords):

    return arr[
        coords[:, 0],
        coords[:, 1],
        coords[:, 2]
    ]


def voxel_to_world(coords, affine):

    return (
        coords @ affine[:3, :3].T
        + affine[:3, 3]
    )


def world_to_voxel(coords, affine_inv):

    return (
        coords @ affine_inv[:3, :3].T
        + affine_inv[:3, 3]
    )


def rank_auc(positive, negative):

    positive = np.asarray(positive)
    negative = np.asarray(negative)

    positive = positive[np.isfinite(positive)]
    negative = negative[np.isfinite(negative)]

    if not len(positive) or not len(negative):
        return np.nan

    ranks = rankdata(
        np.concatenate([positive, negative]),
        method="average"
    )

    n1 = len(positive)
    n0 = len(negative)

    return float(
        (
            ranks[:n1].sum()
            - n1 * (n1 + 1) / 2
        ) / (n1 * n0)
    )


# =============================================================================
# 2. 기존 환자 분할 및 이전 단계 검증
# =============================================================================

print("\n[1] 기존 환자 분할 및 이전 단계 검증")

require(
    sha256_file(SPLIT_FILE) == EXPECTED_SPLIT_SHA,
    "기존 환자 분할 SHA256 불일치"
)

require(
    sha256_file(FOLD_FILE) == EXPECTED_FOLD_SHA,
    "기존 Fold SHA256 불일치"
)

require(
    sha256_file(SOURCE92_CODE) == EXPECTED_SOURCE92_SHA,
    f"27-92 실행 코드가 완료된 실행의 해시와 다릅니다. {SOURCE92_CODE}"
)

split = read_csv(SPLIT_FILE)
folds = read_csv(FOLD_FILE)

assert_unique(
    split, ["subject"], "환자 분할 중복"
)

assert_unique(
    folds, ["subject"], "Fold 환자 중복"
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
    "기존 환자 분할 불일치"
)

require(
    set(folds["subject"].astype(str)) == dev
    and len(folds) == 71,
    "기존 Fold 환자 구성 불일치"
)

fold_counts = (
    folds["validation_fold"]
    .value_counts()
    .sort_index()
)

require(
    list(fold_counts.index) == [1, 2, 3, 4, 5]
    and fold_counts.tolist() == [15, 14, 14, 14, 14],
    "기존 5-Fold 구성 불일치"
)

fold_map = (
    folds.set_index("subject")["validation_fold"]
    .to_dict()
)

summary90c = read_json(
    SOURCE90C / "26_최종검증요약.json"
)

summary91 = read_json(
    SOURCE91 / "30_최종검증요약.json"
)

summary92 = read_json(
    SOURCE92 / "13_최종검증요약.json"
)

config90c = read_json(
    SOURCE90C / "00_실행설정.json"
)

for name, summary in [
    ("27-90C", summary90c),
    ("27-91", summary91),
    ("27-92", summary92)
]:

    require(
        summary["STEP"] == name
        and summary["기술적조건충족"] is True
        and summary["검사성공환자수"] == 71
        and summary["검사오류환자수"] == 0
        and summary["보관군영상접근수"] == 0,
        f"{name}: 이전 단계 검증 실패"
    )

require(
    summary92["분할파일SHA256"] == EXPECTED_SPLIT_SHA
    and summary92["Fold파일SHA256"] == EXPECTED_FOLD_SHA,
    "27-92 분할 기록 불일치"
)

require(
    summary91["병변연결성분수"] == 960
    and summary92["병변연결성분수"] == 960
    and summary92["1mL이하연결성분수"] == 860,
    "이전 병변 구성 불일치"
)

require(
    config90c["주관측정책"] == "INTERSECTION"
    and config90c["주유효값정책"]
        == "FINITE_EXCLUDING_SPECIAL",
    "기존 관류 정책 변경"
)

print("개발군:", len(dev))
print("보관군:", len(holdout))

for fold, count in fold_counts.items():

    print(
        f"Fold {fold}: "
        f"Train {71-count}, Validation {count}"
    )

print(f"27-92 완료 결과: {SOURCE92}")
print("기존 분할 및 이전 단계: PASS")


# =============================================================================
# 3. 이전 입력 경로 및 SHA256 교차검증
# =============================================================================

print("\n[2] 27-90C / 27-91 / 27-92 영상 연결 검증")

access92 = read_csv(
    SOURCE92 / "05_실제영상접근기록.csv"
)

integrity92 = read_csv(
    SOURCE92 / "12_입력무결성검증.csv"
)

integrity91 = read_csv(
    SOURCE91 / "26_입력자료_SHA256보존검증.csv"
)

integrity90c = read_csv(
    SOURCE90C / "18_입력자료_SHA256보존검증.csv"
)

nifti90c = read_csv(
    SOURCE90C / "15_생성NIfTI_저장경로.csv"
)

for name, frame in [
    ("27-92 접근", access92),
    ("27-92 무결성", integrity92)
]:

    require(
        len(frame) == 923
        and set(frame["환자"]) == dev,
        f"{name}: 환자 또는 행 수 불일치"
    )

    assert_unique(
        frame,
        ["환자", "역할"],
        f"{name}: 중복 기록"
    )

require(
    integrity92["변경없음"]
    .astype(str).str.lower().eq("true").all(),
    "27-92 변경된 입력 자료 발견"
)

require(
    integrity91["변경없음"]
    .astype(str).str.lower().eq("true").all(),
    "27-91 변경된 입력 자료 발견"
)

require(
    integrity90c["변경없음"]
    .astype(str).str.lower().eq("true").all(),
    "27-90C 변경된 입력 자료 발견"
)

idx92 = access92.set_index(
    ["환자", "역할"]
)

idx92_integrity = integrity92.set_index(
    ["환자", "역할"]
)

integrity91 = integrity91.loc[
    integrity91["환자"].notna()
].copy()

integrity90c = integrity90c.loc[
    integrity90c["환자"].notna()
].copy()

assert_unique(
    integrity91,
    ["환자", "역할", "출처"],
    "27-91 무결성 중복 기록"
)

assert_unique(
    integrity90c,
    ["환자", "역할"],
    "27-90C 무결성 중복 기록"
)

assert_unique(
    nifti90c,
    ["환자", "역할"],
    "27-90C NIfTI 중복 기록"
)

idx91 = integrity91.set_index(
    ["환자", "역할", "출처"]
)

idx90c = integrity90c.set_index(
    ["환자", "역할"]
)

idx90c_output = nifti90c.set_index(
    ["환자", "역할"]
)

EXPECTED_ROLES = {
    "CT",
    "BRAIN",
    "CTP_OBSERVATION",
    "ATLAS",
    "DWI_REFERENCE",
    *MAPS,
    *(f"VALID_{m}" for m in MAPS)
}

ROLE_LINK = {
    "CT": ("NCCT", "90C_INPUT"),
    "BRAIN": ("HDCTBET", "90C_INPUT"),
    "CTP_OBSERVATION": ("INTERSECTION", "90C_INPUT"),
    "ATLAS": ("ATLAS", "90C_INPUT"),
    "DWI_REFERENCE": ("FINAL_LESION", "REFERENCE")
}

for m in MAPS:

    ROLE_LINK[m] = (
        m, "90C_INPUT"
    )

    ROLE_LINK[f"VALID_{m}"] = (
        f"{m}_valid_PRIMARY",
        "90C_OUTPUT"
    )


def validate_path(subject, role, path):

    require(
        subject in dev and subject not in holdout,
        "허용되지 않은 환자"
    )

    require(
        role in EXPECTED_ROLES,
        "허용되지 않은 영상 역할"
    )

    path = Path(path).resolve()

    ids = set(
        re.findall(
            r"sub-stroke\d+",
            str(path).lower()
        )
    )

    require(
        ids == {subject.lower()},
        f"환자 경로 불일치: {path}"
    )

    require(
        path.is_file()
        and path.name.endswith(".nii.gz"),
        f"영상 파일 없음: {path}"
    )

    if role == "DWI_REFERENCE":

        expected = (
            DATA
            / "train"
            / "derivatives"
            / subject
            / "ses-02"
            / f"{subject}_ses-02_space-ncct_lesion-msk.nii.gz"
        ).resolve()

        require(
            path == expected,
            "허용된 정답 경로와 불일치"
        )

    else:

        require(
            not any(
                t in str(path).lower()
                for t in [
                    "ses-02",
                    "dwi",
                    "adc",
                    "lesion",
                    "infarct"
                ]
            ),
            "미래 영상 특징 사용 금지"
        )

    if role.startswith("VALID_"):

        m = role.removeprefix("VALID_")

        expected = (
            SOURCE90C
            / "perfusion_candidates"
            / subject
            / f"{m}_valid_PRIMARY.nii.gz"
        ).resolve()

        require(
            path == expected,
            "27-90C 유효값 경로 불일치"
        )

    return path


manifest = {}
manifest_rows = []

for subject in sorted(dev):

    require(
        set(
            access92.loc[
                access92["환자"] == subject,
                "역할"
            ]
        ) == EXPECTED_ROLES,
        f"{subject}: 영상 역할 구성 불일치"
    )

    for role in sorted(EXPECTED_ROLES):

        r92 = idx92.loc[(subject, role)]

        p = validate_path(
            subject,
            role,
            r92["경로"]
        )

        expected_sha = str(
            r92["SHA256_before"]
        ).lower()

        r92_integrity = idx92_integrity.loc[
            (subject, role)
        ]

        require(
            Path(r92_integrity["경로"]).resolve() == p
            and str(
                r92_integrity["SHA256_before"]
            ).lower() == expected_sha
            and str(
                r92_integrity["SHA256_after"]
            ).lower() == expected_sha,
            "27-92 접근 및 무결성 기록 불일치"
        )

        role91, source91 = ROLE_LINK[role]

        r91 = idx91.loc[
            (subject, role91, source91)
        ]

        require(
            Path(r91["경로"]).resolve() == p
            and str(
                r91["현재SHA256"]
            ).lower() == expected_sha
            and str(
                r91["기존SHA256"]
            ).lower() == expected_sha,
            f"{subject} {role}: 27-91과 27-92 입력 불일치"
        )

        if source91 == "90C_INPUT":

            r90 = idx90c.loc[
                (subject, role91)
            ]

            require(
                Path(r90["경로"]).resolve() == p
                and str(
                    r90["현재SHA256"]
                ).lower() == expected_sha
                and str(
                    r90["기존SHA256"]
                ).lower() == expected_sha,
                "27-90C 입력 해시 불일치"
            )

        elif source91 == "90C_OUTPUT":

            r90 = idx90c_output.loc[
                (subject, role91)
            ]

            require(
                Path(r90["경로"]).resolve() == p
                and str(r90["SHA256"]).lower()
                    == expected_sha
                and str(
                    r90["저장값재현"]
                ).lower() == "true",
                "27-90C 저장 유효값 해시 불일치"
            )

        require(
            re.fullmatch(
                r"[0-9a-f]{64}",
                expected_sha
            ) is not None,
            "SHA256 형식 오류"
        )

        manifest[(subject, role)] = {
            "path": p,
            "sha256": expected_sha
        }

        manifest_rows.append({
            "환자": subject,
            "역할": role,
            "경로": str(p),
            "기대SHA256": expected_sha,
            "27_91_27_92기록일치": True
        })

require(
    len(manifest) == 923,
    "전체 입력 manifest 구성 오류"
)

save_csv(
    manifest_rows,
    "01_입력경로및이전SHA256검증.csv"
)

print("기존 입력 기록 923개 연결: PASS")


# =============================================================================
# 4. 연결성분 단위 이전 결과 준비
# =============================================================================

comp91 = read_csv(
    SOURCE91 / "12_병변연결성분별_분석.csv"
)

comp92 = read_csv(
    SOURCE92 / "03_연결성분별_평가가능성.csv"
)

comp91 = comp91.rename(
    columns={"연결성분ID": "연결성분"}
)

assert_unique(
    comp91,
    ["환자", "연결성분"],
    "27-91 연결성분 중복"
)

assert_unique(
    comp92,
    ["환자", "연결성분"],
    "27-92 연결성분 중복"
)

require(
    len(comp91) == 960
    and len(comp92) == 960
    and set(comp91["환자"]) == dev
    and set(comp92["환자"]) == dev,
    "이전 연결성분 구성 불일치"
)

idx_comp91 = comp91.set_index(
    ["환자", "연결성분"]
)

idx_comp92 = comp92.set_index(
    ["환자", "연결성분"]
)

require(
    set(idx_comp91.index) == set(idx_comp92.index),
    "27-91 및 27-92 연결성분 ID 불일치"
)

print("이전 연결성분 ID 960개: PASS")


# =============================================================================
# 5. 영상 로딩 및 실제 SHA256 검증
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

    require(
        current_sha == record["sha256"],
        f"{subject} {role}: 이전 단계와 실제 파일 불일치"
    )

    img = nib.load(str(p))

    require(
        len(img.shape) == 3
        and np.isfinite(img.affine).all()
        and img.header.get_xyzt_units()[0] == "mm",
        f"{subject} {role}: NIfTI 정보 오류"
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
        "SHA256_before": current_sha,
        "이전단계SHA256일치": True,
        "정답평가전용": role == "DWI_REFERENCE"
    })

    grid_rows.append({
        "환자": subject,
        "역할": role,
        "shape": str(img.shape),
        "orientation": "".join(
            nib.aff2axcodes(img.affine)
        ),
        "공간단위": "mm",
        "격자일치": True
    })

    return img, arr


def binary_mask(arr, name):

    require(
        np.isfinite(arr).all()
        and np.isin(arr, [0, 1]).all(),
        f"{name}: 비이진 마스크"
    )

    return arr == 1


def load_binary(subject, role, ref):

    _, arr = load_image(
        subject, role, ref
    )

    return binary_mask(
        arr, role
    )


# =============================================================================
# 6. 물리 좌표 기반 정중면 및 좌우 대응 위치
# =============================================================================

def plane_normal(slope_y, slope_z):

    n = np.array(
        [1.0, slope_y, slope_z],
        dtype=np.float64
    )

    return n / np.linalg.norm(n)


def reflect_world(points, center, normal):

    signed_distance = (
        points - center
    ) @ normal

    return (
        points
        - 2.0
        * signed_distance[:, None]
        * normal[None, :]
    )


def reflected_voxels(
    coords,
    affine,
    affine_inv,
    center,
    normal
):

    points = voxel_to_world(
        coords, affine
    )

    reflected = reflect_world(
        points, center, normal
    )

    continuous = world_to_voxel(
        reflected,
        affine_inv
    )

    nearest = np.rint(
        continuous
    ).astype(np.int32)

    return nearest, reflected


def in_bounds(coords, shape):

    return np.all(
        (coords >= 0)
        & (coords < np.asarray(shape)),
        axis=1
    )


def reflection_overlap(
    world_points,
    brain,
    affine_inv,
    center,
    normal
):

    mirrored = reflect_world(
        world_points,
        center,
        normal
    )

    coords = np.rint(
        world_to_voxel(
            mirrored, affine_inv
        )
    ).astype(np.int32)

    ok = in_bounds(
        coords, brain.shape
    )

    included = np.zeros(
        len(coords),
        dtype=bool
    )

    included[ok] = get_values(
        brain,
        coords[ok]
    )

    return float(included.mean())


def estimate_midplane(
    brain,
    ref,
    rng
):

    affine = ref.affine

    inv = np.linalg.inv(affine)

    flat = np.flatnonzero(
        brain.ravel()
    )

    require(
        len(flat) >= 10000,
        "정중면 추정용 뇌 영역 부족"
    )

    sampled = sample_indices(
        flat,
        PLANE_FIT_SAMPLE + PLANE_QC_SAMPLE,
        rng
    )

    sampled = rng.permutation(sampled)

    xyz = flat_to_xyz(
        sampled, brain.shape
    )

    world = voxel_to_world(
        xyz, affine
    )

    n_fit = min(
        PLANE_FIT_SAMPLE,
        len(world) // 2
    )

    fit_points = world[:n_fit]
    qc_points = world[n_fit:]

    require(
        len(fit_points) > 0
        and len(qc_points) > 0,
        "정중면 fit/QC 표본 부족"
    )

    # 정답이 아닌 뇌 마스크로 초기 중심 추정

    anchor = np.median(
        fit_points,
        axis=0
    )

    def objective(offset, sy, sz):

        center = anchor + np.array(
            [offset, 0, 0]
        )

        normal = plane_normal(sy, sz)

        coverage = reflection_overlap(
            fit_points,
            brain,
            inv,
            center,
            normal
        )

        # 과도한 기울기 및 중심 이동을 억제하는
        # 사전에 고정된 약한 규제항
        penalty = (
            0.001 * (offset / 12.0) ** 2
            + 0.001 * (sy ** 2 + sz ** 2)
        )

        return coverage - penalty

    best = (0.0, 0.0, 0.0)

    best_value = objective(*best)

    # 좌우 방향이 RAS world X축에 가까운
    # 정중면 후보를 제한된 범위에서 검색

    for offset in [-12, -6, 0, 6, 12]:

        for sy in [-0.20, -0.10, 0, 0.10, 0.20]:

            for sz in [-0.20, -0.10, 0, 0.10, 0.20]:

                candidate = (
                    float(offset),
                    float(sy),
                    float(sz)
                )

                value = objective(*candidate)

                if value > best_value:

                    best = candidate
                    best_value = value

    # 두 번의 고정된 국소 정밀 검색

    for dx, ds in [
        (3.0, 0.05),
        (1.0, 0.02)
    ]:

        origin = best

        for ox in [-dx, 0.0, dx]:

            for oy in [-ds, 0.0, ds]:

                for oz in [-ds, 0.0, ds]:

                    candidate = (
                        origin[0] + ox,
                        origin[1] + oy,
                        origin[2] + oz
                    )

                    if (
                        abs(candidate[0]) > 12
                        or abs(candidate[1]) > 0.20
                        or abs(candidate[2]) > 0.20
                    ):

                        continue

                    value = objective(*candidate)

                    if value > best_value:

                        best = candidate
                        best_value = value

    offset, sy, sz = best

    center = anchor + np.array(
        [offset, 0, 0]
    )

    normal = plane_normal(sy, sz)

    fit_overlap = reflection_overlap(
        fit_points,
        brain,
        inv,
        center,
        normal
    )

    qc_overlap = reflection_overlap(
        qc_points,
        brain,
        inv,
        center,
        normal
    )

    baseline_overlap = reflection_overlap(
        qc_points,
        brain,
        inv,
        anchor,
        np.array([1., 0., 0.])
    )

    # 정중면 후보의 작은 이동에 대한 민감도

    minus2 = reflection_overlap(
        qc_points,
        brain,
        inv,
        center - 2.0 * normal,
        normal
    )

    plus2 = reflection_overlap(
        qc_points,
        brain,
        inv,
        center + 2.0 * normal,
        normal
    )

    angle = float(
        np.degrees(
            np.arccos(
                np.clip(normal[0], -1, 1)
            )
        )
    )

    boundary_hit = (
        abs(offset) >= 11.99
        or abs(sy) >= 0.199
        or abs(sz) >= 0.199
    )

    warning = (
        qc_overlap < PLANE_WARNING_OVERLAP
        or boundary_hit
    )

    return {
        "center": center,
        "normal": normal,
        "offset": offset,
        "slope_y": sy,
        "slope_z": sz,
        "angle_deg": angle,
        "fit_overlap": fit_overlap,
        "qc_overlap": qc_overlap,
        "baseline_overlap": baseline_overlap,
        "minus2_overlap": minus2,
        "plus2_overlap": plus2,
        "boundary_hit": boundary_hit,
        "warning": warning
    }


# =============================================================================
# 7. 대응 위치 유효성 및 round-trip 검사
# =============================================================================

def paired_coordinates(
    coords,
    brain,
    valid,
    ref,
    plane
):

    affine = ref.affine
    affine_inv = np.linalg.inv(affine)

    center = plane["center"]
    normal = plane["normal"]

    points = voxel_to_world(
        coords, affine
    )

    signed = (
        points - center
    ) @ normal

    target, reflected_world = reflected_voxels(
        coords,
        affine,
        affine_inv,
        center,
        normal
    )

    inside = in_bounds(
        target, brain.shape
    )

    # 배열 밖 좌표를 직접 인덱싱하지 않도록
    # 안전한 임시 좌표를 사용합니다.
    # 실제 유효성은 inside와 함께 별도로 검사합니다.

    safe_target = target.copy()
    safe_target[~inside] = 0

    target_world = voxel_to_world(
        safe_target, affine
    )

    target_signed = (
        target_world - center
    ) @ normal

    source_valid = (
        get_values(brain, coords)
        & get_values(valid, coords)
    )

    pair_valid = (
        inside
        & source_valid
        & get_values(brain, safe_target)
        & get_values(valid, safe_target)
        & (np.abs(signed) >= MIDLINE_MARGIN_MM)
        & (signed * target_signed < 0)
    )

    spacing = nib.affines.voxel_sizes(affine)

    # nearest-neighbor 공간 대응에서 발생 가능한
    # voxel 양자화 오차를 고려한 탐색적 허용범위

    tolerance = float(
        np.linalg.norm(spacing) + 1e-4
    )

    roundtrip_world = reflect_world(
        target_world,
        center,
        normal
    )

    roundtrip_error = np.linalg.norm(
        roundtrip_world - points,
        axis=1
    )

    pair_valid &= (
        roundtrip_error <= tolerance
    )

    quantization_error = np.linalg.norm(
        target_world - reflected_world,
        axis=1
    )

    return {
        "target": safe_target,
        "valid": pair_valid,
        "inside": inside,
        "roundtrip_error": roundtrip_error,
        "quantization_error": quantization_error
    }


# =============================================================================
# 8. 국소 관류 특징 계산
# =============================================================================

def local_mean(
    arr,
    valid,
    spacing,
    radius_mm
):

    # 물리적 반경에 대응하는 직육면체 창
    # 구형 거리 기반 ring과는 별개의 특징입니다.

    half = np.floor(
        radius_mm / spacing + 1e-8
    ).astype(int)

    window = tuple(
        int(2 * h + 1)
        for h in half
    )

    numerator = np.where(
        valid,
        arr,
        0
    ).astype(np.float32, copy=False)

    support = valid.astype(np.float32)

    ndi.uniform_filter(
        numerator,
        size=window,
        output=numerator,
        mode="constant",
        cval=0.0
    )

    ndi.uniform_filter(
        support,
        size=window,
        output=support,
        mode="constant",
        cval=0.0
    )

    support = np.clip(
        support, 0.0, 1.0, out=support
    )

    reliable = (
        valid
        & (support >= MIN_LOCAL_SUPPORT)
    )

    # 국소 평균을 분자 배열에 덮어써 같은 크기의 배열 할당을 줄입니다.
    np.divide(
        numerator,
        support,
        out=numerator,
        where=reliable
    )
    numerator[~reliable] = np.nan

    require(
        not (
            np.isfinite(numerator) & ~valid
        ).any(),
        "유효 영역 외부 국소 특징 생성"
    )

    return numerator, window


def feature_values(
    coords,
    arr,
    valid,
    brain,
    ref,
    plane,
    local2,
    local5,
    direction,
    epsilon
):

    # 이 함수에는 병변 정답 및 병변까지의 거리를
    # 입력하지 않습니다.
    # 좌표에서 초기 영상 특징만 계산합니다.

    count = len(coords)

    results = {
        name: np.full(
            count,
            np.nan,
            dtype=np.float32
        )
        for name in FEATURES
    }

    if count == 0:

        return results, {
            "paired_count": 0,
            "roundtrip_mean_mm": np.nan
        }

    raw = get_values(arr, coords)

    source_valid = get_values(
        valid, coords
    )

    results["RAW"][source_valid] = (
        direction * raw[source_valid]
    )

    pair = paired_coordinates(
        coords,
        brain,
        valid,
        ref,
        plane
    )

    target = pair["target"]
    paired = pair["valid"]

    opposite = get_values(
        arr, target
    )

    difference = (
        raw[paired]
        - opposite[paired]
    )

    results["SIGNED_DIFFERENCE"][paired] = (
        direction * difference
    )

    results["ABSOLUTE_DIFFERENCE"][paired] = (
        np.abs(difference)
    )

    denominator = (
        np.abs(raw[paired])
        + np.abs(opposite[paired])
        + epsilon
    )

    results["NORMALIZED_DIFFERENCE"][paired] = (
        direction
        * difference
        / denominator
    )

    for radius, local in [
        (2, local2),
        (5, local5)
    ]:

        local_source = get_values(
            local, coords
        )

        local_target = get_values(
            local, target
        )

        source_ok = (
            source_valid
            & np.isfinite(local_source)
        )

        local_pair = (
            paired
            & source_ok
            & np.isfinite(local_target)
        )

        results[
            f"LOCAL_MEAN_{radius}MM"
        ][source_ok] = (
            direction
            * local_source[source_ok]
        )

        results[
            f"LOCAL_DIFFERENCE_{radius}MM"
        ][local_pair] = (
            direction
            * (
                local_source[local_pair]
                - local_target[local_pair]
            )
        )

    return results, {
        "paired_count": int(paired.sum()),

        "roundtrip_mean_mm": (
            float(
                pair["roundtrip_error"][paired].mean()
            )
            if paired.any()
            else np.nan
        )
    }


# =============================================================================
# 9. 합성 데이터 검증
# =============================================================================

print("\n[3] 합성 데이터 안전성 검증")

synthetic_rows = []

points = np.array([
    [-10., 4., 3.],
    [10., 4., 3.],
    [0., 2., 1.]
])

normal = np.array([1., 0., 0.])
center = np.zeros(3)

reflected = reflect_world(
    points, center, normal
)

synthetic_rows.append({
    "검증": "정중면좌우반사",
    "통과": bool(
        np.allclose(
            reflected,
            [
                [10., 4., 3.],
                [-10., 4., 3.],
                [0., 2., 1.]
            ]
        )
    )
})

synthetic_rows.append({
    "검증": "두번반사원위치복원",
    "통과": bool(
        np.allclose(
            reflect_world(
                reflected, center, normal
            ),
            points
        )
    )
})

# 기울어진 정중면에서도 반사가 가역적인지 검사

tilted = plane_normal(0.12, -0.08)

synthetic_rows.append({
    "검증": "기울어진정중면반사복원",
    "통과": bool(
        np.allclose(
            reflect_world(
                reflect_world(
                    points, center, tilted
                ),
                center,
                tilted
            ),
            points
        )
    )
})

test_arr = np.ones(
    (15, 15, 15),
    dtype=np.float32
) * 20

test_valid = np.ones(
    test_arr.shape,
    dtype=bool
)

test_valid[:3] = False

test_mean, _ = local_mean(
    test_arr,
    test_valid,
    np.array([1., 1., 1.]),
    2.0
)

synthetic_rows.append({
    "검증": "국소평균일정신호유지",
    "통과": bool(
        np.allclose(
            test_mean[np.isfinite(test_mean)],
            20.0
        )
    )
})

synthetic_rows.append({
    "검증": "유효영역외국소특징금지",
    "통과": bool(
        not np.isfinite(
            test_mean[~test_valid]
        ).any()
    )
})

synthetic_rows.append({
    "검증": "AUROC동점처리",
    "통과": bool(
        np.isclose(
            rank_auc(
                [1., 1.],
                [1., 1.]
            ),
            0.5
        )
    )
})

test_ref = nib.Nifti1Image(
    np.zeros((9, 9, 9), dtype=np.float32),
    np.eye(4)
)

test_brain = np.ones(
    (9, 9, 9),
    dtype=bool
)

test_valid2 = test_brain.copy()

# 반대쪽 대응 위치 하나를 의도적으로 무효화
test_valid2[6, 4, 4] = False

test_plane = {
    "center": np.array([4., 4., 4.]),
    "normal": np.array([1., 0., 0.])
}

test_pairs = paired_coordinates(
    np.array([
        [2, 4, 4],
        [1, 4, 4],
        [4, 4, 4]
    ]),
    test_brain,
    test_valid2,
    test_ref,
    test_plane
)

synthetic_rows.append({
    "검증": "반대쪽무효값및정중선차단",
    "통과": bool(
        np.array_equal(
            test_pairs["valid"],
            [False, True, False]
        )
    )
})

save_csv(
    synthetic_rows,
    "02_합성데이터검증.csv"
)

synthetic_ok = all(
    r["통과"] for r in synthetic_rows
)

require(
    synthetic_ok,
    "합성 데이터 검증 실패"
)

print("합성 데이터 검증: PASS")


# =============================================================================
# 10. 정답 미사용 정중면 QC
# =============================================================================

def save_plane_qc(
    subject,
    ct,
    brain,
    ref,
    plane
):

    orientation = nib.aff2axcodes(
        ref.affine
    )

    left_right_axis = next(
        i for i, code in enumerate(orientation)
        if code in ["L", "R"]
    )

    # Axial 및 Coronal 방향을 중심으로
    # 정중면과 반사 뇌 마스크를 검토합니다.

    for axis in range(3):

        if axis == left_right_axis:
            continue

        others = [
            i for i in range(3)
            if i != axis
        ]

        counts = brain.sum(
            axis=tuple(others)
        )

        active = np.flatnonzero(
            counts >= max(
                1,
                counts.max() * 0.05
            )
        )

        indices = sorted(set(
            int(round(x))
            for x in np.quantile(
                active,
                [0.15, 0.35, 0.50, 0.65, 0.85]
            )
        ))

        fig, axes = plt.subplots(
            len(indices),
            3,
            figsize=(12, 3 * len(indices)),
            squeeze=False
        )

        spacing = nib.affines.voxel_sizes(
            ref.affine
        )

        aspect = (
            spacing[others[1]]
            / spacing[others[0]]
        )

        axis_name = (
            "Axial"
            if orientation[axis] in ["S", "I"]
            else "Coronal"
        )

        for row, index in enumerate(indices):

            shape2 = (
                ct.shape[others[0]],
                ct.shape[others[1]]
            )

            grid = np.indices(shape2)

            coords = np.zeros(
                (grid[0].size, 3),
                dtype=np.int32
            )

            coords[:, axis] = index

            coords[:, others[0]] = (
                grid[0].ravel()
            )

            coords[:, others[1]] = (
                grid[1].ravel()
            )

            world = voxel_to_world(
                coords, ref.affine
            )

            signed = (
                (
                    world - plane["center"]
                ) @ plane["normal"]
            ).reshape(shape2)

            reflected, _ = reflected_voxels(
                coords,
                ref.affine,
                np.linalg.inv(ref.affine),
                plane["center"],
                plane["normal"]
            )

            inside = in_bounds(
                reflected, brain.shape
            )

            mirrored_brain = np.zeros(
                len(coords),
                dtype=bool
            )

            mirrored_brain[inside] = (
                get_values(
                    brain,
                    reflected[inside]
                )
            )

            mirrored_brain = (
                mirrored_brain.reshape(shape2)
            )

            original = np.take(
                brain, index, axis=axis
            )

            image = np.take(
                ct, index, axis=axis
            )

            for ax in axes[row]:

                ax.imshow(
                    image.T,
                    cmap="gray",
                    vmin=0,
                    vmax=100,
                    origin="lower",
                    aspect=aspect
                )

                ax.axis("off")

            if signed.min() < 0 < signed.max():

                for ax in axes[row]:

                    ax.contour(
                        signed.T,
                        levels=[0],
                        colors=["yellow"],
                        linewidths=1
                    )

            if original.any() and not original.all():

                axes[row, 1].contour(
                    original.T,
                    levels=[0.5],
                    colors=["lime"],
                    linewidths=0.8
                )

                axes[row, 2].contour(
                    original.T,
                    levels=[0.5],
                    colors=["lime"],
                    linewidths=0.8
                )

            if (
                mirrored_brain.any()
                and not mirrored_brain.all()
            ):

                axes[row, 2].contour(
                    mirrored_brain.T,
                    levels=[0.5],
                    colors=["magenta"],
                    linewidths=0.8
                )

            axes[row, 0].set_ylabel(
                str(index)
            )

        titles = [
            "NCCT / plane candidate",
            "Original brain candidate",
            "Original / reflected brain"
        ]

        for j, title in enumerate(titles):

            axes[0, j].set_title(title)

        fig.suptitle(
            f"{subject} | {axis_name}\n"
            f"Mask-based plane candidate only | "
            f"QC overlap={plane['qc_overlap']:.3f}"
        )

        fig.tight_layout()

        fig.savefig(
            QC_DIR / (
                f"{subject}_{axis_name}_midplane_QC.png"
            ),
            dpi=130,
            bbox_inches="tight"
        )

        plt.close(fig)


# =============================================================================
# 11. 동일 voxel 기반 paired AUROC 비교
# =============================================================================

def compare_features(
    subject,
    cid,
    size,
    map_name,
    region,
    positive_features,
    negative_features,
    plane_warning,
    positive_total,
    negative_total
):

    rows = []

    raw_positive = positive_features["RAW"]

    raw_negative = negative_features["RAW"]

    raw_all_auc = rank_auc(
        raw_positive,
        raw_negative
    )

    for feature in FEATURES:

        p = positive_features[feature]

        n = negative_features[feature]

        # 신규 특징과 원본 관류값이 모두 존재하는
        # 동일 voxel에서 두 특징을 평가합니다.

        common_p = (
            np.isfinite(p)
            & np.isfinite(raw_positive)
        )

        common_n = (
            np.isfinite(n)
            & np.isfinite(raw_negative)
        )

        np_valid = int(common_p.sum())
        nn_valid = int(common_n.sum())

        raw_auc = rank_auc(
            raw_positive[common_p],
            raw_negative[common_n]
        )

        feature_auc = rank_auc(
            p[common_p],
            n[common_n]
        )

        delta = (
            feature_auc - raw_auc
            if np.isfinite(feature_auc)
            and np.isfinite(raw_auc)
            else np.nan
        )

        rows.append({
            "환자": subject,
            "validation_fold": int(
                fold_map[subject]
            ),
            "연결성분": cid,
            "크기구간": size,
            "관류지도": map_name,
            "비교영역": region,
            "특징": feature,

            "원래병변유효voxel수":
                positive_total,

            "원래비병변유효voxel수":
                negative_total,

            "표본병변voxel수":
                len(p),

            "표본비병변voxel수":
                len(n),

            "공통병변voxel수":
                np_valid,

            "공통비병변voxel수":
                nn_valid,

            "병변공통평가비율_pct":
                pct(np_valid, len(p)),

            "비병변공통평가비율_pct":
                pct(nn_valid, len(n)),

            "전체표본_RAW_AUROC":
                raw_all_auc,

            "공통_RAW_AUROC":
                raw_auc,

            "공통_FEATURE_AUROC":
                feature_auc,

            "Delta_AUROC":
                delta,

            "평가가능": bool(
                np.isfinite(delta)
            ),

            "정중면품질경고":
                bool(plane_warning)
        })

    return rows


# =============================================================================
# 12. 실행 기록 준비
# =============================================================================

patient_rows = []
plane_rows = []
pair_rows = []
local_rows = []
component_rows = []
feature_rows = []
error_rows = []

protected_files = [
    SPLIT_FILE,
    FOLD_FILE,
    SOURCE92_CODE,
    SOURCE90C / "00_실행설정.json",
    SOURCE90C / "26_최종검증요약.json",
    SOURCE90C / "15_생성NIfTI_저장경로.csv",
    SOURCE90C / "18_입력자료_SHA256보존검증.csv",
    SOURCE91 / "30_최종검증요약.json",
    SOURCE91 / "12_병변연결성분별_분석.csv",
    SOURCE91 / "26_입력자료_SHA256보존검증.csv",
    SOURCE92 / "13_최종검증요약.json",
    SOURCE92 / "03_연결성분별_평가가능성.csv",
    SOURCE92 / "05_실제영상접근기록.csv",
    SOURCE92 / "12_입력무결성검증.csv"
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
    "SOURCE90C": str(SOURCE90C),
    "SOURCE91": str(SOURCE91),
    "SOURCE92": str(SOURCE92),
    "정중면추정": "BRAIN_MASK_SYMMETRY_CANDIDATE",
    "대응위치": "WORLD_COORDINATE_NEAREST_NEIGHBOR",
    "정중면제외거리_mm": MIDLINE_MARGIN_MM,
    "국소창": "PHYSICAL_HALF_WIDTH_BOX",
    "국소창최소유효비율": MIN_LOCAL_SUPPORT,
    "정규화epsilon비율": NORMALIZATION_EPS_FRACTION,
    "정중면경고중첩률": PLANE_WARNING_OVERLAP,
    "최대비병변표본": MAX_CONTROL,
    "최대병변표본": MAX_POSITIVE,
    "bootstrap반복수": BOOTSTRAP_N,
    "특징목록": FEATURES,
    "정답기반정중면추정": False,
    "임상적정합확정": False,
    "실제CTP관측범위확정": False,
    "신규모델학습": False,
    "팀원모델통합": False,
    "최종학습특징승인": False
}, "00_실행설정.json")


# =============================================================================
# 13. 개발군 환자별 분석
# =============================================================================

def process_patient(subject):

    rng = np.random.default_rng(
        SEED + int(subject[-4:])
    )

    # -------------------------------------------------------------------------
    # 13-1. 초기 영상 로딩
    # -------------------------------------------------------------------------

    ref, ct = load_image(
        subject, "CT"
    )

    require(
        np.isfinite(ct).all(),
        "NCCT 비유한 값"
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
        ref.affine[:3, :3] / spacing
    )

    require(
        np.allclose(
            direction_matrix.T @ direction_matrix,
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

    brain = load_binary(
        subject,
        "BRAIN",
        ref
    )

    observation_raw = load_binary(
        subject,
        "CTP_OBSERVATION",
        ref
    )

    observation = (
        brain & observation_raw
    )
    del observation_raw

    require(
        brain.any()
        and observation.any(),
        "빈 뇌 또는 관측 후보"
    )

    _, atlas = load_image(
        subject,
        "ATLAS",
        ref
    )

    require(
        np.isfinite(atlas).all()
        and (atlas >= 0).all()
        and np.array_equal(
            atlas, np.rint(atlas)
        ),
        "Atlas 라벨 오류"
    )

    # 같은 순서로 펼친 라벨을 재사용하여 ROI마다 영상이 복사되는 것을 줄입니다.
    atlas = np.ascontiguousarray(atlas, dtype=np.int32)
    atlas_flat = atlas.ravel()

    perfusion = {}
    valid = {}

    valid_count = np.zeros(
        ref.shape,
        dtype=np.uint8
    )

    for m in MAPS:

        _, arr = load_image(
            subject, m, ref
        )

        vm = load_binary(
            subject,
            f"VALID_{m}",
            ref
        )

        require(
            not (vm & ~observation).any(),
            f"{m}: 관측 외부 유효값"
        )

        require(
            not (
                vm & ~np.isfinite(arr)
            ).any(),
            f"{m}: 유효 영역 NaN/Inf"
        )

        require(
            not (
                vm & (np.abs(arr) == 65504)
            ).any(),
            f"{m}: 특수값 후보 포함"
        )

        perfusion[m] = arr
        valid[m] = vm

        valid_count += vm

    # -------------------------------------------------------------------------
    # 13-2. 정답을 사용하지 않고 정중면 후보 추정
    # -------------------------------------------------------------------------

    plane = estimate_midplane(
        brain, ref, rng
    )

    brain_flat = np.flatnonzero(
        brain.ravel()
    )

    qc_flat = sample_indices(
        brain_flat,
        PLANE_QC_SAMPLE,
        rng
    )

    qc_coords = flat_to_xyz(
        qc_flat, ref.shape
    )

    qc_pair = paired_coordinates(
        qc_coords,
        brain,
        brain,
        ref,
        plane
    )

    qok = qc_pair["valid"]

    x = get_values(
        ct, qc_coords[qok]
    )

    y = get_values(
        ct,
        qc_pair["target"][qok]
    )

    # HU 범위를 제한한 탐색적 NCCT 대칭성 지표
    # 실제 해부학적 정합 정확도의 정답은 아님

    x = np.clip(x, 0, 100)
    y = np.clip(y, 0, 100)

    ct_corr = np.nan

    if (
        len(x) > 1
        and np.std(x) > 0
        and np.std(y) > 0
    ):

        ct_corr = float(
            np.corrcoef(x, y)[0, 1]
        )

    plane_row = {
        "환자": subject,

        "center_x_mm":
            float(plane["center"][0]),

        "center_y_mm":
            float(plane["center"][1]),

        "center_z_mm":
            float(plane["center"][2]),

        "normal_x":
            float(plane["normal"][0]),

        "normal_y":
            float(plane["normal"][1]),

        "normal_z":
            float(plane["normal"][2]),

        "기울기_deg":
            plane["angle_deg"],

        "중심이동_mm":
            plane["offset"],

        "fit_반사뇌포함률":
            plane["fit_overlap"],

        "QC_반사뇌포함률":
            plane["qc_overlap"],

        "단순정중면_반사뇌포함률":
            plane["baseline_overlap"],

        "정중면_minus2mm_포함률":
            plane["minus2_overlap"],

        "정중면_plus2mm_포함률":
            plane["plus2_overlap"],

        "NCCT_대칭상관계수":
            ct_corr,

        "뇌대응가능비율_pct":
            pct(int(qok.sum()), len(qok)),

        "검색범위경계도달":
            plane["boundary_hit"],

        "정중면품질경고":
            plane["warning"],

        "해부학적정중면확정":
            False,

        "정답사용":
            False
    }

    if subject in PRIORITY_SUBJECTS:

        save_plane_qc(
            subject,
            ct,
            brain,
            ref,
            plane
        )

    del ct, brain_flat
    del qc_flat, qc_coords, qc_pair

    # -------------------------------------------------------------------------
    # 13-3. 지도별 좌우 대응 가능 범위 확인
    # -------------------------------------------------------------------------

    current_pairs = []

    for m in MAPS:

        flat = np.flatnonzero(
            valid[m].ravel()
        )

        sampled = sample_indices(
            flat,
            PLANE_QC_SAMPLE,
            rng
        )

        coords = flat_to_xyz(
            sampled,
            ref.shape
        )

        pairs = paired_coordinates(
            coords,
            brain,
            valid[m],
            ref,
            plane
        )

        ok = pairs["valid"]

        current_pairs.append({
            "환자": subject,
            "관류지도": m,

            "전체유효voxel수":
                int(len(flat)),

            "표본voxel수":
                int(len(coords)),

            "표본대응가능voxel수":
                int(ok.sum()),

            "표본대응가능비율_pct":
                pct(int(ok.sum()), len(coords)),

            "평균반사양자화오차_mm": (
                float(
                    pairs[
                        "quantization_error"
                    ][ok].mean()
                )
                if ok.any() else np.nan
            ),

            "평균roundtrip오차_mm": (
                float(
                    pairs[
                        "roundtrip_error"
                    ][ok].mean()
                )
                if ok.any() else np.nan
            ),

            "정중면품질경고":
                plane["warning"],

            "정답사용":
                False
        })

        del flat, sampled, coords, pairs

    # -------------------------------------------------------------------------
    # 13-4. 모든 초기 영상 로딩 후 정답 영상 로딩
    # -------------------------------------------------------------------------

    lesion = load_binary(
        subject,
        "DWI_REFERENCE",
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

    boxes = ndi.find_objects(labels)

    expected_ids = set(
        comp92.loc[
            comp92["환자"] == subject,
            "연결성분"
        ].astype(int)
    )

    require(
        expected_ids
        == set(range(1, n_components + 1)),
        "이전 연결성분 ID 재현 실패"
    )

    # 전체 실제 병변에서 5mm 이상 떨어진
    # 평가용 비병변 조직
    #
    # 이 영역은 비교 표본을 선택하는 용도로만 사용하며
    # 실제 예측 특징으로 저장하지 않습니다.

    distance_all = ndi.distance_transform_edt(
        ~lesion,
        sampling=spacing
    )

    far_nonlesion = (
        brain
        & ~lesion
        & (distance_all > 5.0)
    )

    del distance_all

    current_components = []
    current_features = []
    current_local = []

    # -------------------------------------------------------------------------
    # 13-5. 연결성분별 기존 결과 재현
    # -------------------------------------------------------------------------

    for cid in range(1, n_components + 1):

        n = int(sizes[cid])
        volume = n * voxel_ml

        old91 = idx_comp91.loc[
            (subject, cid)
        ]

        old92 = idx_comp92.loc[
            (subject, cid)
        ]

        require(
            int(old91["병변voxel수"]) == n
            and int(old92["voxel수"]) == n
            and np.isclose(
                float(old91["병변부피_mL"]),
                volume,
                atol=1e-7,
                rtol=0
            )
            and np.isclose(
                float(old92["병변부피_mL"]),
                volume,
                atol=1e-7,
                rtol=0
            ),
            f"{subject} component {cid}: 병변 재현 실패"
        )

        require(
            size_group(volume)
            == old92["크기구간"],
            "병변 크기 구간 불일치"
        )

        box = boxes[cid - 1]

        local = (
            labels[box] == cid
        )

        brain_n = nvox(
            local & brain[box]
        )

        obs_n = nvox(
            local & observation[box]
        )

        valid_n = nvox(
            local & (valid_count[box] > 0)
        )

        for actual, expected in [
            (
                pct(brain_n, n),
                old92["뇌마스크포함률_pct"]
            ),
            (
                pct(obs_n, n),
                old92["CTP관측포함률_pct"]
            ),
            (
                pct(valid_n, n),
                old92["유효값포함률_pct"]
            )
        ]:

            require(
                np.isclose(
                    actual,
                    expected,
                    atol=1e-7,
                    rtol=0
                ),
                "27-92 연결성분 포함률 재현 실패"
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

            "유효값포함률_pct":
                pct(valid_n, n),

            "완전평가불가":
                valid_n == 0,

            "27_91_27_92개별재현":
                True
        })

    # -------------------------------------------------------------------------
    # 13-6. 관류지도별 특징 계산 및 평가
    # -------------------------------------------------------------------------

    for m in MAPS:

        print(
            "관류지도 분석:",
            m,
            flush=True
        )

        arr = perfusion[m]
        vm = valid[m]

        # 정답과 무관하게 고정된
        # 환자 내부 정규화 상수

        valid_values = np.abs(
            arr[vm]
        )

        scale = (
            float(
                np.median(valid_values)
            )
            if valid_values.size
            else 0.0
        )

        epsilon = max(
            1e-6,
            NORMALIZATION_EPS_FRACTION
            * scale
        )

        del valid_values

        # 초기 영상 및 유효값만 사용하는
        # 정답 독립적 주변 조직 특징

        local2, window2 = local_mean(
            arr,
            vm,
            spacing,
            2.0
        )

        local5, window5 = local_mean(
            arr,
            vm,
            spacing,
            5.0
        )

        current_local.append({
            "환자": subject,
            "관류지도": m,
            "정규화epsilon": epsilon,
            "2mm창크기": str(window2),
            "5mm창크기": str(window5),

            "2mm유효voxel수":
                nvox(np.isfinite(local2)),

            "5mm유효voxel수":
                nvox(np.isfinite(local5)),

            "정답기반특징계산":
                False
        })

        # 지도별 원거리 비교 후보를 한 번만 구성
        # 반복적인 전체 영상 순회를 줄입니다.

        far_pool = np.flatnonzero(
            (far_nonlesion & vm).ravel()
        )

        roi_cache = {}

        for cid in range(
            1, n_components + 1
        ):

            n = int(sizes[cid])

            volume = n * voxel_ml

            size = size_group(volume)

            box = boxes[cid - 1]

            margin = (
                np.ceil(
                    5.0 / spacing
                ).astype(int) + 2
            )

            crop = tuple(
                slice(
                    max(
                        0,
                        s.start - int(mg)
                    ),
                    min(
                        ref.shape[axis],
                        s.stop + int(mg)
                    )
                )
                for axis, (s, mg)
                in enumerate(
                    zip(box, margin)
                )
            )

            offset = np.array(
                [s.start for s in crop],
                dtype=np.int32
            )

            local_component = (
                labels[crop] == cid
            )

            local_distance = (
                ndi.distance_transform_edt(
                    ~local_component,
                    sampling=spacing
                )
            )

            local_nonlesion = (
                brain[crop]
                & ~lesion[crop]
            )

            local_valid = vm[crop]

            ring02 = (
                local_nonlesion
                & local_valid
                & (local_distance > 0)
                & (local_distance <= 2.0)
            )

            ring25 = (
                local_nonlesion
                & local_valid
                & (local_distance > 2.0)
                & (local_distance <= 5.0)
            )

            positive_all = (
                np.argwhere(
                    local_component
                    & local_valid
                ) + offset
            )

            positive_total = len(
                positive_all
            )

            pos_indices = sample_indices(
                np.arange(positive_total),
                MAX_POSITIVE,
                rng
            )

            positive = positive_all[
                pos_indices
            ]

            pos_features, _ = feature_values(
                positive,
                arr,
                vm,
                brain,
                ref,
                plane,
                local2,
                local5,
                DIRECTION[m],
                epsilon
            )

            # 동일 ROI 평가에서는
            # 병변 자체도 같은 ROI로 제한합니다.

            roi_labels = atlas[crop][
                local_component
            ]

            roi_labels = roi_labels[
                roi_labels > 0
            ]

            dominant_roi = 0

            if roi_labels.size:

                ids, counts = np.unique(
                    roi_labels,
                    return_counts=True
                )

                dominant_roi = int(
                    ids[np.argmax(counts)]
                )

            if dominant_roi > 0:

                roi_positive_all = (
                    positive_all[
                        get_values(
                            atlas,
                            positive_all
                        ) == dominant_roi
                    ]
                )

                roi_idx = sample_indices(
                    np.arange(
                        len(roi_positive_all)
                    ),
                    MAX_POSITIVE,
                    rng
                )

                roi_positive = (
                    roi_positive_all[roi_idx]
                )

                if dominant_roi not in roi_cache:

                    roi_cache[
                        dominant_roi
                    ] = far_pool[
                        atlas_flat[far_pool]
                        == dominant_roi
                    ]

                roi_pool = roi_cache[
                    dominant_roi
                ]

            else:

                roi_positive_all = np.empty(
                    (0, 3), dtype=np.int32
                )

                roi_positive = np.empty(
                    (0, 3), dtype=np.int32
                )

                roi_pool = np.empty(
                    0, dtype=np.int64
                )

            roi_pos_features, _ = (
                feature_values(
                    roi_positive,
                    arr,
                    vm,
                    brain,
                    ref,
                    plane,
                    local2,
                    local5,
                    DIRECTION[m],
                    epsilon
                )
            )

            for region in REGIONS:

                if region in [
                    "RING_0_2mm",
                    "RING_2_5mm"
                ]:

                    ring = (
                        ring02
                        if region == "RING_0_2mm"
                        else ring25
                    )

                    neg_all = (
                        np.argwhere(ring)
                        + offset
                    )

                    neg_total = len(neg_all)

                    sample = sample_indices(
                        np.arange(neg_total),
                        MAX_CONTROL,
                        rng
                    )

                    negative = neg_all[sample]

                    pf = pos_features
                    p_total = positive_total

                elif region == "SAME_ARTERIAL_ROI":

                    neg_total = len(roi_pool)

                    negative = flat_to_xyz(
                        sample_indices(
                            roi_pool,
                            MAX_CONTROL,
                            rng
                        ),
                        ref.shape
                    )

                    pf = roi_pos_features

                    p_total = len(
                        roi_positive_all
                    )

                else:

                    neg_total = len(far_pool)

                    negative = flat_to_xyz(
                        sample_indices(
                            far_pool,
                            MAX_CONTROL,
                            rng
                        ),
                        ref.shape
                    )

                    pf = pos_features
                    p_total = positive_total

                nf, _ = feature_values(
                    negative,
                    arr,
                    vm,
                    brain,
                    ref,
                    plane,
                    local2,
                    local5,
                    DIRECTION[m],
                    epsilon
                )

                current_features.extend(
                    compare_features(
                        subject,
                        cid,
                        size,
                        m,
                        region,
                        pf,
                        nf,
                        plane["warning"],
                        p_total,
                        neg_total
                    )
                )

        del local2, local5
        del far_pool, roi_cache

        gc.collect()

    # 환자 전체 분석 성공 시에만 결과 반영

    require(
        len(current_features)
        == n_components
        * len(MAPS)
        * len(REGIONS)
        * len(FEATURES),
        "환자별 특징 비교행수 불일치"
    )

    plane_rows.append(
        plane_row
    )

    pair_rows.extend(
        current_pairs
    )

    component_rows.extend(
        current_components
    )

    feature_rows.extend(
        current_features
    )

    local_rows.extend(
        current_local
    )

    patient_rows.append({
        "환자": subject,
        "validation_fold": int(
            fold_map[subject]
        ),
        "상태": "SUCCESS",
        "병변연결성분수": n_components,

        "병변부피_mL":
            nvox(lesion) * voxel_ml,

        "정중면품질경고":
            plane["warning"],

        "특징비교행수":
            len(current_features)
    })

    print(
        "정중면 QC 반사 뇌 포함률:",
        round(
            plane["qc_overlap"] * 100,
            3
        )
    )

    print(
        "정중면 경고:",
        plane["warning"]
    )

    print(
        "병변 연결성분:",
        n_components
    )

    print(
        "특징 비교행:",
        len(current_features)
    )

    print("환자 처리: SUCCESS")


# =============================================================================
# 14. 개발군 71명 실행
# =============================================================================

print("\n[4] 개발군 비대칭 특징 분석 시작")

for index, subject in enumerate(
    sorted(dev), 1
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

        pd.DataFrame(
            error_rows,
            columns=[
                "환자", "오류", "상세"
            ]
        ).to_csv(
            OUT / "99_처리오류.csv",
            index=False,
            encoding="utf-8-sig"
        )


# =============================================================================
# 15. 결과 저장 및 개별 병변 재현 확인
# =============================================================================

print("\n[5] 결과 저장")

save_csv(
    plane_rows,
    "04_정중면후보_QC.csv"
)

save_csv(
    pair_rows,
    "05_관류지도별_좌우대응가능성.csv"
)

save_csv(
    component_rows,
    "06_연결성분별_재현성검증.csv"
)

save_csv(
    feature_rows,
    "07_연결성분별_비대칭특징비교.csv"
)

save_csv(
    local_rows,
    "08_국소특징계산기록.csv"
)

save_csv(
    access_rows,
    "09_실제영상접근기록.csv"
)

save_csv(
    grid_rows,
    "10_영상격자검증.csv"
)

require(
    not error_rows
    and len(patient_rows) == 71
    and {
        r["환자"] for r in patient_rows
    } == dev,
    f"개발군 처리 실패. 개별 오류를 확인하세요. {OUT / '99_처리오류.csv'}"
)

component_df = pd.DataFrame(
    component_rows
)

feature_df = pd.DataFrame(
    feature_rows
)

assert_unique(
    component_df,
    ["환자", "연결성분"],
    "연결성분 중복"
)

assert_unique(
    feature_df,
    [
        "환자",
        "연결성분",
        "관류지도",
        "비교영역",
        "특징"
    ],
    "특징 비교 중복"
)

require(
    len(component_df) == 960
    and set(zip(
        component_df["환자"],
        component_df["연결성분"]
    )) == set(idx_comp92.index),
    "이전 연결성분 개별 재현 실패"
)

require(
    component_df["크기구간"]
    .value_counts().to_dict()
    == {
        "<=1mL": 860,
        "1-5mL": 50,
        ">5mL": 50
    },
    "크기별 연결성분 재현 실패"
)

require(
    np.isclose(
        component_df["병변부피_mL"].sum(),
        summary92["정답전체병변부피_mL"],
        atol=1e-3,
        rtol=0
    ),
    "전체 병변 부피 불일치"
)

expected_feature_rows = (
    960
    * len(MAPS)
    * len(REGIONS)
    * len(FEATURES)
)

require(
    len(feature_df)
    == expected_feature_rows,
    "전체 특징 비교행수 불일치"
)

raw_check = feature_df.loc[
    (feature_df["특징"] == "RAW")
    & feature_df["평가가능"]
]

require(
    np.allclose(
        raw_check["Delta_AUROC"],
        0.0
    ),
    "RAW 자기 비교에서 성능 차이 발생"
)

print("연결성분 개별 재현: PASS")
print("특징 비교행:", len(feature_df))


# =============================================================================
# 16. 환자 단위 paired AUROC 비교
# =============================================================================

print("\n[6] 환자 단위 paired 분석")

keys = [
    "크기구간",
    "관류지도",
    "비교영역",
    "특징"
]

evaluable = feature_df.loc[
    feature_df["평가가능"]
    & np.isfinite(
        feature_df["Delta_AUROC"]
    )
].copy()

patient_metrics = (
    evaluable.groupby(
        ["환자"] + keys,
        as_index=False
    )
    .agg(
        RAW_AUROC=(
            "공통_RAW_AUROC",
            "mean"
        ),

        FEATURE_AUROC=(
            "공통_FEATURE_AUROC",
            "mean"
        ),

        Delta_AUROC=(
            "Delta_AUROC",
            "mean"
        ),

        평가연결성분수=(
            "Delta_AUROC",
            "size"
        ),

        평균병변공통평가비율_pct=(
            "병변공통평가비율_pct",
            "mean"
        )
    )
)

save_csv(
    patient_metrics,
    "11_환자단위_paired_AUROC.csv"
)


def bootstrap_mean(values, rng):

    x = np.asarray(
        values,
        dtype=np.float64
    )

    x = x[np.isfinite(x)]

    if len(x) < 2:

        return np.nan, np.nan

    indices = rng.integers(
        0,
        len(x),
        size=(BOOTSTRAP_N, len(x))
    )

    means = x[indices].mean(
        axis=1
    )

    return tuple(
        np.percentile(
            means,
            [2.5, 97.5]
        )
    )


def summarize_features(frame, mode):

    rng = np.random.default_rng(
        SEED
    )

    eligible = frame.loc[
        frame["평가가능"]
    ].copy()

    p = (
        eligible.groupby(
            ["환자"] + keys,
            as_index=False
        )
        .agg(
            raw=("공통_RAW_AUROC", "mean"),
            feature=("공통_FEATURE_AUROC", "mean"),
            delta=("Delta_AUROC", "mean")
        )
    )

    results = []

    for group_keys, g in frame.groupby(
        keys,
        sort=True
    ):

        g_eval = g.loc[
            g["평가가능"]
        ]

        selected = p.copy()

        for col, value in zip(
            keys, group_keys
        ):

            selected = selected.loc[
                selected[col] == value
            ]

        delta = selected[
            "delta"
        ].to_numpy()

        lo, hi = bootstrap_mean(
            delta, rng
        )

        results.append({
            **dict(
                zip(keys, group_keys)
            ),

            "분석집단": mode,

            "전체연결성분수":
                len(g),

            "평가가능연결성분수":
                len(g_eval),

            "평가가능환자수":
                len(selected),

            "공통_RAW_환자평균AUROC":
                selected["raw"].mean(),

            "공통_FEATURE_환자평균AUROC":
                selected["feature"].mean(),

            "환자평균_Delta_AUROC":
                selected["delta"].mean(),

            "Delta_95CI_lower":
                lo,

            "Delta_95CI_upper":
                hi,

            "개선환자수":
                int(
                    (selected["delta"] > 0).sum()
                ),

            "감소환자수":
                int(
                    (selected["delta"] < 0).sum()
                ),

            "평균병변공통평가비율_pct":
                g["병변공통평가비율_pct"].mean(),

            "평균비병변공통평가비율_pct":
                g["비병변공통평가비율_pct"].mean(),

            "평가불가연결성분수":
                len(g) - len(g_eval)
        })

    return pd.DataFrame(results)


summary_all = summarize_features(
    feature_df,
    "ALL_DEVELOPMENT"
)

# 정중면 경고 여부에 따른 결과는
# 민감도 분석으로만 사용합니다.
# 해당 환자를 개발군에서 제거하지 않습니다.

summary_no_warning = summarize_features(
    feature_df.loc[
        ~feature_df["정중면품질경고"]
    ],
    "NO_PLANE_WARNING"
)

summary_warning = summarize_features(
    feature_df.loc[
        feature_df["정중면품질경고"]
    ],
    "PLANE_WARNING"
)

summary = pd.concat(
    [
        summary_all,
        summary_no_warning,
        summary_warning
    ],
    ignore_index=True
)

save_csv(
    summary,
    "12_비대칭특징_종합요약.csv"
)

small_summary = summary.loc[
    summary["크기구간"] == "<=1mL"
].copy()

save_csv(
    small_summary,
    "13_작은병변_비대칭특징요약.csv"
)

# 핵심 분석: 주변 조직과 실제 작은 병변의 비교

local_small = small_summary.loc[
    (small_summary["분석집단"] == "ALL_DEVELOPMENT")
    & small_summary["비교영역"].isin(
        ["RING_0_2mm", "RING_2_5mm"]
    )
].copy()

save_csv(
    local_small,
    "14_작은병변_국소구분력요약.csv"
)


# =============================================================================
# 17. 신규 특징의 평가 가능 범위 검증
# =============================================================================

coverage_rows = []

for group_keys, g in feature_df.groupby(
    keys,
    sort=True
):

    eligible = g.loc[
        g["평가가능"]
    ]

    coverage_rows.append({
        **dict(
            zip(keys, group_keys)
        ),

        "전체연결성분수":
            len(g),

        "평가가능연결성분수":
            len(eligible),

        "평가가능연결성분비율_pct":
            pct(
                len(eligible),
                len(g)
            ),

        "병변공통voxel수":
            int(
                g["공통병변voxel수"].sum()
            ),

        "표본병변voxel수":
            int(
                g["표본병변voxel수"].sum()
            ),

        "표본가중병변공통평가비율_pct":
            pct(
                int(
                    g["공통병변voxel수"].sum()
                ),
                int(
                    g["표본병변voxel수"].sum()
                )
            )
    })

save_csv(
    coverage_rows,
    "15_특징별_평가가능성요약.csv"
)


# =============================================================================
# 18. 정중면 추정 결과 종합
# =============================================================================

plane_df = pd.DataFrame(
    plane_rows
)

pair_df = pd.DataFrame(
    pair_rows
)

plane_summary = []

for metric in [
    "fit_반사뇌포함률",
    "QC_반사뇌포함률",
    "단순정중면_반사뇌포함률",
    "정중면_minus2mm_포함률",
    "정중면_plus2mm_포함률",
    "NCCT_대칭상관계수",
    "뇌대응가능비율_pct",
    "기울기_deg"
]:

    x = pd.to_numeric(
        plane_df[metric],
        errors="coerce"
    ).dropna()

    plane_summary.append({
        "지표": metric,
        "유효환자수": len(x),
        "평균": x.mean(),
        "중앙값": x.median(),
        "최소": x.min(),
        "최대": x.max()
    })

save_csv(
    plane_summary,
    "16_정중면후보_종합요약.csv"
)

pair_summary = (
    pair_df.groupby(
        "관류지도",
        as_index=False
    )
    .agg(
        환자수=("환자", "nunique"),

        평균대응가능비율_pct=(
            "표본대응가능비율_pct",
            "mean"
        ),

        중앙대응가능비율_pct=(
            "표본대응가능비율_pct",
            "median"
        ),

        최소대응가능비율_pct=(
            "표본대응가능비율_pct",
            "min"
        ),

        평균roundtrip오차_mm=(
            "평균roundtrip오차_mm",
            "mean"
        )
    )
)

save_csv(
    pair_summary,
    "17_관류지도별_대응가능성종합.csv"
)


# =============================================================================
# 19. 환자별 우선 QC 대상 기록
# =============================================================================

priority = plane_df.loc[
    plane_df["정중면품질경고"]
    | plane_df["환자"].isin(
        PRIORITY_SUBJECTS
    )
].copy()

priority["수동해부학적검토"] = "PENDING"

priority["최종좌우대응승인"] = False

save_csv(
    priority,
    "18_우선QC대상.csv"
)


# =============================================================================
# 20. 입력 자료 무결성 및 접근 순서 검증
# =============================================================================

print("\n[7] 입력 자료 보존 및 접근 검증")

integrity_rows = []

for (subject, role), record in input_hashes.items():

    path = validate_path(
        subject,
        role,
        record["path"]
    )

    after_sha = sha256_file(path)

    integrity_rows.append({
        "환자": subject,
        "역할": role,
        "경로": str(path),

        "SHA256_before":
            record["sha256"],

        "SHA256_after":
            after_sha,

        "변경없음":
            after_sha == record["sha256"],

        "이전단계SHA256일치":
            after_sha
            == manifest[(subject, role)]["sha256"]
    })

for path, old_sha in protected_hashes.items():

    after_sha = sha256_file(
        Path(path)
    )

    integrity_rows.append({
        "환자": None,
        "역할": "PROTECTED_METADATA",
        "경로": path,
        "SHA256_before": old_sha,
        "SHA256_after": after_sha,
        "변경없음": after_sha == old_sha,
        "이전단계SHA256일치": None
    })

save_csv(
    integrity_rows,
    "19_입력무결성검증.csv"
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
    "영상 반복 또는 중복 접근"
)

held_access = int(
    access_df["환자"]
    .isin(holdout).sum()
)

outside_access = int(
    (~access_df["환자"].isin(dev)).sum()
)

order_ok = True

for subject, g in access_df.groupby(
    "환자"
):

    roles = g["역할"].tolist()

    if (
        len(roles) != 13
        or set(roles) != EXPECTED_ROLES
        or roles[-1] != "DWI_REFERENCE"
    ):

        order_ok = False

require(
    len(access_df) == 923
    and set(access_df["환자"]) == dev,
    "실제 영상 접근 수 불일치"
)

print("기존 자료 변경 없음:", unchanged)
print("보관군 영상 접근:", held_access)
print("정답 로딩 순서 검증:", order_ok)


# =============================================================================
# 21. 최종 필수조건 검증
# =============================================================================

conditions = {
    "합성데이터검증":
        synthetic_ok,

    "기존개발군71명":
        len(patient_rows) == 71,

    "처리오류0건":
        len(error_rows) == 0,

    "개별연결성분960개재현":
        len(component_df) == 960
        and component_df[
            "27_91_27_92개별재현"
        ].all(),

    "작은병변860개재현":
        int(
            (
                component_df["크기구간"]
                == "<=1mL"
            ).sum()
        ) == 860,

    "이전SHA256검증923개":
        len(input_hashes) == 923,

    "정중면후보71개":
        len(plane_rows) == 71,

    "관류지도별대응검증284개":
        len(pair_rows) == 284,

    "국소특징기록284개":
        len(local_rows) == 284,

    "특징비교행수":
        len(feature_df)
        == expected_feature_rows,

    "RAW자기비교차이0":
        bool(
            np.allclose(
                raw_check["Delta_AUROC"],
                0.0
            )
        ),

    "공통평가voxel수검증":
        bool(
            (
                feature_df["공통병변voxel수"]
                <= feature_df["표본병변voxel수"]
            ).all()
            and (
                feature_df["공통비병변voxel수"]
                <= feature_df["표본비병변voxel수"]
            ).all()
        ),

    "정답로딩순서":
        order_ok,

    "보관군미접근":
        held_access == 0,

    "허용외환자미접근":
        outside_access == 0,

    "입력자료보존":
        unchanged,

    "QC이미지생성":
        len(list(QC_DIR.glob("*.png")))
        == 2 * len(
            PRIORITY_SUBJECTS & dev
        )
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
    "20_최종필수조건검증.csv"
)

for name, value in conditions.items():

    print(
        "[PASS]" if value else "[FAIL]",
        name
    )


# =============================================================================
# 22. 후속 연구 정책
# =============================================================================

save_json({
    "STEP": STEP,

    "analysis_status":
        "EXPLORATORY_ASYMMETRY_AUDIT",

    "technical_validation_passed":
        technical_ok,

    "actual_midplane_confirmed":
        False,

    "anatomical_correspondence_confirmed":
        False,

    "contralateral_tissue_assumed_normal":
        False,

    "unknown_as_normal":
        False,

    "reference_based_feature_generation":
        False,

    "reference_based_evaluation_sampling":
        True,

    "reference_based_threshold_optimization":
        False,

    "automatic_feature_selection":
        False,

    "automatic_patient_exclusion":
        False,

    "hard_exclusion_by_asymmetry":
        False,

    "hard_exclusion_by_ctp":
        False,

    "final_training_mask_approved":
        False,

    "final_asymmetry_features_approved":
        False,

    "holdout_access_allowed":
        False,

    "model_training_approved":
        False,

    "team_model_integration":
        False,

    "next_step":
        "27-94_CTA_ANATOMICAL_FEATURE_AUDIT",

    "STEP27_94_auto_execution":
        False,

    "notes": [
        "정중면은 뇌 마스크 대칭성 기반 후보입니다.",
        "반사 뇌 포함률은 실제 해부학적 정합 정확도가 아닙니다.",
        "반대쪽 조직이 정상이라고 가정하지 않습니다.",
        "정답 기반 ring 및 비병변 표본은 평가 전용입니다.",
        "paired AUROC는 동일 voxel에서 계산합니다.",
        "신뢰구간은 탐색적 환자 단위 bootstrap 결과입니다.",
        "결과를 이용한 특징 자동 채택을 수행하지 않습니다."
    ]

}, "21_후속연구정책.json")


# =============================================================================
# 23. 최종 검증 요약
# =============================================================================

final_summary = {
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
        int(
            (
                component_df["크기구간"]
                == "<=1mL"
            ).sum()
        ),

    "1_5mL연결성분수":
        int(
            (
                component_df["크기구간"]
                == "1-5mL"
            ).sum()
        ),

    "5mL초과연결성분수":
        int(
            (
                component_df["크기구간"]
                == ">5mL"
            ).sum()
        ),

    "정답전체병변부피_mL":
        float(
            component_df[
                "병변부피_mL"
            ].sum()
        ),

    "개별연결성분재현":
        True,

    "정중면후보수":
        len(plane_rows),

    "정중면품질경고환자수":
        int(
            plane_df[
                "정중면품질경고"
            ].sum()
        ),

    "평균정중면QC반사뇌포함률":
        finite_or_none(
            plane_df[
                "QC_반사뇌포함률"
            ].mean()
        ),

    "평균단순정중면반사뇌포함률":
        finite_or_none(
            plane_df[
                "단순정중면_반사뇌포함률"
            ].mean()
        ),

    "지도별대응가능성검증행수":
        len(pair_rows),

    "특징종류수":
        len(FEATURES),

    "특징비교행수":
        len(feature_df),

    "평가가능특징비교행수":
        int(
            feature_df[
                "평가가능"
            ].sum()
        ),

    "실제영상접근수":
        len(access_df),

    "이전단계SHA256일치영상수":
        len(input_hashes),

    "QC이미지수":
        len(list(QC_DIR.glob("*.png"))),

    "보관군영상접근수":
        held_access,

    "허용외환자접근수":
        outside_access,

    "입력자료변경없음":
        unchanged,

    "정답로딩순서검증":
        order_ok,

    "정답기반정중면추정":
        False,

    "정답기반평가표본선택":
        True,

    "정답기반특징계산":
        False,

    "신규모델학습":
        False,

    "팀원모델통합":
        False,

    "환자자동제외수":
        0,

    "실제정중면확정":
        False,

    "해부학적좌우대응확정":
        False,

    "실제CTP관측범위확정":
        False,

    "최종학습특징승인":
        False,

    "최종학습마스크승인":
        False,

    "기술적조건충족":
        technical_ok,

    "STEP27_94자동실행":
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
    final_summary,
    "22_최종검증요약.json"
)

print("\n" + "=" * 90)
print("STEP 27-93 최종 결과")
print("=" * 90)

print(
    json.dumps(
        final_summary,
        ensure_ascii=False,
        indent=2
    )
)

print("\n[작은 병변의 국소 구분력 비교]")

print(
    local_small.loc[
        local_small["특징"].isin([
            "SIGNED_DIFFERENCE",
            "NORMALIZED_DIFFERENCE",
            "LOCAL_DIFFERENCE_2MM",
            "LOCAL_DIFFERENCE_5MM"
        ]),
        [
            "관류지도",
            "비교영역",
            "특징",
            "평가가능환자수",
            "공통_RAW_환자평균AUROC",
            "공통_FEATURE_환자평균AUROC",
            "환자평균_Delta_AUROC"
        ]
    ].to_string(index=False)
)

print("\n[관류지도별 좌우 대응 가능성]")

print(
    pair_summary.to_string(index=False)
)

print("\n결과 저장 폴더:", OUT)

print("\n주의사항:")
print("정중면은 탐색적 후보이며 실제 해부학적 정합 승인이 아닙니다.")
print("반대쪽 대응 조직을 정상으로 가정하지 않았습니다.")
print("AUROC는 학습 모델의 독립 평가 성능이 아닙니다.")
print("정답 기반 비교 영역을 학습 입력 특징으로 사용하지 않습니다.")
print("최종 학습 특징 및 마스크는 승인하지 않았습니다.")
print("27-94는 자동 실행하지 않습니다.")

require(
    technical_ok,
    "27-93 기술적 필수조건 미충족"
)
