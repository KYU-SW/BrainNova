
from pathlib import Path
from datetime import datetime
import hashlib
import json
import gc
import traceback
import re
import os

import numpy as np
import pandas as pd
import nibabel as nib
import torch

from scipy import ndimage as ndi

os.environ["MPLBACKEND"] = "Agg"
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Patch


# ============================================================
# 0. 기본 설정
# ============================================================

STEP = "27-90B-2"

BASE = Path(
    r"D:\Brain(Dataset)\Brain\ISLES24_outputs_v7"
    r"\atlas_batch\20261105_231601"
)

PILOT = BASE / (
    "27_90B_brain_domain_reconstruction_pilot_"
    "20261201_002721_112957"
)

SPLIT = BASE / (
    "27_25_exploratory_baseline_"
    "20261115_042915_671523"
) / "27_25_patient_split.csv"

FOLD = SPLIT.parent / "27_25_development_folds.csv"

STAMP = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

OUT = BASE / (
    "27_90B_2_high_HU_boundary_audit_" + STAMP
)

QC_DIR = OUT / "고강도HU_QC"
QC_DIR.mkdir(parents=True, exist_ok=False)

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

DISTANCE_BINS = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 5),
    (5, np.inf),
]

CONNECTIVITY = ndi.generate_binary_structure(3, 3)

# 기존 결과 수정 및 자동 승인 금지
ALLOW_MASK_MODIFICATION = False
ALLOW_AUTO_APPROVAL = False
ALLOW_HOLDOUT_ACCESS = False
ALLOW_MODEL_TRAINING = False
ALLOW_NEW_INFERENCE = False

if not torch.cuda.is_available():
    raise RuntimeError(
        f"CUDA GPU를 사용할 수 없습니다. 현재 PyTorch {torch.__version__}. "
        "연구용 .venv_brain_27_43 환경과 NVIDIA GPU 설정을 확인하세요."
    )
DEVICE = torch.device("cuda:0")
장치이름 = torch.cuda.get_device_name(DEVICE)
print(f"GPU: {장치이름} | PyTorch {torch.__version__} | CUDA {torch.version.cuda}", flush=True)


# ============================================================
# 1. 공통 함수
# ============================================================

def sha256_file(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def save_csv(rows, name):
    pd.DataFrame(rows).to_csv(
        OUT / name,
        index=False,
        encoding="utf-8-sig"
    )


def save_json(obj, name):
    with open(
        OUT / name,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            obj,
            f,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        )


def read_csv(path):
    return pd.read_csv(
        path,
        encoding="utf-8-sig"
    )


def normalize_subject(value):
    s = str(value).strip()

    m = re.fullmatch(
        r"(?:sub-)?stroke(\d+)", s
    )

    if m:
        return "sub-stroke" + m.group(1).zfill(4)

    if re.fullmatch(r"\d+(?:\.0)?", s):
        return (
            "sub-stroke"
            + str(int(float(s))).zfill(4)
        )

    return s


def subject_column(df):
    for col in [
        "환자", "subject", "patient_id",
        "환자ID", "환자_ID"
    ]:
        if col in df.columns:
            return col

    raise RuntimeError(
        "환자 식별 컬럼을 확인할 수 없음: "
        + str(df.columns.tolist())
    )


def pct(a, b):
    return float(100 * a / b) if b else None


def volume(mask, voxel_ml):
    return float(np.count_nonzero(mask) * voxel_ml)


def finite_float(x):
    x = float(x)
    return x if np.isfinite(x) else None


def describe_path(path):
    return {
        "경로": str(path),
        "파일크기_bytes": path.stat().st_size,
        "SHA256": sha256_file(path)
    }


def is_nifti(value):
    s = str(value).lower().strip()
    return s.endswith(".nii.gz") or s.endswith(".nii")


def check_subject_path(path, subject):
    ids = set(re.findall(
        r"sub-stroke\d+", str(path).lower()
    ))

    if ids != {subject.lower()}:
        raise RuntimeError(
            f"환자 경로 불일치: {subject}, {path}"
        )


print("=" * 78)
print(f"{STEP}. HD-CTBET 고강도 HU 및 경계 품질 검증")
print("=" * 78)
print("결과 폴더:", OUT)


# ============================================================
# 2. 환자 분할 및 PILOT 결과 검증
# ============================================================

print("\n[1] 환자 분할 및 PILOT 결과 검증")

if not PILOT.is_dir():
    raise FileNotFoundError(f"파일럿 완료 폴더 없음. {PILOT}")
for p in (SPLIT, FOLD):
    if not p.is_file():
        raise FileNotFoundError(f"환자 분할 또는 폴드 파일 없음. {p}")

split_df = read_csv(SPLIT)

sid_col = subject_column(split_df)

split_df[sid_col] = (
    split_df[sid_col].map(normalize_subject)
)

if split_df[sid_col].duplicated().any():
    raise RuntimeError("환자 분할 중복 발견")

dev = set(
    split_df.loc[
        split_df["split"] == "개발자료",
        sid_col
    ]
)

holdout = set(
    split_df.loc[
        split_df["split"] == "보관평가자료",
        sid_col
    ]
)

assert len(dev) == 71
assert len(holdout) == 18
assert not dev.intersection(holdout)
assert set(SUBJECTS).issubset(dev)
assert not set(SUBJECTS).intersection(holdout)

fold_df = read_csv(FOLD)
if (
    not {"subject", "validation_fold"} <= set(fold_df.columns)
    or len(fold_df) != len(dev)
    or set(fold_df["subject"].map(normalize_subject)) != dev
    or set(fold_df["validation_fold"]) != {1, 2, 3, 4, 5}
):
    raise ValueError(f"개발군 5개 폴드 기록 불일치. {FOLD}")

PILOT_RESULT = PILOT / "04_환자별_검사결과.csv"
PILOT_QC = PILOT / "09_수동QC기록표.csv"
PILOT_SUMMARY = PILOT / "13_최종검증요약.json"
WEIGHTS_CSV = PILOT / "14_모델가중치_후보재현성기록.csv"
PILOT_INPUT = PILOT / "01_입력영상_경로검증.csv"
PILOT_MASK = PILOT / "10_신규마스크_저장경로.csv"

for p in [
    PILOT_RESULT,
    PILOT_QC,
    PILOT_SUMMARY,
    WEIGHTS_CSV,
    PILOT_INPUT,
    PILOT_MASK,
]:
    if not p.is_file():
        raise FileNotFoundError(p)

pilot_df = read_csv(PILOT_RESULT)
pc = subject_column(pilot_df)

pilot_df[pc] = pilot_df[pc].map(normalize_subject)

assert not pilot_df[pc].duplicated().any()
assert set(pilot_df[pc]) == set(SUBJECTS)

qc_df = read_csv(PILOT_QC)
qc_col = subject_column(qc_df)

assert set(
    qc_df[qc_col].map(normalize_subject)
) == set(SUBJECTS)

assert len(qc_df) == len(SUBJECTS)

protected = [
    SPLIT,
    FOLD,
    PILOT_RESULT,
    PILOT_QC,
    PILOT_SUMMARY,
    WEIGHTS_CSV,
    PILOT_INPUT,
    PILOT_MASK,
]

before_hashes = {
    str(p): sha256_file(p)
    for p in protected
}

print("개발군:", len(dev))
print("보관군:", len(holdout))
print("PILOT:", len(SUBJECTS))
print("환자 분할 검증: PASS")
print("기존 파일 SHA256 기록 완료")


# ============================================================
# 3. 기존 마스크 경로 확보
# ============================================================

print("\n[2] 기존 마스크 경로 검증")

# 실제 파일럿에서 기록한 입력 경로와 최종 저장 마스크를 사용합니다.
입력표 = read_csv(PILOT_INPUT)
마스크표 = read_csv(PILOT_MASK)
if not {"환자", "역할", "경로"} <= set(입력표.columns):
    raise ValueError(f"파일럿 입력 경로표의 필수 열 누락. {PILOT_INPUT}")
if not {"환자", "신규마스크경로", "신규마스크SHA256"} <= set(마스크표.columns):
    raise ValueError(f"파일럿 신규 마스크표의 필수 열 누락. {PILOT_MASK}")
for 검사표 in (입력표, 마스크표):
    검사표["환자"] = 검사표["환자"].map(normalize_subject)
    if set(검사표["환자"]) != set(SUBJECTS):
        raise ValueError("파일럿 입력 기록의 환자 구성이 다릅니다.")
if 입력표.duplicated(["환자", "역할"]).any() or 마스크표["환자"].duplicated().any():
    raise ValueError("파일럿 입력 또는 신규 마스크 기록에 중복이 있습니다.")
입력표 = 입력표.set_index(["환자", "역할"])
마스크표 = 마스크표.set_index("환자")

def recorded_nifti(value, subject, role):
    if not isinstance(value, str) or not is_nifti(value.strip()):
        raise ValueError(f"{subject} / {role}: NIfTI 경로 기록 오류")
    path = Path(value.strip())
    if not path.is_absolute():
        path = PILOT / path
    path = path.resolve()
    check_subject_path(path, subject)
    if not path.is_file():
        raise FileNotFoundError(f"{subject} / {role}: {path}")
    return str(path)

입력역할 = {
    "NCCT": "CT",
    "기존마스크": "Independent250",
    "동맥Atlas": "ATLAS",
    "BrainnetomeAtlas": "Brainnetome",
}
paths = []
path_errors = []

for subject in SUBJECTS:
    try:
        entry = {"환자": subject}
        for role, recorded_role in 입력역할.items():
            key = (subject, recorded_role)
            if key not in 입력표.index:
                raise ValueError(f"{subject} / {role}: 파일럿 입력 경로행 누락")
            entry[role] = recorded_nifti(입력표.loc[key, "경로"], subject, role)
        entry["신규마스크"] = recorded_nifti(
            마스크표.loc[subject, "신규마스크경로"], subject, "신규마스크"
        )
        expected = 마스크표.loc[subject, "신규마스크SHA256"]
        if not isinstance(expected, str) or sha256_file(entry["신규마스크"]) != expected.lower():
            raise ValueError(f"{subject}: 신규 마스크 SHA256 불일치")
        paths.append(entry)
        print("경로 확인:", subject)
    except (OSError, RuntimeError, ValueError) as 오류:
        path_errors.append({"환자": subject, "오류": str(오류)})
        print("경로 오류:", subject, 오류)

save_csv(paths, "01_입력영상_경로검증.csv")

if path_errors:
    save_csv(
        path_errors,
        "02_경로검증오류.csv"
    )

    raise RuntimeError(
        "마스크 경로 확정 실패. "
        "오류 CSV를 확인한 후 실행해야 함."
    )

assert len(paths) == 7


# ============================================================
# 4. 모델 가중치 재현성 재검증
# ============================================================

print("\n[3] 모델 가중치 SHA256 재검증")

weight_df = read_csv(WEIGHTS_CSV)
weight_rows = []

for _, row in weight_df.iterrows():

    values = [
        str(v).strip()
        for v in row.values
        if not pd.isna(v)
    ]

    names = [
        v for v in values
        if Path(v).name in [
            "CT_0.model",
            "CT_0.model.pkl"
        ]
    ]

    if not names:
        continue

    file_names = {
        Path(v).name for v in names
    }

    if len(file_names) != 1:
        continue

    file_name = next(iter(file_names))

    actual_paths = set()

    for v in values:
        try:
            p = Path(v)

            if (
                p.name == file_name
                and p.is_absolute()
                and p.is_file()
            ):
                actual_paths.add(p.resolve())

        except (OSError, ValueError):
            continue

    hashes = {
        v.lower() for v in values
        if re.fullmatch(r"[0-9a-fA-F]{64}", v)
    }

    expected = (
        next(iter(hashes))
        if len(hashes) == 1 else None
    )

    actual = None
    actual_path = None

    if len(actual_paths) == 1:
        actual_path = next(iter(actual_paths))
        actual = sha256_file(actual_path)

    verified = bool(
        expected and actual
        and expected == actual
    )

    weight_rows.append({
        "파일명": file_name,
        "실제경로": (
            str(actual_path)
            if actual_path else None
        ),
        "기존SHA256": expected,
        "현재SHA256": actual,
        "SHA256일치": verified,
        "상태": "PASS" if verified else "REVIEW"
    })

save_csv(
    weight_rows,
    "03_모델가중치_SHA256재검증.csv"
)

verified_names = {
    r["파일명"] for r in weight_rows
    if r["SHA256일치"]
}

weights_verified = (
    verified_names
    == {"CT_0.model", "CT_0.model.pkl"}
    and len(weight_rows) == 2
    and all(
        r["SHA256일치"] for r in weight_rows
    )
)

print("가중치 재현성:", (
    "PASS" if weights_verified else "REVIEW"
))

# 가중치 불일치 또는 경로 미확정 상태에서도
# 기존 마스크의 독립적인 품질 분석은 가능하다.
# 단, 전체 실행 승인은 금지한다.


# ============================================================
# 5. 영상 로딩 및 격자 검증
# ============================================================

def load_ct(path):
    img = nib.load(str(path))

    if len(img.shape) != 3:
        raise RuntimeError("NCCT가 3D 영상이 아님")

    if img.header.get_xyzt_units()[0] != "mm":
        raise RuntimeError("NCCT 공간 단위 미확정")

    data = img.get_fdata(dtype=np.float32)

    if not np.isfinite(data).all():
        raise RuntimeError("NCCT 비유한 값 존재")

    return img, data


def load_binary(path, ref):
    img = nib.load(str(path))

    if img.shape != ref.shape:
        raise RuntimeError(
            f"마스크 shape 불일치: {path}"
        )

    if not np.allclose(
        img.affine, ref.affine,
        atol=1e-4, rtol=0
    ):
        raise RuntimeError(
            f"마스크 affine 불일치: {path}"
        )

    data = img.get_fdata(dtype=np.float32)

    if not np.isfinite(data).all():
        raise RuntimeError(
            f"마스크 비유한 값: {path}"
        )

    if not np.isin(data, [0, 1]).all():
        raise RuntimeError(
            f"이진 마스크가 아님: {path}"
        )

    mask = data > 0

    if not mask.any():
        raise RuntimeError(
            f"빈 마스크: {path}"
        )

    return mask


def load_atlas(path, ref):
    img = nib.load(str(path))

    if img.shape != ref.shape:
        raise RuntimeError("Atlas shape 불일치")

    if not np.allclose(
        img.affine, ref.affine,
        atol=1e-4, rtol=0
    ):
        raise RuntimeError("Atlas affine 불일치")

    data = img.get_fdata(dtype=np.float32)

    if not np.isfinite(data).all():
        raise RuntimeError("Atlas 비유한 값 존재")

    return data > 0


def spatial_info(img):
    A = img.affine[:3, :3]
    G = A.T @ A

    spacing = np.sqrt(np.diag(G))

    if np.any(spacing <= 0):
        raise RuntimeError("잘못된 voxel spacing")

    # EDT는 직교 축 격자에서만 물리적 거리를 계산한다.
    normalized = G / np.outer(spacing, spacing)

    if not np.allclose(
        normalized, np.eye(3),
        atol=1e-4, rtol=0
    ):
        raise RuntimeError(
            "비직교 affine: EDT 물리적 거리 계산 보류"
        )

    voxel_ml = (
        abs(np.linalg.det(A)) / 1000.0
    )

    return spacing, float(voxel_ml)


# ============================================================
# 6. 마스크 경계 거리 및 연결요소 분석
# ============================================================

@torch.inference_mode()
def mask_distance(mask, spacing):
    """축별 제곱 거리의 최솟값을 CUDA에서 계산합니다."""
    distances = np.zeros(mask.shape, dtype=np.float32)
    if not mask.any():
        return distances

    # 마스크의 바깥층 한 복셀을 포함하면 안쪽의 최단 거리를 구할 수 있습니다.
    bounds = []
    for axis in range(mask.ndim):
        other = tuple(i for i in range(mask.ndim) if i != axis)
        occupied = np.flatnonzero(mask.any(axis=other))
        bounds.append(slice(int(occupied[0]), int(occupied[-1]) + 1))
    bounds = tuple(bounds)

    padded = np.pad(mask[bounds], 1, mode="constant", constant_values=False)
    inside = torch.as_tensor(np.ascontiguousarray(padded), device=DEVICE)
    squared = torch.zeros(inside.shape, device=DEVICE, dtype=torch.float64)
    squared.masked_fill_(inside, torch.inf)
    del inside

    for axis, step_mm in enumerate(spacing):
        lines = squared.movedim(axis, -1).contiguous()
        n = lines.shape[-1]
        flat = lines.reshape(-1, n)
        updated = torch.empty_like(flat)
        positions = torch.arange(n, device=DEVICE, dtype=torch.float64)
        cost = ((positions[:, None] - positions[None, :]) * float(step_mm)).square()

        # 한 번에 계산하는 줄 수를 제한해 GPU 임시 메모리를 줄입니다.
        batch_size = max(1, 4_194_304 // (n * n))
        for start in range(0, len(flat), batch_size):
            stop = start + batch_size
            updated[start:stop] = (flat[start:stop, None, :] + cost).amin(dim=-1)
        squared = updated.view(lines.shape).movedim(-1, axis)

    distances[bounds] = squared.sqrt_()[1:-1, 1:-1, 1:-1].float().cpu().numpy()
    return distances


def cc_summary(mask):
    if not mask.any():
        return 0, 0, None

    labels, n = ndi.label(
        mask, structure=CONNECTIVITY
    )

    counts = np.bincount(labels.ravel())
    counts[0] = 0

    largest = int(counts.max())

    result = (
        int(n),
        largest,
        pct(largest, int(mask.sum()))
    )

    del labels, counts
    return result


def component_details(
    subject, threshold, mask, ct, dist,
    affine, voxel_ml
):
    labels, n = ndi.label(
        mask, structure=CONNECTIVITY
    )

    if n == 0:
        return []

    counts = np.bincount(labels.ravel())
    counts[0] = 0

    # 20개 최대 연결요소를 공간적으로 검토
    selected = np.argsort(
        counts[1:]
    )[::-1][:20] + 1

    slices = ndi.find_objects(labels)
    rows = []

    for rank, label_id in enumerate(
        selected, start=1
    ):
        sl = slices[label_id - 1]

        if sl is None:
            continue

        local = labels[sl] == label_id

        coords = np.argwhere(local)
        starts = np.array(
            [x.start for x in sl]
        )

        centroid = coords.mean(axis=0) + starts

        world = nib.affines.apply_affine(
            affine, centroid
        )

        h = ct[sl][local]
        d = dist[sl][local]

        rows.append({
            "환자": subject,
            "HU임계값": threshold,
            "크기순위": rank,
            "연결요소ID": int(label_id),
            "voxel수": int(counts[label_id]),
            "부피_mL": float(
                counts[label_id] * voxel_ml
            ),
            "평균HU": float(h.mean()),
            "최대HU": float(h.max()),
            "경계거리_중앙값_mm": float(
                np.median(d)
            ),
            "경계거리_최대_mm": float(d.max()),
            "2mm이내비율_pct": pct(
                int((d <= 2).sum()), len(d)
            ),
            "중심_RAS_X_mm": float(world[0]),
            "중심_RAS_Y_mm": float(world[1]),
            "중심_RAS_Z_mm": float(world[2]),
            "실제조직종류확정": False
        })

    del labels
    return rows


# ============================================================
# 7. QC 시각화 함수
# ============================================================

def canonical(data, ref):
    img = nib.Nifti1Image(
        data, ref.affine
    )

    return np.asarray(
        nib.as_closest_canonical(img).dataobj
    )


def plane(data, axis, index):
    return np.take(
        data, index, axis=axis
    ).T


def draw_contour(ax, mask, color, width=0.8):
    if mask.any() and not mask.all():
        ax.contour(
            mask.astype(np.uint8),
            levels=[0.5],
            colors=[color],
            linewidths=width
        )


def overlay(ax, mask, rgb, alpha=0.45):
    rgba = np.zeros(
        (*mask.shape, 4), dtype=np.float32
    )

    rgba[..., :3] = rgb
    rgba[..., 3] = mask * alpha

    ax.imshow(
        rgba,
        origin="lower",
        interpolation="nearest"
    )


def choose_slices(mask, high, removed, axis):
    other = tuple(
        i for i in range(3) if i != axis
    )

    counts = mask.sum(axis=other)
    valid = np.flatnonzero(counts > 0)

    if not len(valid):
        raise RuntimeError("QC 단면 생성 실패")

    indices = np.quantile(
        valid,
        [0.10, 0.30, 0.50, 0.70, 0.90]
    ).round().astype(int).tolist()

    for extra in [high, removed]:

        c = extra.sum(axis=other)

        if c.max() > 0:
            indices.append(int(np.argmax(c)))

    return sorted(set(indices))


def make_qc(
    subject, ref, ct, old, new,
    arterial, bna, dist
):
    ct_c = canonical(ct, ref)

    old_c = canonical(
        old.astype(np.uint8), ref
    ).astype(bool)

    new_c = canonical(
        new.astype(np.uint8), ref
    ).astype(bool)

    arterial_c = canonical(
        arterial.astype(np.uint8), ref
    ).astype(bool)

    bna_c = canonical(
        bna.astype(np.uint8), ref
    ).astype(bool)

    dist_c = canonical(dist, ref)

    ref_c = nib.as_closest_canonical(ref)

    spacing_c = np.sqrt(
        np.sum(
            ref_c.affine[:3, :3] ** 2,
            axis=0
        )
    )

    added = new_c & ~old_c
    removed = old_c & ~new_c

    high = new_c & (ct_c >= 250)

    near = high & (dist_c <= 2)
    deep = high & (dist_c > 2)

    files = []

    for axis, direction in [
        (2, "Axial"),
        (1, "Coronal"),
        (0, "Sagittal")
    ]:

        indices = choose_slices(
            new_c, high, removed, axis
        )

        remaining = [
            i for i in range(3)
            if i != axis
        ]

        aspect = (
            spacing_c[remaining[1]]
            / spacing_c[remaining[0]]
        )

        columns = [
            "NCCT brain window",
            "NCCT wide window",
            "Old / New contours",
            "HU >= 250",
            "High HU distance",
            "Added / Removed",
            "Atlas comparison"
        ]

        fig, axs = plt.subplots(
            len(indices), len(columns),
            figsize=(21, 2.6 * len(indices)),
            squeeze=False
        )

        for r, idx in enumerate(indices):

            c = plane(ct_c, axis, idx)
            o = plane(old_c, axis, idx)
            n = plane(new_c, axis, idx)

            a = plane(added, axis, idx)
            rem = plane(removed, axis, idx)

            h = plane(high, axis, idx)
            ne = plane(near, axis, idx)
            de = plane(deep, axis, idx)

            art = plane(arterial_c, axis, idx)
            bn = plane(bna_c, axis, idx)

            for j, ax in enumerate(axs[r]):

                ax.set_facecolor("black")

                ax.imshow(
                    c,
                    cmap="gray",
                    vmin=(
                        -100 if j in [1, 3, 4]
                        else 0
                    ),
                    vmax=(
                        1000 if j in [1, 3, 4]
                        else 100
                    ),
                    origin="lower",
                    interpolation="nearest"
                )

                ax.set_xticks([])
                ax.set_yticks([])

                if j == 2:
                    draw_contour(
                        ax, o, "lime"
                    )
                    draw_contour(
                        ax, n, "cyan"
                    )

                elif j == 3:
                    overlay(
                        ax, h, (1, 0.55, 0)
                    )
                    draw_contour(
                        ax, n, "cyan"
                    )

                elif j == 4:
                    overlay(
                        ax, ne, (1, 0.2, 0.2)
                    )
                    overlay(
                        ax, de, (0.7, 0.2, 1)
                    )

                elif j == 5:
                    overlay(ax, a, (0, 1, 0))
                    overlay(
                        ax, rem, (1, 0, 0)
                    )

                elif j == 6:
                    draw_contour(
                        ax, art, "cyan"
                    )
                    draw_contour(
                        ax, bn, "yellow"
                    )
                    draw_contour(
                        ax, n, "lime"
                    )

                ax.set_aspect(aspect)

                lr = (
                    ("P", "A") if axis == 0
                    else ("L", "R")
                )

                ax.text(
                    0.03, 0.96, lr[0],
                    transform=ax.transAxes,
                    color="white",
                    fontsize=8,
                    va="top"
                )

                ax.text(
                    0.97, 0.96, lr[1],
                    transform=ax.transAxes,
                    color="white",
                    fontsize=8,
                    ha="right",
                    va="top"
                )

                if r == 0:
                    ax.set_title(
                        columns[j], fontsize=10
                    )

                if j == 0:
                    ax.text(
                        0.03, 0.04,
                        f"Slice {idx}",
                        transform=ax.transAxes,
                        color="white",
                        fontsize=8
                    )

        fig.suptitle(
            f"{subject} | {direction} | "
            "RAS+ voxel planes\n"
            "High-HU and boundary audit "
            "- manual review required",
            fontsize=15
        )

        legend = [
            Patch(color="lime", label="Added / old"),
            Patch(color="red", label="Removed / near HU"),
            Patch(color="cyan", label="New / arterial"),
            Patch(color="yellow", label="Brainnetome"),
            Patch(color="orange", label="HU >= 250"),
            Patch(color="purple", label="High HU > 2 mm"),
        ]

        fig.legend(
            handles=legend,
            loc="lower center",
            ncol=3,
            fontsize=9
        )

        fig.tight_layout(
            rect=[0, 0.055, 1, 0.95]
        )

        destination = (
            QC_DIR
            / f"{subject}_{direction}_high_HU_QC.png"
        )

        fig.savefig(
            destination,
            dpi=150,
            bbox_inches="tight"
        )

        plt.close(fig)

        files.append(str(destination))

    return files


# ============================================================
# 8. PILOT 환자별 본 검증
# ============================================================

print("\n[4] PILOT 환자별 고강도 HU 및 경계 분석")

patient_rows = []
hu_rows = []
distance_rows = []
component_rows = []
difference_rows = []
regional_rows = []
slice_rows = []
repro_rows = []
qc_rows = []
errors = []

for i, item in enumerate(paths, start=1):

    subject = item["환자"]

    print("\n" + "-" * 78)
    print(f"[{i}/7] {subject}")

    try:
        assert subject in dev
        assert subject not in holdout

        for name in [
            "NCCT",
            "기존마스크",
            "신규마스크",
            "동맥Atlas",
            "BrainnetomeAtlas"
        ]:
            path = Path(item[name])

            check_subject_path(path, subject)

            repro_rows.append({
                "환자": subject,
                "자료": name,
                **describe_path(path)
            })

        ref, ct = load_ct(item["NCCT"])

        spacing, voxel_ml = spatial_info(ref)

        old = load_binary(
            item["기존마스크"], ref
        )

        new = load_binary(
            item["신규마스크"], ref
        )

        arterial = load_atlas(
            item["동맥Atlas"], ref
        )

        bna = load_atlas(
            item["BrainnetomeAtlas"], ref
        )

        old_n = int(old.sum())
        new_n = int(new.sum())

        dist = mask_distance(new, spacing)
        print(f"경계 거리변환 완료 ({DEVICE})", flush=True)

        added = new & ~old
        removed = old & ~new
        shared = new & old

        cc_n, largest_n, cc_pct = (
            cc_summary(new)
        )

        # ----------------------------------------------------
        # 8-1. HU 임계값별 분포
        # ----------------------------------------------------

        for name, mask in [
            ("기존마스크", old),
            ("신규마스크", new),
            ("추가영역", added),
            ("제외영역", removed),
            ("공통영역", shared)
        ]:

            n = int(mask.sum())

            for threshold in HU_THRESHOLDS:

                h = mask & (ct >= threshold)
                hn = int(h.sum())

                hu_rows.append({
                    "환자": subject,
                    "분석영역": name,
                    "HU임계값": threshold,
                    "전체voxel수": n,
                    "고강도voxel수": hn,
                    "고강도부피_mL": hn * voxel_ml,
                    "고강도비율_pct": pct(hn, n)
                })

        # ----------------------------------------------------
        # 8-2. 고강도 영역과 마스크 경계 거리
        # ----------------------------------------------------

        for threshold in HU_THRESHOLDS:

            high = new & (ct >= threshold)

            hn = int(high.sum())
            distances = dist[high]

            for lower, upper in DISTANCE_BINS:

                if lower == 0:
                    band = (
                        (distances > 0)
                        & (distances <= upper)
                    )
                else:
                    band = (
                        (distances > lower)
                        & (distances <= upper)
                    )

                count = int(band.sum())

                distance_rows.append({
                    "환자": subject,
                    "HU임계값": threshold,
                    "거리하한_mm": lower,
                    "거리상한_mm": (
                        upper
                        if np.isfinite(upper)
                        else "inf"
                    ),
                    "고강도전체voxel수": hn,
                    "해당거리voxel수": count,
                    "해당거리부피_mL": (
                        count * voxel_ml
                    ),
                    "고강도중비율_pct": pct(
                        count, hn
                    )
                })

            # 250 HU 이상에 대한 상세 연결요소 분석
            if threshold == 250:
                component_rows.extend(
                    component_details(
                        subject,
                        threshold,
                        high,
                        ct,
                        dist,
                        ref.affine,
                        voxel_ml
                    )
                )

        # ----------------------------------------------------
        # 8-3. 기존 대비 추가 및 제외 영역
        # ----------------------------------------------------

        for name, mask in [
            ("추가영역", added),
            ("제외영역", removed),
            ("공통영역", shared)
        ]:

            n = int(mask.sum())
            vals = ct[mask]

            difference_rows.append({
                "환자": subject,
                "영역": name,
                "voxel수": n,
                "부피_mL": n * voxel_ml,
                "HU중앙값": (
                    float(np.median(vals))
                    if n else None
                ),
                "HU평균": (
                    float(vals.mean())
                    if n else None
                ),
                "HU250이상비율_pct": pct(
                    int((vals >= 250).sum()), n
                ),
                "동맥Atlas교집합_mL": volume(
                    mask & arterial, voxel_ml
                ),
                "동맥Atlas교집합비율_pct": pct(
                    int((mask & arterial).sum()), n
                ),
                "Brainnetome교집합_mL": volume(
                    mask & bna, voxel_ml
                ),
                "실제뇌조직확정": False
            })

        # ----------------------------------------------------
        # 8-4. RAS+ 방향별 마스크 비교
        # ----------------------------------------------------

        old_c = canonical(
            old.astype(np.uint8), ref
        ).astype(bool)

        new_c = canonical(
            new.astype(np.uint8), ref
        ).astype(bool)

        art_c = canonical(
            arterial.astype(np.uint8), ref
        ).astype(bool)

        support = old_c | new_c | art_c

        for axis, names in [
            (0, ["좌측외곽", "좌우중앙", "우측외곽"]),
            (1, ["후방", "전후중앙", "전방"]),
            (2, ["하부", "중부", "상부"])
        ]:

            rest = tuple(
                j for j in range(3)
                if j != axis
            )

            valid = np.flatnonzero(
                support.sum(axis=rest) > 0
            )

            groups = np.array_split(valid, 3)

            for region, indices in zip(
                names, groups
            ):

                if not len(indices):
                    continue

                om = np.take(
                    old_c, indices, axis=axis
                )

                nm = np.take(
                    new_c, indices, axis=axis
                )

                am = np.take(
                    art_c, indices, axis=axis
                )

                regional_rows.append({
                    "환자": subject,
                    "RAS축": axis,
                    "탐색영역": region,
                    "시작단면": int(indices[0]),
                    "종료단면": int(indices[-1]),
                    "기존부피_mL": volume(
                        om, voxel_ml
                    ),
                    "신규부피_mL": volume(
                        nm, voxel_ml
                    ),
                    "추가부피_mL": volume(
                        nm & ~om, voxel_ml
                    ),
                    "제외부피_mL": volume(
                        om & ~nm, voxel_ml
                    ),
                    "Atlas중신규포함률_pct": pct(
                        int((am & nm).sum()),
                        int(am.sum())
                    ),
                    "정확한해부학ROI": False
                })

        # ----------------------------------------------------
        # 8-5. 축상 단면 연속성
        # ----------------------------------------------------

        o_count = old_c.sum(axis=(0, 1))
        n_count = new_c.sum(axis=(0, 1))
        a_count = art_c.sum(axis=(0, 1))

        positive_z = np.flatnonzero(
            n_count > 0
        )

        internal_empty = int(
            (
                n_count[
                    positive_z[0]:
                    positive_z[-1] + 1
                ] == 0
            ).sum()
        )

        for z in range(new_c.shape[2]):

            slice_rows.append({
                "환자": subject,
                "RAS축상단면": z,
                "기존voxel수": int(o_count[z]),
                "신규voxel수": int(n_count[z]),
                "동맥Atlasvoxel수": int(a_count[z]),
                "기존빈단면": bool(o_count[z] == 0),
                "신규빈단면": bool(n_count[z] == 0)
            })

        # ----------------------------------------------------
        # 8-6. 환자별 종합 요약
        # ----------------------------------------------------

        high250 = new & (ct >= 250)
        hn = int(high250.sum())

        near250 = int(
            (high250 & (dist <= 2)).sum()
        )

        deep250 = hn - near250

        d = dist[high250]

        dice = (
            2 * int(shared.sum())
            / (old_n + new_n)
        )

        old_art_pct = pct(
            int((old & arterial).sum()),
            int(arterial.sum())
        )

        new_art_pct = pct(
            int((new & arterial).sum()),
            int(arterial.sum())
        )

        patient_rows.append({
            "환자": subject,
            "격자검증": "PASS",
            "voxel부피_mL": voxel_ml,
            "기존마스크부피_mL": (
                old_n * voxel_ml
            ),
            "신규마스크부피_mL": (
                new_n * voxel_ml
            ),
            "추가부피_mL": volume(
                added, voxel_ml
            ),
            "제외부피_mL": volume(
                removed, voxel_ml
            ),
            "기존신규Dice": float(dice),
            "기존동맥Atlas포함률_pct": old_art_pct,
            "신규동맥Atlas포함률_pct": new_art_pct,
            "신규Brainnetome포함률_pct": pct(
                int((new & bna).sum()),
                int(bna.sum())
            ),
            "신규연결요소수": cc_n,
            "최대연결요소비율_pct": cc_pct,
            "신규내부빈단면수": internal_empty,
            "HU250이상voxel수": hn,
            "HU250이상부피_mL": hn * voxel_ml,
            "HU250이상비율_pct": pct(hn, new_n),
            "고강도2mm이내비율_pct": pct(
                near250, hn
            ),
            "고강도2mm초과비율_pct": pct(
                deep250, hn
            ),
            "고강도거리중앙값_mm": (
                float(np.median(d))
                if hn else None
            ),
            "고강도거리95백분위_mm": (
                float(np.percentile(d, 95))
                if hn else None
            ),
            "뇌분할정확도확정": False,
            "자동승인": False,
            "상태": "REVIEW"
        })

        # ----------------------------------------------------
        # 8-7. 대표 QC 이미지
        # ----------------------------------------------------

        qc_files = make_qc(
            subject, ref, ct, old, new,
            arterial, bna, dist
        )

        for p in qc_files:
            qc_rows.append({
                "환자": subject,
                "QC경로": p,
                "검토상태": "PENDING"
            })

        print("기존 부피:",
              round(old_n * voxel_ml, 2), "mL")

        print("신규 부피:",
              round(new_n * voxel_ml, 2), "mL")

        print(
            "HU 250 이상 비율:",
            round(pct(hn, new_n), 4), "%"
        )

        print(
            "고강도 중 경계 2mm 이내:",
            pct(near250, hn), "%"
        )

        print(
            "동맥 Atlas 포함률:",
            new_art_pct
        )

        print("내부 빈 단면:", internal_empty)
        print("QC 이미지:", len(qc_files))
        print("기술적 처리 완료 / 수동 QC 필요")

        del ct, old, new, dist
        del added, removed, shared
        del arterial, bna, high250
        del old_c, new_c, art_c, support

        gc.collect()

    except Exception as e:

        errors.append({
            "환자": subject,
            "오류": str(e),
            "상세": traceback.format_exc()
        })

        plt.close("all")

        print("분석 오류:", subject, e)

        gc.collect()

    finally:

        save_csv(
            patient_rows,
            "04_환자별_고강도HU_경계검증_진행중.csv"
        )

        save_csv(
            errors,
            "12_처리오류.csv"
        )


# ============================================================
# 9. 전체 결과 저장
# ============================================================

print("\n[5] 분석 결과 저장")

save_csv(
    patient_rows,
    "04_환자별_고강도HU_경계검증.csv"
)

save_csv(
    hu_rows,
    "05_HU임계값별_영역분포.csv"
)

save_csv(
    distance_rows,
    "06_고강도HU_경계거리분포.csv"
)

save_csv(
    component_rows,
    "07_HU250이상_연결요소상세.csv"
)

save_csv(
    difference_rows,
    "08_기존신규_추가제외영역분석.csv"
)

save_csv(
    regional_rows,
    "09_RAS방향별_경계보존분석.csv"
)

save_csv(
    slice_rows,
    "10_축상단면_연속성검증.csv"
)

save_csv(
    qc_rows,
    "11_QC이미지_저장경로.csv"
)

save_csv(
    errors,
    "12_처리오류.csv"
)

save_csv(
    repro_rows,
    "13_입력자료_SHA256기록.csv"
)


# ============================================================
# 10. 원본 및 기존 환자 분할 보존 검증
# ============================================================

print("\n[6] 기존 자료 변경 여부 확인")

protection_rows = []

for path_string, old_hash in before_hashes.items():

    p = Path(path_string)

    new_hash = (
        sha256_file(p)
        if p.is_file() else None
    )

    protection_rows.append({
        "경로": path_string,
        "실행전_SHA256": old_hash,
        "실행후_SHA256": new_hash,
        "변경없음": old_hash == new_hash
    })

# 실제 읽은 NCCT와 마스크, Atlas의 원본 보존 확인
for item in repro_rows:

    p = Path(item["경로"])

    after = (
        sha256_file(p)
        if p.is_file() else None
    )

    protection_rows.append({
        "경로": str(p),
        "실행전_SHA256": item["SHA256"],
        "실행후_SHA256": after,
        "변경없음": item["SHA256"] == after
    })

save_csv(
    protection_rows,
    "14_기존자료_변경여부검증.csv"
)

unchanged = all(
    x["변경없음"]
    for x in protection_rows
)

print("기존 자료 변경 없음:", unchanged)


# ============================================================
# 11. 수동 QC 추가 기록표
# ============================================================

manual_rows = []

for subject in SUBJECTS:

    manual_rows.append({
        "환자": subject,
        "고강도HU_두개골포함의심": "PENDING",
        "고강도HU_두개내신호의심": "PENDING",
        "뇌상부누락": "PENDING",
        "뇌하부누락": "PENDING",
        "소뇌누락": "PENDING",
        "뇌간누락": "PENDING",
        "측면피질누락": "PENDING",
        "뇌외부포함": "PENDING",
        "인위적수평절단": "PENDING",
        "신규후보최종판정": "PENDING",
        "검토자": "",
        "검토근거": "",
        "기존PILOT_QC자동수정": False,
        "전체실행자동승인": False
    })

save_csv(
    manual_rows,
    "15_추가수동QC_기록표.csv"
)


# ============================================================
# 12. 전체 요약
# ============================================================

df = pd.DataFrame(patient_rows)

completed = (
    len(patient_rows) == 7
    and len(errors) == 0
    and len(qc_rows) == 21
    and unchanged
)

def summary_stat(column, method="mean"):

    if df.empty or column not in df:
        return None

    return finite_float(
        getattr(df[column], method)()
    )


summary = {
    "STEP": STEP,
    "사용한PILOT폴더": str(PILOT),
    "경계거리계산장치": str(DEVICE),
    "GPU이름": 장치이름,
    "PyTorch버전": str(torch.__version__),
    "CUDA버전": torch.version.cuda,
    "결과폴더": str(OUT),

    "개발군수": len(dev),
    "보관평가군수": len(holdout),
    "PILOT환자수": len(SUBJECTS),

    "환자별정량분석완료수": len(patient_rows),
    "처리오류수": len(errors),
    "QC이미지수": len(qc_rows),

    "기존마스크평균부피_mL":
        summary_stat("기존마스크부피_mL"),

    "신규마스크평균부피_mL":
        summary_stat("신규마스크부피_mL"),

    "추가영역평균부피_mL":
        summary_stat("추가부피_mL"),

    "제외영역평균부피_mL":
        summary_stat("제외부피_mL"),

    "HU250이상평균비율_pct":
        summary_stat("HU250이상비율_pct"),

    "고강도경계2mm이내평균비율_pct":
        summary_stat("고강도2mm이내비율_pct"),

    "고강도경계2mm초과평균비율_pct":
        summary_stat("고강도2mm초과비율_pct"),

    "고강도경계거리환자중앙값_mm":
        summary_stat(
            "고강도거리중앙값_mm",
            "median"
        ),

    "신규동맥Atlas평균포함률_pct":
        summary_stat(
            "신규동맥Atlas포함률_pct"
        ),

    "신규Brainnetome평균포함률_pct":
        summary_stat(
            "신규Brainnetome포함률_pct"
        ),

    "가중치_SHA256_재검증성공":
        weights_verified,

    "기존입력자료변경없음":
        unchanged,

    "기술적분석완료":
        completed,

    "보관군영상접근수": 0,
    "DWI병변영상접근수": 0,
    "신규모델학습": False,
    "신규모델추론": False,
    "마스크수정": False,
    "환자자동제외": False,

    "실제뇌분할정확도확정": False,
    "고강도실제조직종류확정": False,
    "사전학습환자중복여부확정": False,
    "수동QC승인환자수": 0,
    "전체실행승인": False,

    "최종상태": (
        "REVIEW"
        if completed else "FAIL"
    )
}

save_json(
    summary,
    "16_최종검증요약.json"
)


# ============================================================
# 13. 후속 단계 진행 정책
# ============================================================

policy = {
    "STEP": STEP,

    "HDCTBET재추론필요": False,
    "고강도HU자동제거허용": False,
    "기존QC자동PASS허용": False,

    "HU150_250_500_1000": "탐색적 분포 분석 기준",
    "경계2mm": "탐색적 거리 기준이며 임상 합격 기준 아님",

    "거리정의": (
        "마스크 내부 voxel 중심에서 "
        "가장 가까운 외부 voxel 중심까지의 "
        "Euclidean 거리"
    ),

    "Atlas사용목적": (
        "독립적 비교 자료이며 뇌 분할 정답이 아님"
    ),

    "후속실행조건": [
        "PILOT 환자 7명 정량 분석 성공",
        "모델 가중치 SHA256 재검증",
        "고강도 HU 공간 위치 검토",
        "추가 및 제외 조직 경계 검토",
        "기존 PILOT 수동 QC 승인 조건 충족",
        "별도의 전체 실행 승인"
    ],

    "기존27_90B_QC수정": False,
    "27_90B_1자동실행": False,
    "27_90C자동실행": False
}

save_json(
    policy,
    "17_후속실행_품질관리정책.json"
)

print("\n" + "=" * 78)
print(f"{STEP} 최종 검증 결과")
print("=" * 78)

print(json.dumps(
    summary,
    ensure_ascii=False,
    indent=2
))

print("\n결과 저장 위치:", OUT)

print(
    "\n주의: 정량 분석 완료는 "
    "뇌 마스크 최종 승인을 의미하지 않음."
)

print(
    "기존 27-90B QC 기록표를 "
    "자동으로 수정하지 않았음."
)

print(
    "27-90B-1 전체 실행은 "
    "별도의 품질 검토 후 결정해야 함."
)

if not completed:
    raise RuntimeError(
        "27-90B-2 기술적 검증 미완료"
    )
