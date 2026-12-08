from pathlib import Path
from datetime import datetime
import json
import hashlib
import traceback
import gc

import numpy as np
import pandas as pd
import nibabel as nib

from scipy import ndimage as ndi
from scipy.stats import rankdata

# ============================================================
# 0. 실행 설정
# ============================================================

STEP = "27-92"
VERSION = "27-92-v1-환경맞춤"
SEED = 42

데이터폴더 = Path(r"D:\Brain(Dataset)\Brain")

기준폴더 = (
    데이터폴더
    / "ISLES24_outputs_v7"
    / "atlas_batch"
    / "20261105_231601"
)

분할폴더 = (
    기준폴더
    / "27_25_exploratory_baseline_20261115_042915_671523"
)

이전결과폴더 = (
    기준폴더
    / "27_91_reference_lesion_overlap_audit_20261201_233648_127384"
)

HDCTBET폴더 = (
    기준폴더
    / "27_90B_1_brain_domain_reconstruction_full_20261201_154050_295369"
)

관류재구축폴더 = (
    기준폴더
    / "27_90C_hdctbet_perfusion_reconstruction_20261201_211329_306776"
)

CTP후보폴더 = (
    기준폴더
    / "27_89B_4D_CTP_coverage_audit_20261129_212440_978559"
)

# 27-90C에서 생성하고 재로딩 검증한 NIfTI 목록을 사용합니다.
유효값원본경로표 = 관류재구축폴더 / "15_생성NIfTI_저장경로.csv"

MAPS = ["CBF", "CBV", "MTT", "Tmax"]

# 허혈 방향의 탐색적 가설
DIRECTION = {
    "CBF": -1,
    "CBV": -1,
    "MTT": 1,
    "Tmax": 1
}

BOOTSTRAP_N = 2000
MAX_CONTROL = 5000
EXPECTED_COMPONENTS = 960

실행시각 = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

결과폴더 = 기준폴더 / (
    "27_92_small_lesion_perfusion_signal_" + 실행시각
)

결과폴더.mkdir(parents=True, exist_ok=False)

print("=" * 85)
print("27-92. 작은 병변의 국소 관류 신호 분석")
print("=" * 85)
print("결과 저장 폴더:", 결과폴더)

rng = np.random.default_rng(SEED)

접근기록 = []
오류기록 = []
병변기록 = []
특징기록 = []
환자기록 = []

# ============================================================
# 1. 공통 함수
# ============================================================

def sha256_file(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()


def save_csv(rows, name):
    pd.DataFrame(rows).to_csv(
        결과폴더 / name,
        index=False,
        encoding="utf-8-sig"
    )


def save_json(data, name):
    with open(
        결과폴더 / name,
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


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_json(path):
    with path.open(encoding="utf-8-sig") as 파일:
        return json.load(파일)


def percentage(a, b):
    return 100.0 * a / b if b else np.nan


def lesion_size(volume):
    if volume <= 1:
        return "<=1mL"

    if volume <= 5:
        return "1-5mL"

    return ">5mL"


def sample_values(values, limit):
    values = np.asarray(values)

    if len(values) <= limit:
        return values

    idx = rng.choice(
        len(values),
        size=limit,
        replace=False
    )

    return values[idx]


def rank_auc(positive, negative, direction):
    positive = np.asarray(positive)
    negative = np.asarray(negative)

    if len(positive) == 0 or len(negative) == 0:
        return np.nan

    values = np.concatenate([
        positive,
        negative
    ]) * direction

    ranks = rankdata(values, method="average")

    n1 = len(positive)
    n0 = len(negative)

    return float(
        (
            ranks[:n1].sum()
            - n1 * (n1 + 1) / 2
        ) / (n1 * n0)
    )


def patient_bootstrap(values, n_boot=2000):

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) < 2:
        return np.nan, np.nan

    generator = np.random.default_rng(SEED)

    samples = generator.choice(
        values,
        size=(n_boot, len(values)),
        replace=True
    )

    means = samples.mean(axis=1)

    return tuple(
        np.percentile(means, [2.5, 97.5])
    )


# ============================================================
# 2. 환자 분할 검증
# ============================================================

분할파일 = 분할폴더 / "27_25_patient_split.csv"
Fold파일 = 분할폴더 / "27_25_development_folds.csv"

split = pd.read_csv(분할파일)
folds = pd.read_csv(Fold파일)

require(
    not split["subject"].duplicated().any(),
    "환자 분할 중복"
)

require(
    not folds["subject"].duplicated().any(),
    "Fold 환자 중복"
)

개발군 = set(
    split.loc[
        split["split"] == "개발자료",
        "subject"
    ].astype(str)
)

보관군 = set(
    split.loc[
        split["split"] == "보관평가자료",
        "subject"
    ].astype(str)
)

require(len(개발군) == 71, "개발군 수 불일치")
require(len(보관군) == 18, "보관군 수 불일치")

require(
    not 개발군.intersection(보관군),
    "개발군과 보관군 중복"
)

require(
    set(folds["subject"].astype(str)) == 개발군,
    "Fold 환자 구성 불일치"
)

fold_counts = (
    folds["validation_fold"]
    .value_counts()
    .sort_index()
)

require(
    list(fold_counts.index) == [1, 2, 3, 4, 5],
    "Fold 번호 불일치"
)

require(
    sorted(fold_counts.tolist()) == [14, 14, 14, 14, 15],
    "Fold 크기 불일치"
)

print("\n[1] 기존 환자 분할 검증")
print("개발군:", len(개발군))
print("보관군:", len(보관군))

for fold, count in fold_counts.items():
    print(
        f"Fold {fold}: "
        f"Train {71-count}, Validation {count}"
    )

# ============================================================
# 3. 이전 단계 결과 확인
# ============================================================

previous = read_json(이전결과폴더 / "30_최종검증요약.json")

require(
    previous["STEP"] == "27-91",
    "이전 STEP 불일치"
)

require(
    previous["기술적조건충족"] is True,
    "27-91 기술적 검증 미완료"
)

require(
    previous["검사성공환자수"] == 71,
    "27-91 환자 처리 수 불일치"
)

require(
    previous["병변연결성분수"] == EXPECTED_COMPONENTS,
    "27-91 연결성분 수 불일치"
)

require(
    previous["보관군영상접근수"] == 0,
    "이전 단계 보관군 접근 발생"
)

print("\n[2] 27-91 결과 검증: PASS")

# ============================================================
# 4. 27-90C 유효값 마스크 경로 확인
# ============================================================

관류설정 = read_json(관류재구축폴더 / "00_실행설정.json")
관류요약 = read_json(관류재구축폴더 / "26_최종검증요약.json")
이전설정 = read_json(이전결과폴더 / "00_실행설정.json")

require(
    관류요약.get("STEP") == "27-90C"
    and 관류요약.get("기술적조건충족") is True
    and 관류요약.get("검사성공환자수") == len(개발군)
    and 관류요약.get("보관군영상접근수") == 0,
    f"27-90C 결과의 완료 요약을 확인하세요. {관류재구축폴더}"
)
require(
    Path(이전설정["SOURCE90C"]).resolve() == 관류재구축폴더.resolve()
    and Path(관류설정["FULL폴더"]).resolve() == HDCTBET폴더.resolve()
    and Path(관류설정["CTP후보폴더"]).resolve() == CTP후보폴더.resolve()
    and 관류설정["주관측정책"] == "INTERSECTION"
    and 관류설정["주유효값정책"] == "FINITE_EXCLUDING_SPECIAL",
    "27-91에 연결된 27-90C 결과나 마스크·관측 후보의 출처가 다릅니다."
)

# 네 관류지도의 주 분석 유효값 마스크를 가져옵니다.
저장기록 = pd.read_csv(유효값원본경로표, encoding="utf-8-sig", dtype=str)
require(
    {"환자", "역할", "경로", "SHA256", "저장값재현"}.issubset(저장기록.columns),
    f"27-90C NIfTI 저장 목록의 필수 열이 없습니다. {유효값원본경로표}"
)
역할지도 = {f"{m}_valid_PRIMARY": m for m in MAPS}
validity_manifest = 저장기록.loc[저장기록["역할"].isin(역할지도)].rename(columns={
    "환자": "subject", "경로": "path", "SHA256": "sha256"
})
validity_manifest["map"] = validity_manifest["역할"].map(역할지도)
기대조합 = {(subject, m) for subject in 개발군 for m in MAPS}
require(
    len(validity_manifest) == len(기대조합)
    and set(zip(validity_manifest["subject"], validity_manifest["map"])) == 기대조합,
    f"27-90C 저장 목록에서 환자·지도 조합이 누락되거나 중복되었습니다. {유효값원본경로표}"
)
require(
    validity_manifest["저장값재현"].str.lower().eq("true").fillna(False).all()
    and validity_manifest["sha256"].str.fullmatch(r"[0-9a-f]{64}", case=False).fillna(False).all()
    and validity_manifest["path"].notna().all(),
    f"27-90C 저장 목록에서 검증 또는 해시 기록을 확인하세요. {유효값원본경로표}"
)

validity_manifest = validity_manifest[["subject", "map", "path", "sha256"]]
validity_manifest = validity_manifest.sort_values(["subject", "map"])
valid_paths = {}
valid_hashes = {}
관류마스크폴더 = 관류재구축폴더.resolve() / "perfusion_candidates"
for 행 in validity_manifest.itertuples(index=False):
    경로 = Path(행.path).resolve()
    기대경로 = 관류마스크폴더 / 행.subject / f"{행.map}_valid_PRIMARY.nii.gz"
    require(
        경로 == 기대경로 and 경로.is_file(),
        f"{행.subject} {행.map} 유효값 마스크 경로를 확인하세요. {경로}"
    )
    valid_paths[(행.subject, 행.map)] = 경로
    valid_hashes[(행.subject, 행.map)] = 행.sha256.lower()

# 이번 실행에 사용한 경로표는 새 결과 폴더에 저장합니다.
유효값경로표 = 결과폴더 / "27_92_validity_manifest.csv"
validity_manifest.to_csv(유효값경로표, index=False, encoding="utf-8-sig")
print(f"27-90C 주 분석 유효값 마스크 {len(valid_paths)}개 연결 완료")

# ============================================================
# 5. CTP 관측 후보 경로
# ============================================================

ctp_manifest = pd.read_csv(
    CTP후보폴더 / "09_후보마스크_저장경로.csv"
)

ctp_manifest = ctp_manifest.loc[
    ctp_manifest["후보마스크"]
    == "geometry_dynamic_intersection"
].copy()

require(
    set(ctp_manifest["환자"].astype(str)) == 개발군,
    "CTP 관측 후보 환자 불일치"
)

require(
    not ctp_manifest["환자"].duplicated().any(),
    "CTP 후보 경로 중복"
)

ctp_paths = dict(zip(
    ctp_manifest["환자"].astype(str),
    ctp_manifest["경로"].map(Path)
))

# ============================================================
# 6. 환자별 입력 경로 및 접근 통제
# ============================================================

def check_path(subject, role, path):

    require(
        subject in 개발군,
        "허용 외 환자 접근"
    )

    require(
        subject not in 보관군,
        "보관군 접근 차단"
    )

    path = Path(path).resolve()

    require(
        subject.lower() in str(path).lower(),
        f"환자 경로 불일치: {path}"
    )

    require(
        not any(
            h.lower() in str(path).lower()
            for h in 보관군
        ),
        "보관군 경로 차단"
    )

    if role != "DWI_REFERENCE":
        require(
            not any(
                t in str(path).lower()
                for t in ["ses-02", "lesion-msk", "_dwi.", "_adc."]
            ),
            "정답 또는 추적 영상의 특징 사용 차단"
        )

    require(path.is_file(), f"파일 없음: {path}")

    return path


def load_image(subject, role, path):

    path = check_path(subject, role, path)

    before_hash = sha256_file(path)
    if role.startswith("VALID_"):
        require(
            before_hash == valid_hashes[(subject, role.removeprefix("VALID_"))],
            f"{subject} {role} 마스크가 27-90C 저장 기록과 다릅니다. {path}"
        )

    img = nib.load(str(path))

    data = img.get_fdata(
        dtype=np.float32,
        caching="unchanged"
    )

    require(data.ndim == 3, "3차원 영상 아님")

    접근기록.append({
        "환자": subject,
        "역할": role,
        "경로": str(path),
        "SHA256_before": before_hash
    })

    return img, data


def same_grid(reference, img):

    return (
        reference.shape == img.shape
        and np.allclose(
            reference.affine,
            img.affine,
            atol=1e-4,
            rtol=0
        )
    )


def binary_mask(data):

    require(
        np.isfinite(data).all(),
        "마스크 NaN 또는 Inf"
    )

    require(
        np.isin(data, [0, 1]).all(),
        "마스크가 이진값이 아님"
    )

    return data == 1


def input_paths(subject):

    raw = (
        데이터폴더
        / "train"
        / "raw_data"
        / subject
        / "ses-01"
    )

    derivative = (
        데이터폴더
        / "train"
        / "derivatives"
        / subject
    )

    paths = {
        "CT": raw / f"{subject}_ses-01_ncct.nii.gz",

        "BRAIN": (
            HDCTBET폴더
            / "brain_domain_candidates"
            / subject
            / "hdctbet_brain_domain_candidate.nii.gz"
        ),

        "CTP_OBSERVATION": ctp_paths[subject],

        "ATLAS": (
            기준폴더
            / subject
            / "arterial_affine_space-ncct.nii.gz"
        ),

        "DWI_REFERENCE": (
            derivative
            / "ses-02"
            / f"{subject}_ses-02_space-ncct_lesion-msk.nii.gz"
        )
    }

    for m in MAPS:

        paths[m] = (
            derivative
            / "ses-01"
            / "perfusion-maps"
            / f"{subject}_ses-01_space-ncct_{m.lower()}.nii.gz"
        )

        paths[f"VALID_{m}"] = valid_paths[(subject, m)]

    return paths


print("\n[3] 전체 입력 경로 사전검증")

입력경로수 = 0
for subject in sorted(개발군):

    for role, path in input_paths(subject).items():
        check_path(subject, role, path)
        입력경로수 += 1

print(f"입력 경로 {입력경로수}개 검증 완료")

# ============================================================
# 7. 병변별 국소 비교 함수
# ============================================================

def compare_regions(
    subject,
    component_id,
    size_group,
    map_name,
    region_name,
    positive_values,
    control_values
):

    n_pos = len(positive_values)
    n_neg = len(control_values)

    row = {
        "환자": subject,
        "연결성분": component_id,
        "크기구간": size_group,
        "관류지도": map_name,
        "비교영역": region_name,
        "병변voxel수": n_pos,
        "비병변voxel수": n_neg,
        "평가가능": False,
        "병변중앙값": np.nan,
        "비병변중앙값": np.nan,
        "방향보정중앙값차이": np.nan,
        "비병변MAD": np.nan,
        "Robust_effect": np.nan,
        "AUROC": np.nan
    }

    if n_pos == 0 or n_neg == 0:
        return row

    control_values = sample_values(
        control_values,
        MAX_CONTROL
    )

    med_pos = float(np.median(positive_values))
    med_neg = float(np.median(control_values))

    mad = float(
        np.median(
            np.abs(control_values - med_neg)
        )
    )

    delta = (
        med_pos - med_neg
    ) * DIRECTION[map_name]

    row.update({
        "평가가능": True,
        "병변중앙값": med_pos,
        "비병변중앙값": med_neg,
        "방향보정중앙값차이": delta,
        "비병변MAD": mad,

        "Robust_effect": (
            delta / (1.4826 * mad)
            if mad > 0 else np.nan
        ),

        "AUROC": rank_auc(
            positive_values,
            control_values,
            DIRECTION[map_name]
        )
    })

    return row


# ============================================================
# 8. 개발군 환자별 분석
# ============================================================

print("\n[4] 개발군 병변 신호 분석 시작")

for patient_idx, subject in enumerate(sorted(개발군), 1):

    print(
        f"\n[{patient_idx:02d}/71] {subject}",
        flush=True
    )

    try:

        paths = input_paths(subject)

        # -----------------------------------------------
        # 8-1. 초기 영상 및 유효성 정보 먼저 로딩
        # -----------------------------------------------

        ct_img, ct = load_image(
            subject, "CT", paths["CT"]
        )
        영상크기 = ct.shape
        del ct

        require(
            ct_img.header.get_xyzt_units()[0] == "mm",
            "공간 단위 mm 미확인"
        )

        affine3 = ct_img.affine[:3, :3]

        spacing = np.linalg.norm(
            affine3, axis=0
        )

        require(
            np.isfinite(spacing).all()
            and np.all(spacing > 0),
            "voxel spacing 오류"
        )

        direction_matrix = affine3 / spacing

        require(
            np.allclose(
                direction_matrix.T @ direction_matrix,
                np.eye(3),
                atol=1e-4
            ),
            "비직교 격자: 거리 계산 검토 필요"
        )

        voxel_ml = float(
            abs(np.linalg.det(affine3)) / 1000.0
        )

        brain_img, brain_data = load_image(
            subject, "BRAIN", paths["BRAIN"]
        )

        obs_img, obs_data = load_image(
            subject,
            "CTP_OBSERVATION",
            paths["CTP_OBSERVATION"]
        )

        atlas_img, atlas = load_image(
            subject, "ATLAS", paths["ATLAS"]
        )

        for img in [brain_img, obs_img, atlas_img]:

            require(
                same_grid(ct_img, img),
                "CT와 입력 격자 불일치"
            )

        brain = binary_mask(brain_data)
        observation = binary_mask(obs_data)
        del brain_data, obs_data

        require(brain.any(), "빈 뇌 마스크")

        require(
            np.isfinite(atlas).all()
            and np.equal(atlas, np.round(atlas)).all()
            and np.all(atlas >= 0),
            "Atlas 라벨 오류"
        )

        domain = brain & observation

        require(domain.any(), "빈 관측 교집합")

        perfusion = {}
        valid = {}

        for m in MAPS:

            img, arr = load_image(
                subject, m, paths[m]
            )

            v_img, v_arr = load_image(
                subject,
                f"VALID_{m}",
                paths[f"VALID_{m}"]
            )

            require(
                same_grid(ct_img, img)
                and same_grid(ct_img, v_img),
                f"{m} 격자 불일치"
            )

            map_valid = binary_mask(v_arr)
            del v_arr
            require(
                not np.any(map_valid & ~domain),
                f"{subject} {m} 유효값 마스크가 뇌와 관측의 교집합을 벗어납니다."
            )

            require(
                not np.any(
                    map_valid & ~np.isfinite(arr)
                ),
                f"{m} 유효값 영역에 NaN/Inf 존재"
            )

            perfusion[m] = arr
            valid[m] = (
                domain
                & map_valid
            )

        valid_count = np.zeros(
            영상크기,
            dtype=np.uint8
        )

        for m in MAPS:
            valid_count += valid[m].astype(np.uint8)

        # 정답 사용 이전에 분석 가능 영역을 확정

        # -----------------------------------------------
        # 8-2. 정답 영상 로딩 — 평가 전용
        # -----------------------------------------------

        lesion_img, lesion_data = load_image(
            subject,
            "DWI_REFERENCE",
            paths["DWI_REFERENCE"]
        )

        require(
            same_grid(ct_img, lesion_img),
            "병변 정답 격자 불일치"
        )

        lesion = binary_mask(lesion_data)
        del lesion_data

        require(
            lesion.any(),
            "빈 병변 정답"
        )

        require(
            np.isfinite(voxel_ml)
            and voxel_ml > 0,
            "voxel 부피 오류"
        )

        # 기존 분석과 동일한 26-connectivity

        structure = np.ones(
            (3, 3, 3),
            dtype=np.uint8
        )

        components, n_components = ndi.label(
            lesion,
            structure=structure
        )

        slices = ndi.find_objects(components)

        component_sizes = np.bincount(
            components.ravel()
        )

        # 전체 병변을 제외한 비병변 정답 비교 영역
        # 이 영역은 분석용이며 학습 특징으로 저장하지 않음

        nonlesion = brain & ~lesion

        # 관측 경계까지의 거리(mm)
        padded_obs = np.pad(
            observation,
            1,
            constant_values=False
        )

        boundary_distance = ndi.distance_transform_edt(
            padded_obs,
            sampling=spacing
        )[1:-1, 1:-1, 1:-1]
        del padded_obs

        # 모든 병변과 5mm 이상 떨어진 비교 영역
        distance_all_lesions = ndi.distance_transform_edt(
            ~lesion,
            sampling=spacing
        )

        far_nonlesion = (
            nonlesion
            & (distance_all_lesions > 5.0)
        )
        del distance_all_lesions

        patient_component_rows = []
        patient_feature_rows = []

        # -----------------------------------------------
        # 8-3. 병변 연결성분별 분석
        # -----------------------------------------------

        for cid in range(1, n_components + 1):

            n_voxels = int(component_sizes[cid])
            volume = n_voxels * voxel_ml
            size_group = lesion_size(volume)

            bbox = slices[cid - 1]

            margin = np.ceil(
                5.0 / spacing
            ).astype(int) + 2

            crop = tuple(
                slice(
                    max(0, s.start - int(m)),
                    min(영상크기[axis], s.stop + int(m))
                )
                for axis, (s, m)
                in enumerate(zip(bbox, margin))
            )

            local_component = (
                components[crop] == cid
            )

            local_brain = brain[crop]
            local_obs = observation[crop]
            local_count = valid_count[crop]

            local_distance = ndi.distance_transform_edt(
                ~local_component,
                sampling=spacing
            )

            # 모든 실제 경색 병변을 비교군에서 제외
            local_nonlesion = (
                local_brain
                & ~lesion[crop]
            )

            ring_02 = (
                local_nonlesion
                & (local_distance > 0)
                & (local_distance <= 2.0)
            )

            ring_25 = (
                local_nonlesion
                & (local_distance > 2.0)
                & (local_distance <= 5.0)
            )

            brain_n = int(
                np.count_nonzero(
                    local_component & local_brain
                )
            )

            obs_n = int(
                np.count_nonzero(
                    local_component
                    & local_brain
                    & local_obs
                )
            )

            valid_n = int(
                np.count_nonzero(
                    local_component
                    & (local_count > 0)
                )
            )

            obs_component = (
                local_component & local_obs
            )

            distances = boundary_distance[crop][
                obs_component
            ]

            if len(distances):

                median_boundary = float(
                    np.median(distances)
                )

                near_boundary_pct = float(
                    np.mean(distances <= 2.0) * 100
                )

            else:
                median_boundary = np.nan
                near_boundary_pct = np.nan

            # 병변의 최빈 동맥 Atlas 라벨
            labels = atlas[crop][local_component]
            labels = labels[labels > 0].astype(np.int32)

            dominant_roi = 0

            if len(labels):

                ids, counts = np.unique(
                    labels,
                    return_counts=True
                )

                dominant_roi = int(
                    ids[np.argmax(counts)]
                )

            patient_component_rows.append({
                "환자": subject,
                "연결성분": cid,
                "voxel수": n_voxels,
                "병변부피_mL": volume,
                "크기구간": size_group,

                "뇌마스크포함률_pct": percentage(
                    brain_n, n_voxels
                ),

                "CTP관측포함률_pct": percentage(
                    obs_n, n_voxels
                ),

                "유효값포함률_pct": percentage(
                    valid_n, n_voxels
                ),

                "완전평가불가": valid_n == 0,

                "경계거리중앙값_mm": median_boundary,

                "관측경계2mm이내비율_pct":
                    near_boundary_pct,

                "대표동맥ROI": dominant_roi
            })

            # -------------------------------------------
            # 8-4. 개별 관류지도별 비교
            # -------------------------------------------

            for m in MAPS:

                local_map = perfusion[m][crop]
                local_valid = valid[m][crop]

                pos = local_map[
                    local_component
                    & local_valid
                ]

                neg_02 = local_map[
                    ring_02
                    & local_valid
                ]

                neg_25 = local_map[
                    ring_25
                    & local_valid
                ]

                for region_name, neg in [
                    ("RING_0_2mm", neg_02),
                    ("RING_2_5mm", neg_25)
                ]:

                    patient_feature_rows.append(
                        compare_regions(
                            subject,
                            cid,
                            size_group,
                            m,
                            region_name,
                            pos,
                            neg
                        )
                    )

                # 동일 동맥 ROI 비교군
                # 대표 ROI 내부의 병변 voxel만 비교

                if dominant_roi > 0:

                    roi_mask = atlas == dominant_roi

                    roi_pos = local_map[
                        local_component
                        & local_valid
                        & (
                            atlas[crop] == dominant_roi
                        )
                    ]

                    roi_control = perfusion[m][
                        roi_mask
                        & far_nonlesion
                        & valid[m]
                    ]

                else:

                    roi_pos = np.array([])
                    roi_control = np.array([])

                patient_feature_rows.append(
                    compare_regions(
                        subject,
                        cid,
                        size_group,
                        m,
                        "SAME_ARTERIAL_ROI",
                        roi_pos,
                        roi_control
                    )
                )

                # 동일 환자의 유효한 원거리 비병변
                random_control = perfusion[m][
                    far_nonlesion
                    & valid[m]
                ]

                patient_feature_rows.append(
                    compare_regions(
                        subject,
                        cid,
                        size_group,
                        m,
                        "SAME_PATIENT_RANDOM",
                        pos,
                        random_control
                    )
                )

        # 환자 분석 전체가 성공했을 때만 결과 반영

        병변기록.extend(patient_component_rows)
        특징기록.extend(patient_feature_rows)

        환자기록.append({
            "환자": subject,
            "상태": "SUCCESS",
            "병변연결성분수": int(n_components),
            "병변부피_mL": float(
                lesion.sum() * voxel_ml
            ),
            "1mL이하연결성분수": int(sum(
                r["크기구간"] == "<=1mL"
                for r in patient_component_rows
            ))
        })

        print("연결성분:", n_components)
        print(
            "1mL 이하:",
            환자기록[-1]["1mL이하연결성분수"]
        )
        print(
            "특징 비교행:",
            len(patient_feature_rows)
        )

        del (
            atlas, brain, observation, domain,
            perfusion, valid, valid_count, arr, map_valid,
            lesion, components, boundary_distance, far_nonlesion,
            nonlesion, local_map, local_valid, local_component,
            local_brain, local_obs, local_count
        )

        gc.collect()

    except Exception as e:

        오류기록.append({
            "환자": subject,
            "오류": str(e),
            "traceback": traceback.format_exc()
        })

        print("ERROR:", subject, str(e))

        gc.collect()

    # 중간 결과 저장
    save_csv(환자기록, "01_환자별_처리결과.csv")
    save_csv(오류기록, "02_처리오류.csv")
    save_csv(병변기록, "03_연결성분별_평가가능성.csv")
    save_csv(특징기록, "04_병변별_관류특징비교.csv")
    save_csv(접근기록, "05_실제영상접근기록.csv")

# ============================================================
# 9. 전체 분석 재현성 검증
# ============================================================

print("\n[5] 27-91 병변 구성 재현성 검증")

component_df = pd.DataFrame(병변기록)
feature_df = pd.DataFrame(특징기록)
patient_df = pd.DataFrame(환자기록)

require(
    len(오류기록) == 0,
    "처리 오류 발생 — 중간 결과 확인"
)

require(
    len(환자기록) == 71,
    "개발군 전체 분석 미완료"
)

require(
    len(component_df) == EXPECTED_COMPONENTS,
    "연결성분 960개 재현 실패"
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
    "27-91 크기별 병변 수 재현 실패"
)

require(
    np.isclose(
        component_df["병변부피_mL"].sum(),
        previous["정답전체병변부피_mL"],
        atol=1e-3,
        rtol=0
    ),
    "27-91 총 병변 부피 재현 실패"
)

require(
    len(feature_df) == 960 * 4 * 4,
    "특징 분석행 수 불일치"
)

print("연결성분 수: PASS")
print("병변 크기별 구성: PASS")
print("총 병변 부피: PASS")

# ============================================================
# 10. 환자 단위 성능 집계
# ============================================================

print("\n[6] 환자 단위 관류 신호 분석")

evaluable = feature_df.loc[
    feature_df["평가가능"]
    & np.isfinite(feature_df["AUROC"])
].copy()

# 연결성분 수가 많은 환자의 영향이
# 과도하게 커지지 않도록 환자별 평균을 먼저 계산

patient_metrics = (
    evaluable.groupby(
        [
            "환자",
            "크기구간",
            "관류지도",
            "비교영역"
        ],
        as_index=False
    )
    .agg(
        AUROC=("AUROC", "mean"),
        평가연결성분수=("AUROC", "size"),
        Robust_effect=("Robust_effect", "median")
    )
)

patient_metrics.to_csv(
    결과폴더 / "06_환자단위_관류신호.csv",
    index=False,
    encoding="utf-8-sig"
)

summary_rows = []

for keys, group in feature_df.groupby(
    ["크기구간", "관류지도", "비교영역"]
):

    size_group, m, region = keys

    valid_group = group.loc[
        group["평가가능"]
        & np.isfinite(group["AUROC"])
    ]

    p_group = patient_metrics.loc[
        (patient_metrics["크기구간"] == size_group)
        & (patient_metrics["관류지도"] == m)
        & (patient_metrics["비교영역"] == region)
    ]

    auc_values = p_group["AUROC"].to_numpy()

    low, high = patient_bootstrap(
        auc_values,
        BOOTSTRAP_N
    )

    summary_rows.append({
        "크기구간": size_group,
        "관류지도": m,
        "비교영역": region,

        "전체연결성분수": len(group),

        "평가가능연결성분수":
            len(valid_group),

        "평가가능연결성분비율_pct": percentage(
            len(valid_group),
            len(group)
        ),

        "평가가능환자수": len(p_group),

        "연결성분평균AUROC":
            valid_group["AUROC"].mean(),

        "환자평균AUROC":
            p_group["AUROC"].mean(),

        "환자AUROC_95CI_lower": low,
        "환자AUROC_95CI_upper": high,

        "가설방향일치율_pct": (
            (valid_group["방향보정중앙값차이"] > 0)
            .mean() * 100
        ),

        "환자중앙Robust_effect":
            p_group["Robust_effect"].median()
    })

summary_df = pd.DataFrame(summary_rows)

summary_df.to_csv(
    결과폴더 / "07_관류신호_종합요약.csv",
    index=False,
    encoding="utf-8-sig"
)

small_summary = summary_df.loc[
    summary_df["크기구간"] == "<=1mL"
].copy()

small_summary.to_csv(
    결과폴더 / "08_작은병변_관류신호요약.csv",
    index=False,
    encoding="utf-8-sig"
)

# ============================================================
# 11. 작은 병변 평가 불가 원인
# ============================================================

small = component_df.loc[
    component_df["크기구간"] == "<=1mL"
].copy()

small["평가상태"] = np.select(
    [
        small["뇌마스크포함률_pct"] == 0,
        small["CTP관측포함률_pct"] == 0,
        small["유효값포함률_pct"] == 0,
        small["유효값포함률_pct"] < 100 - 1e-8
    ],
    [
        "OUTSIDE_BRAIN_CANDIDATE",
        "OUTSIDE_OBSERVATION_INTERSECTION",
        "NO_VALID_PERFUSION",
        "PARTIALLY_EVALUABLE"
    ],
    default="FULLY_EVALUABLE"
)

small.to_csv(
    결과폴더 / "09_작은병변_평가가능성분류.csv",
    index=False,
    encoding="utf-8-sig"
)

small_counts = (
    small["평가상태"]
    .value_counts()
    .rename_axis("평가상태")
    .reset_index(name="연결성분수")
)

small_counts.to_csv(
    결과폴더 / "10_작은병변_평가가능성요약.csv",
    index=False,
    encoding="utf-8-sig"
)

# ============================================================
# 12. 관측 경계에 따른 순위성능 비교
# ============================================================

boundary_df = feature_df.merge(
    component_df[
        [
            "환자",
            "연결성분",
            "경계거리중앙값_mm",
            "관측경계2mm이내비율_pct",
            "유효값포함률_pct"
        ]
    ],
    on=["환자", "연결성분"],
    validate="many_to_one"
)

boundary_df = boundary_df.loc[
    (boundary_df["크기구간"] == "<=1mL")
    & boundary_df["평가가능"]
].copy()

# 2mm는 탐색적 거리 구분이며 임상 임계값이 아님

boundary_df["경계구간"] = np.select(
    [
        boundary_df["관측경계2mm이내비율_pct"] > 0,
        boundary_df["관측경계2mm이내비율_pct"] == 0
    ],
    [
        "HAS_NEAR_BOUNDARY_VOXEL",
        "NO_NEAR_BOUNDARY_VOXEL"
    ],
    default="UNKNOWN"
)

boundary_patient = (
    boundary_df.groupby(
        [
            "환자",
            "관류지도",
            "비교영역",
            "경계구간"
        ],
        as_index=False
    )
    .agg(
        AUROC=("AUROC", "mean"),
        연결성분수=("AUROC", "size")
    )
)

boundary_summary = (
    boundary_patient.groupby(
        [
            "관류지도",
            "비교영역",
            "경계구간"
        ],
        as_index=False
    )
    .agg(
        환자평균AUROC=("AUROC", "mean"),
        환자수=("환자", "nunique"),
        연결성분수=("연결성분수", "sum")
    )
)

boundary_summary.to_csv(
    결과폴더 / "11_관측경계별_관류신호요약.csv",
    index=False,
    encoding="utf-8-sig"
)

# ============================================================
# 13. 입력 자료 무결성 재검증
# ============================================================

print("\n[7] 입력 자료 변경 여부 검증")

integrity_rows = []

for r in 접근기록:

    current_hash = sha256_file(r["경로"])

    integrity_rows.append({
        **r,
        "SHA256_after": current_hash,
        "변경없음":
            current_hash == r["SHA256_before"]
    })

integrity_df = pd.DataFrame(integrity_rows)

integrity_df.to_csv(
    결과폴더 / "12_입력무결성검증.csv",
    index=False,
    encoding="utf-8-sig"
)

require(
    integrity_df["변경없음"].all(),
    "입력 영상 변경 확인"
)

access_df = pd.DataFrame(접근기록)

held_access = int(
    access_df["환자"].isin(보관군).sum()
)

outside_access = int(
    (~access_df["환자"].isin(개발군)).sum()
)

require(
    held_access == 0 and outside_access == 0,
    "환자 접근 통제 위반"
)

# 정답 로딩 순서 검증

expected_roles = {
    "CT", "BRAIN", "CTP_OBSERVATION", "ATLAS",
    *MAPS,
    *(f"VALID_{m}" for m in MAPS),
    "DWI_REFERENCE"
}

for subject, g in access_df.groupby("환자"):

    roles = g["역할"].tolist()

    require(
        len(roles) == 13
        and set(roles) == expected_roles
        and roles[-1] == "DWI_REFERENCE",
        "정답 로딩 순서 또는 역할 불일치"
    )

# ============================================================
# 14. 최종 검증 요약
# ============================================================

final_summary = {
    "STEP": STEP,
    "코드버전": VERSION,
    "개발군수": len(개발군),
    "보관군수": len(보관군),
    "검사성공환자수": len(환자기록),
    "검사오류환자수": len(오류기록),

    "병변연결성분수": len(component_df),
    "1mL이하연결성분수": len(small),

    "1_5mL연결성분수":
        int(size_counts["1-5mL"]),

    "5mL초과연결성분수":
        int(size_counts[">5mL"]),

    "정답전체병변부피_mL":
        float(component_df["병변부피_mL"].sum()),

    "특징비교행수": len(feature_df),

    "평가가능특징비교행수":
        int(feature_df["평가가능"].sum()),

    "작은병변완전평가불가수":
        int(small["완전평가불가"].sum()),

    "작은병변완전뇌마스크누락수":
        int(
            (small["뇌마스크포함률_pct"] == 0).sum()
        ),

    "보관군영상접근수": held_access,
    "허용외환자접근수": outside_access,

    "입력자료변경없음": True,
    "정답로딩순서검증": True,
    "27_91병변구성재현": True,

    "분할파일SHA256":
        sha256_file(분할파일),

    "Fold파일SHA256":
        sha256_file(Fold파일),

    "27_90C유효값경로원본": str(유효값원본경로표),
    "연결한지도별유효값마스크수": len(valid_paths),
    "지도별유효값경로표SHA256":
        sha256_file(유효값경로표),

    "병변정답평가사용": True,
    "정답기반후보생성": False,
    "정답기반임계값최적화": False,

    "신규모델학습": False,
    "팀원모델통합": False,
    "환자자동제외수": 0,

    "최종학습마스크승인": False,
    "실제CTP관측범위확정": False,

    "기술적조건충족": True,
    "STEP27_93자동실행": False,

    "종합판정":
        "PASS_TECHNICAL_EXPLORATORY_REVIEW",

    "결과폴더": str(결과폴더)
}

save_json(
    final_summary,
    "13_최종검증요약.json"
)

print("\n" + "=" * 85)
print("STEP 27-92 최종 결과")
print("=" * 85)

print("개발군 분석:", len(환자기록), "/71")
print("처리 오류:", len(오류기록))
print("연결성분:", len(component_df))
print("1mL 이하:", len(small))
print("특징 비교행:", len(feature_df))
print("보관군 접근:", held_access)

print("\n[작은 병변 관류 신호]")

print(
    small_summary[
        [
            "관류지도",
            "비교영역",
            "평가가능환자수",
            "환자평균AUROC",
            "환자AUROC_95CI_lower",
            "환자AUROC_95CI_upper"
        ]
    ].to_string(index=False)
)

print("\n[작은 병변 평가 가능성]")
print(small_counts.to_string(index=False))

print("\n최종 판정:", final_summary["종합판정"])
print("결과 저장 폴더:", 결과폴더)

print("\n주의:")
print("본 결과는 탐색적 병변 신호 분석입니다.")
print("최종 경색 예측 모델의 성능이 아닙니다.")
print("정답 기반 비교 영역은 실제 모델 입력에 사용하지 않습니다.")
print("최종 학습 마스크 승인은 미확정 상태입니다.")
print("27-93은 자동 실행하지 않습니다.")
