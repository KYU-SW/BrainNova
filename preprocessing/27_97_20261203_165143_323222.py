
from pathlib import Path
from datetime import datetime
from importlib import metadata

import os
import sys
import gc
import json
import time
import hashlib
import shutil
import traceback
import importlib
import inspect
import platform

import numpy as np
import pandas as pd
import nibabel as nib

from scipy import ndimage as ndi

import scipy


# =============================================================================
# 0. 실행 설정
# =============================================================================

STEP = "27-97"
VERSION = "27-97-v1"

SEED = 2797

BASE = Path(
    r"D:\Brain(Dataset)\Brain\ISLES24_outputs_v7"
    r"\atlas_batch\20261105_231601"
)

SOURCE95 = BASE / (
    "27_95_multimodal_voxel_dataset_"
    "20261202_215640_972418"
)

SOURCE96 = BASE / (
    "27_96_nested_logistic_baseline_"
    "20261202_234313_112802"
)

SPLIT_DIR = BASE / (
    "27_25_exploratory_baseline_"
    "20261115_042915_671523"
)

SPLIT_FILE = (
    SPLIT_DIR
    / "27_25_patient_split.csv"
)

FOLD_FILE = (
    SPLIT_DIR
    / "27_25_development_folds.csv"
)

EXPECTED_SPLIT_SHA = (
    "b6eeb93ebf150e0a91748a1939a9e36445"
    "c9dd6d836a80d29a0182896e58e740"
)

EXPECTED_FOLD_SHA = (
    "5b233a52a03503abadb256968627843ee3"
    "e72ba94a7b40014052a6510e24f553"
)

MAPS = [
    "CBF",
    "CBV",
    "MTT",
    "Tmax"
]

MODALITIES = [
    "NCCT",
    "CTA"
] + MAPS

CHANNELS = MODALITIES + [
    f"{m}_VALID"
    for m in MODALITIES
] + [
    "HDCTBET_BRAIN"
]

N_CHANNELS = len(CHANNELS)

# 환자 내부 영상 정규화 정책
# 실제 원본값은 27-95에 그대로 보존됩니다.

CLIP_LOW = 0.5
CLIP_HIGH = 99.5

MIN_VALID_VOXELS = 1000

MIN_SCALE = 1e-6

# GPU 및 CPU 정규화 동등성 허용 오차

GPU_ATOL = 1e-5
GPU_RTOL = 1e-4

# GPU로 이동하는 최대 voxel 수

GPU_BLOCK = 1000000

# nnU-Net Dataset ID

DATASET_ID = 797

DATASET_NAME = (
    "Dataset797_BrainNovaMultimodal"
)

# 기존 nnU-Net 환경에 패키지를
# 자동으로 설치하거나 변경하지 않음

AUTO_INSTALL = False

# GPU 사용 가능 여부 검사 후
# 정규화에 GPU 사용

USE_GPU = True
ALLOW_CPU_FALLBACK = True

# 원본 HD-CTBET 외부 병변은
# 정답에서 삭제하지 않습니다.
#
# 기본 nnU-Net 형식 외부로
# 잘못 잘리는 문제를 27-98에서 방지해야 합니다.

PRESERVE_FULL_REFERENCE = True

# 최소 디스크 여유 공간

MIN_FREE_GIB = 10

STAMP = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

OUT = BASE / (
    "27_97_resenc_3d_dataset_"
    + STAMP
)

OUT.mkdir(
    parents=True,
    exist_ok=False
)

RAW_ROOT = OUT / "nnUNet_raw"
PREPROCESSED_ROOT = (
    OUT / "nnUNet_preprocessed"
)
RESULTS_ROOT = OUT / "nnUNet_results"

RAW_DATASET = (
    RAW_ROOT / DATASET_NAME
)

IMAGES_TR = (
    RAW_DATASET / "imagesTr"
)

LABELS_TR = (
    RAW_DATASET / "labelsTr"
)

QC_DIR = OUT / "patient_QC"

for p in [
    RAW_ROOT,
    PREPROCESSED_ROOT,
    RESULTS_ROOT,
    IMAGES_TR,
    LABELS_TR,
    QC_DIR
]:

    p.mkdir(
        parents=True,
        exist_ok=True
    )

# 기존 nnU-Net 경로를 건드리지 않고
# 이번 실행에만 새로운 환경변수를 적용

os.environ["nnUNet_raw"] = str(
    RAW_ROOT
)

os.environ["nnUNet_preprocessed"] = str(
    PREPROCESSED_ROOT
)

os.environ["nnUNet_results"] = str(
    RESULTS_ROOT
)

START = time.perf_counter()

print("=" * 90)
print("27-97. Residual nnU-Net 환경 및 3D 학습 데이터 구성")
print("=" * 90)

print("결과 폴더:", OUT)
print("입력 채널:", N_CHANNELS)


# =============================================================================
# 1. 공통 함수
# =============================================================================

def require(condition, message):

    if not condition:

        raise RuntimeError(
            message
        )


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


def json_clean(obj):

    if isinstance(obj, dict):

        return {
            str(k): json_clean(v)
            for k, v in obj.items()
        }

    if isinstance(obj, (list, tuple)):

        return [
            json_clean(v)
            for v in obj
        ]

    if isinstance(obj, np.ndarray):

        return json_clean(
            obj.tolist()
        )

    if isinstance(obj, np.generic):

        return json_clean(
            obj.item()
        )

    if isinstance(obj, float):

        return (
            obj
            if np.isfinite(obj)
            else None
        )

    return obj


def save_json(data, path):

    with Path(path).open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            json_clean(data),
            f,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        )


def save_csv(
    rows,
    name,
    columns=None
):

    pd.DataFrame(
        rows,
        columns=columns
    ).to_csv(
        OUT / name,
        index=False,
        encoding="utf-8-sig"
    )


def sha256_file(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(
                4 * 1024 * 1024
            ),
            b""
        ):

            h.update(block)

    return h.hexdigest()


def unique_check(
    df,
    columns,
    message
):

    require(
        not df.duplicated(
            columns
        ).any(),
        message
    )


def safe_div(a, b):

    return float(a / b) if b else None


def nvox(mask):

    return int(
        np.count_nonzero(mask)
    )


def size_group(volume):

    if volume <= 1.0:
        return "<=1mL"

    if volume <= 5.0:
        return "1-5mL"

    return ">5mL"


def ensure_disk(required_bytes):

    free = shutil.disk_usage(
        OUT
    ).free

    reserve = int(
        MIN_FREE_GIB * 1024**3
    )

    require(
        free >= (
            required_bytes
            + reserve
        ),
        (
            "저장공간 부족: "
            f"필요={required_bytes / 1024**3:.3f}GiB, "
            f"현재={free / 1024**3:.3f}GiB"
        )
    )


def package_version(name):

    try:

        return metadata.version(
            name
        )

    except metadata.PackageNotFoundError:

        return None


# =============================================================================
# 2. 실행 환경 및 GPU 검사
# =============================================================================

print("\n[1] 실행 환경 검증")

torch = None

GPU_AVAILABLE = False
GPU_REASON = None

GPU_VERIFIED = False

try:

    import torch

    torch.manual_seed(SEED)

    if (
        USE_GPU
        and torch.cuda.is_available()
    ):

        torch.cuda.manual_seed_all(
            SEED
        )

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

        torch.backends.cudnn.benchmark = False

        test = torch.ones(
            (16, 16),
            dtype=torch.float32,
            device="cuda"
        )

        result = (
            test @ test
        ).cpu().numpy()

        require(
            np.allclose(
                result,
                16.0
            ),
            "GPU 실제 연산 실패"
        )

        del test, result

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


# =============================================================================
# 3. nnU-Net v2 및 Residual Encoder 환경 검증
# =============================================================================

print("\n[2] nnU-Net v2 환경 검증")

NNUNET_AVAILABLE = False

RESENC_AVAILABLE = False

NETWORK_AVAILABLE = False

NO_NORMALIZATION_AVAILABLE = False

SMOKE_TEST_OK = False

NNUNET_ERROR = None

PLANNER_PATH = None

NORMALIZATION_PATH = None

NETWORK_TEST = {}

try:

    nnunetv2 = importlib.import_module(
        "nnunetv2"
    )

    NNUNET_AVAILABLE = True

    planner_module = importlib.import_module(
        "nnunetv2.experiment_planning."
        "experiment_planners."
        "residual_unets.residual_encoder_unet_planners"
    )

    planner_class = getattr(
        planner_module,
        "nnUNetPlannerResEncM"
    )

    PLANNER_PATH = inspect.getfile(
        planner_class
    )

    RESENC_AVAILABLE = True

    normalization_module = importlib.import_module(
        "nnunetv2.preprocessing."
        "normalization.default_normalization_schemes"
    )

    no_norm = getattr(
        normalization_module,
        "NoNormalization"
    )

    NORMALIZATION_PATH = inspect.getfile(
        no_norm
    )

    NO_NORMALIZATION_AVAILABLE = True

    network_module = importlib.import_module(
        "dynamic_network_architectures."
        "architectures.unet"
    )

    ResidualEncoderUNet = getattr(
        network_module,
        "ResidualEncoderUNet"
    )

    NETWORK_AVAILABLE = True

    # 아래는 실제 학습 모델이 아닌
    # GPU 호환성 확인용 경량 합성 네트워크입니다.

    from torch import nn

    smoke_device = (
        "cuda"
        if GPU_AVAILABLE
        else "cpu"
    )

    smoke_model = ResidualEncoderUNet(
        input_channels=N_CHANNELS,

        n_stages=4,

        features_per_stage=[
            16, 32, 64, 128
        ],

        conv_op=nn.Conv3d,

        kernel_sizes=[
            [3, 3, 3],
            [3, 3, 3],
            [3, 3, 3],
            [3, 3, 3]
        ],

        strides=[
            [1, 1, 1],
            [2, 2, 2],
            [2, 2, 2],
            [2, 2, 2]
        ],

        n_blocks_per_stage=[
            1, 2, 2, 2
        ],

        num_classes=2,

        n_conv_per_stage_decoder=[
            1, 1, 1
        ],

        conv_bias=True,

        norm_op=nn.InstanceNorm3d,

        norm_op_kwargs={
            "eps": 1e-5,
            "affine": True
        },

        dropout_op=None,

        dropout_op_kwargs=None,

        nonlin=nn.LeakyReLU,

        nonlin_kwargs={
            "inplace": True
        },

        deep_supervision=False

    ).to(smoke_device)

    smoke_model.eval()

    if GPU_AVAILABLE:

        torch.cuda.reset_peak_memory_stats()

    synthetic_input = torch.randn(
        1,
        N_CHANNELS,
        32,
        32,
        32,
        device=smoke_device
    )

    with torch.inference_mode():

        synthetic_output = (
            smoke_model(
                synthetic_input
            )
        )

    require(
        tuple(
            synthetic_output.shape
        ) == (
            1, 2, 32, 32, 32
        ),
        "Residual Encoder 출력 크기 오류"
    )

    require(
        torch.isfinite(
            synthetic_output
        ).all().item(),
        "Residual Encoder 비유한값 출력"
    )

    NETWORK_TEST = {
        "device": smoke_device,
        "input_shape":
            list(
                synthetic_input.shape
            ),
        "output_shape":
            list(
                synthetic_output.shape
            ),
        "parameters":
            sum(
                p.numel()
                for p in
                smoke_model.parameters()
            ),
        "synthetic_forward_pass": True,
        "actual_patient_training": False,
        "actual_training_patch_verified": False,
        "GPU_peak_memory_GiB": (
            float(
                torch.cuda.max_memory_allocated()
                / 1024**3
            )
            if GPU_AVAILABLE
            else None
        )
    }

    del smoke_model
    del synthetic_input
    del synthetic_output

    gc.collect()

    if GPU_AVAILABLE:

        torch.cuda.empty_cache()

    SMOKE_TEST_OK = True

except Exception as e:

    NNUNET_ERROR = str(e)

    NETWORK_TEST = {
        "error": str(e),
        "traceback":
            traceback.format_exc(),
        "synthetic_forward_pass": False
    }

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

    "CUDA": (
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

    "GPU_total_GiB": (
        float(
            torch.cuda.get_device_properties(
                0
            ).total_memory
            / 1024**3
        )
        if GPU_AVAILABLE
        else None
    ),

    "GPU_reason":
        GPU_REASON,

    "nnunetv2_version":
        package_version("nnunetv2"),

    "dynamic_network_architectures_version":
        package_version(
            "dynamic-network-architectures"
        ),

    "batchgenerators_version":
        package_version(
            "batchgenerators"
        ),

    "batchgeneratorsv2_version":
        package_version(
            "batchgeneratorsv2"
        ),

    "nnUNet_available":
        NNUNET_AVAILABLE,

    "ResEncM_planner_available":
        RESENC_AVAILABLE,

    "ResidualEncoderUNet_available":
        NETWORK_AVAILABLE,

    "NoNormalization_available":
        NO_NORMALIZATION_AVAILABLE,

    "planner_path":
        PLANNER_PATH,

    "normalization_path":
        NORMALIZATION_PATH,

    "synthetic_network_forward_pass":
        SMOKE_TEST_OK,

    "automatic_package_installation":
        AUTO_INSTALL,

    "nnUNet_error":
        NNUNET_ERROR
}

save_json(
    environment,
    OUT / "01_실행환경.json"
)

save_json(
    NETWORK_TEST,
    OUT / "02_ResidualEncoder_합성검증.json"
)

print(
    json.dumps(
        json_clean(environment),
        ensure_ascii=False,
        indent=2
    )
)

# nnU-Net 미설치 상태에서도 데이터 검증 및
# 학습 자료 구성은 수행할 수 있지만,
# 최종 환경 판정은 REVIEW가 됩니다.

print(
    "Residual Encoder 환경:",
    (
        "PASS"
        if SMOKE_TEST_OK
        else "REVIEW"
    )
)


# =============================================================================
# 4. 기존 환자 단위 분할 검증
# =============================================================================

print("\n[3] 기존 환자 분할 검증")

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

split = read_csv(
    SPLIT_FILE
)

folds = read_csv(
    FOLD_FILE
)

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
    and not dev.intersection(
        holdout
    ),
    "기존 환자 분할 불일치"
)

require(
    len(folds) == 71
    and set(
        folds["subject"]
    ) == dev,
    "기존 Fold 대상 불일치"
)

fold_map = (
    folds.set_index("subject")
    ["validation_fold"]
    .to_dict()
)

fold_counts = (
    folds["validation_fold"]
    .value_counts()
    .sort_index()
)

require(
    list(
        fold_counts.index
    ) == [1, 2, 3, 4, 5]
    and fold_counts.tolist()
    == [15, 14, 14, 14, 14],
    "기존 Fold 인원 불일치"
)

print("개발군:", len(dev))
print("보관군:", len(holdout))

for fold, count in fold_counts.items():

    print(
        f"Outer {fold}: "
        f"Train={71-count}, "
        f"Validation={count}"
    )


# =============================================================================
# 5. STEP 27-95 및 STEP 27-96 검증
# =============================================================================

print("\n[4] 이전 단계 검증")

summary95_path = (
    SOURCE95
    / "19_최종검증요약.json"
)

summary96_path = (
    SOURCE96
    / "27_최종검증요약.json"
)

ready95_path = (
    SOURCE95
    / "_DATASET_READY.json"
)

schema95_path = (
    SOURCE95
    / "03_학습특징스키마.json"
)

manifest95_path = (
    SOURCE95
    / "12_학습데이터_저장경로_SHA256.csv"
)

patient95_path = (
    SOURCE95
    / "05_환자별_데이터구성결과.csv"
)

component95_path = (
    SOURCE95
    / "09_병변연결성분_보존검증.csv"
)

input95_path = (
    SOURCE95
    / "02_입력경로_SHA256검증.csv"
)

summary95 = read_json(
    summary95_path
)

summary96 = read_json(
    summary96_path
)

ready95 = read_json(
    ready95_path
)

schema95 = read_json(
    schema95_path
)

require(
    summary95["STEP"] == "27-95"
    and summary95[
        "기술적조건충족"
    ] is True
    and summary95[
        "검사성공환자수"
    ] == 71
    and summary95[
        "보관군영상접근수"
    ] == 0,
    "27-95 이전 결과 검증 실패"
)

require(
    ready95["status"] == "PASS"
    and ready95[
        "summary_SHA256"
    ] == sha256_file(
        summary95_path
    ),
    "27-95 완료 표식 불일치"
)

require(
    summary96["STEP"] == "27-96"
    and summary96[
        "기술적조건충족"
    ] is True
    and summary96[
        "OOF환자수"
    ] == 71
    and summary96[
        "완료OuterFold"
    ] == 5
    and summary96[
        "보관군접근수"
    ] == 0,
    "27-96 기준 모델 검증 실패"
)

require(
    schema95["feature_count"] == 75
    and schema95["category_count"] == 2
    and schema95["storage_order"]
    == "FEATURE_BY_VOXEL"
    and schema95["voxel_index_order"]
    == "C_ORDER"
    and schema95[
        "reference_features_included"
    ] is False
    and schema95[
        "global_normalization"
    ] is False,
    "27-95 특징 구성 불일치"
)

FEATURE_NAMES = schema95[
    "continuous_features"
]

FEATURE_INDEX = {
    name: i
    for i, name in enumerate(
        FEATURE_NAMES
    )
}

for m in MODALITIES:

    require(
        f"{m}_RAW" in FEATURE_INDEX
        and f"{m}_VALID"
        in FEATURE_INDEX,
        f"{m}: 기존 영상 특징 누락"
    )

BASELINE_METRICS = {
    "AUROC":
        summary96[
            "OOF_환자평균성능"
        ]["AUROC"],

    "AP":
        summary96[
            "OOF_환자평균성능"
        ]["AP"],

    "Precision":
        summary96[
            "OOF_환자평균성능"
        ]["Precision"],

    "Recall_full":
        summary96[
            "OOF_환자평균성능"
        ]["Recall_full"],

    "Dice_full":
        summary96[
            "OOF_환자평균성능"
        ]["Dice_full"],

    "Small_component_detection_any":
        summary96[
            "작은병변탐지율_ANY"
        ],

    "FP_components_per_patient":
        summary96[
            "평균FP연결성분수"
        ]
}

save_json(
    BASELINE_METRICS,
    OUT / "03_LogisticRegression_기준성능.json"
)

print(
    "기존 Logistic Regression 성능 보존:"
)

print(
    json.dumps(
        BASELINE_METRICS,
        ensure_ascii=False,
        indent=2
    )
)


# =============================================================================
# 6. 이전 학습 자료 및 원본 경로 Manifest
# =============================================================================

manifest95 = read_csv(
    manifest95_path
)

patient95 = read_csv(
    patient95_path
)

components95 = read_csv(
    component95_path
)

inputs95 = read_csv(
    input95_path
)

unique_check(
    manifest95,
    ["환자", "역할"],
    "27-95 저장 자료 중복"
)

unique_check(
    patient95,
    ["환자"],
    "27-95 환자 중복"
)

unique_check(
    components95,
    ["환자", "연결성분"],
    "27-95 연결성분 중복"
)

unique_check(
    inputs95,
    ["환자", "역할"],
    "27-95 입력 자료 중복"
)

require(
    len(manifest95) == 426
    and len(patient95) == 71
    and len(components95) == 960
    and len(inputs95) == 1207,
    "이전 단계 자료 구성 불일치"
)

for df in [
    manifest95,
    patient95,
    components95,
    inputs95
]:

    require(
        set(df["환자"]) == dev,
        "이전 결과 환자 불일치"
    )

manifest_index = (
    manifest95.set_index(
        ["환자", "역할"]
    )
)

input_index = (
    inputs95.set_index(
        ["환자", "역할"]
    )
)

patient_index = (
    patient95.set_index(
        "환자"
    )
)

protected_paths = [
    SPLIT_FILE,
    FOLD_FILE,
    summary95_path,
    summary96_path,
    ready95_path,
    schema95_path,
    manifest95_path,
    patient95_path,
    component95_path,
    input95_path
]

protected_hashes = {
    str(p): sha256_file(p)
    for p in protected_paths
}

access_rows = []
input_integrity = {}

channel_rows = []
gpu_rows = []
patient_rows = []
component_rows = []
output_rows = []
error_rows = []


# =============================================================================
# 7. 환자별 입력 자료 접근
# =============================================================================

def load_cached_file(
    subject,
    role,
    expected_path
):

    require(
        subject in dev
        and subject not in holdout,
        "보관군 또는 허용외 환자 접근 금지"
    )

    row = manifest_index.loc[
        (subject, role)
    ]

    path = Path(
        row["경로"]
    ).resolve()

    require(
        path
        == expected_path.resolve()
        and path.is_file(),
        f"{subject} {role}: 기존 경로 불일치"
    )

    require(
        path.stat().st_size
        == int(
            row["파일크기_bytes"]
        ),
        "기존 파일 크기 불일치"
    )

    digest = sha256_file(
        path
    )

    require(
        digest
        == str(
            row["SHA256"]
        ).lower(),
        f"{subject} {role}: SHA256 불일치"
    )

    input_integrity[
        str(path)
    ] = digest

    access_rows.append({
        "환자": subject,
        "역할": role,
        "경로": str(path),
        "SHA256_before": digest,
        "정답전용":
            role.startswith("Y_")
    })

    return path


def load_brain_mask(
    subject,
    meta
):

    row = input_index.loc[
        (subject, "BRAIN")
    ]

    path = Path(
        row["경로"]
    ).resolve()

    expected = (
        BASE
        / (
            "27_90B_1_brain_domain_"
            "reconstruction_full_"
            "20261201_154050_295369"
        )
        / "brain_domain_candidates"
        / subject
        / "hdctbet_brain_domain_candidate.nii.gz"
    ).resolve()

    require(
        path == expected,
        "기존 HD-CTBET 경로 불일치"
    )

    digest = sha256_file(
        path
    )

    require(
        digest
        == str(
            row["기대SHA256"]
        ).lower(),
        "HD-CTBET 마스크 변경 발견"
    )

    img = nib.load(
        str(path)
    )

    require(
        img.shape
        == tuple(meta["shape"])
        and np.allclose(
            img.affine,
            np.asarray(meta["affine"]),
            atol=1e-4,
            rtol=0
        ),
        "HD-CTBET 공간 정보 불일치"
    )

    arr = img.get_fdata(
        dtype=np.float32,
        caching="unchanged"
    )

    require(
        np.isin(
            arr,
            [0, 1]
        ).all(),
        "HD-CTBET 마스크 비이진값"
    )

    input_integrity[
        str(path)
    ] = digest

    access_rows.append({
        "환자": subject,
        "역할": "HDCTBET_BRAIN",
        "경로": str(path),
        "SHA256_before": digest,
        "정답전용": False
    })

    return img, arr == 1


# =============================================================================
# 8. 환자별 정규화
# =============================================================================

def normalization_parameters(
    raw,
    valid
):

    values = raw[valid]

    require(
        np.isfinite(values).all(),
        "유효 voxel에 비유한값 존재"
    )

    if len(values) == 0:

        return {
            "valid_count": 0,
            "clip_low": 0.0,
            "clip_high": 0.0,
            "center": 0.0,
            "scale": 1.0,
            "method":
                "NO_VALID_VALUES",
            "warning": True
        }

    if len(values) < MIN_VALID_VOXELS:

        low = float(
            values.min()
        )

        high = float(
            values.max()
        )

        warning = True

    else:

        low, high = np.percentile(
            values,
            [
                CLIP_LOW,
                CLIP_HIGH
            ]
        )

        warning = False

    clipped = np.clip(
        values,
        low,
        high
    ).astype(np.float64)

    center = float(
        np.mean(clipped)
    )

    scale = float(
        np.std(clipped)
    )

    if (
        not np.isfinite(scale)
        or scale < MIN_SCALE
    ):

        scale = 1.0
        warning = True

    return {
        "valid_count":
            len(values),
        "clip_low": float(low),
        "clip_high": float(high),
        "center": center,
        "scale": scale,
        "method":
            "PATIENT_VALID_REGION_ZSCORE",
        "warning": warning
    }


def normalize_cpu(
    raw,
    valid,
    params
):

    out = np.zeros(
        len(raw),
        dtype=np.float32
    )

    if valid.any():

        values = raw[
            valid
        ].astype(np.float64)

        values = np.clip(
            values,
            params["clip_low"],
            params["clip_high"]
        )

        values = (
            values
            - params["center"]
        ) / params["scale"]

        out[valid] = values.astype(
            np.float32
        )

    return out


def normalize_gpu(
    raw,
    valid,
    params
):

    out = np.zeros(
        len(raw),
        dtype=np.float32
    )

    for begin in range(
        0,
        len(raw),
        GPU_BLOCK
    ):

        end = min(
            len(raw),
            begin + GPU_BLOCK
        )

        selected = valid[
            begin:end
        ]

        if not selected.any():

            continue

        values = raw[
            begin:end
        ][selected]

        with torch.inference_mode():

            t = torch.as_tensor(
                values,
                dtype=torch.float64,
                device="cuda"
            )

            t = torch.clamp(
                t,
                min=params["clip_low"],
                max=params["clip_high"]
            )

            t = (
                t
                - params["center"]
            ) / params["scale"]

            result = (
                t.to(torch.float32)
                .cpu()
                .numpy()
            )

        block = out[
            begin:end
        ]

        block[selected] = result

        del t, result

    torch.cuda.synchronize()

    return out


def normalize_checked(
    subject,
    modality,
    raw,
    valid
):

    params = (
        normalization_parameters(
            raw,
            valid
        )
    )

    start = time.perf_counter()

    backend = "CPU"
    fallback_reason = None
    equivalence = None

    if GPU_AVAILABLE:

        try:

            result = normalize_gpu(
                raw,
                valid,
                params
            )

            # 환자별 실제 데이터 전체를 대상으로
            # CPU와 GPU 정규화 결과를 비교합니다.
            #
            # 단순 정규화 연산이므로
            # 전체 검증의 부담은 제한적입니다.

            cpu = normalize_cpu(
                raw,
                valid,
                params
            )

            equivalence = bool(
                np.allclose(
                    result,
                    cpu,
                    atol=GPU_ATOL,
                    rtol=GPU_RTOL
                )
            )

            if equivalence:

                backend = "GPU"

            else:

                result = cpu

                backend = "CPU_FALLBACK"

                fallback_reason = (
                    "CPU_GPU_NUMERICAL_DIFFERENCE"
                )

            del cpu

        except Exception as e:

            require(
                ALLOW_CPU_FALLBACK,
                str(e)
            )

            result = normalize_cpu(
                raw,
                valid,
                params
            )

            backend = "CPU_FALLBACK"

            fallback_reason = str(e)

    else:

        result = normalize_cpu(
            raw,
            valid,
            params
        )

    require(
        np.isfinite(result).all(),
        "정규화 후 NaN 또는 Inf 발견"
    )

    require(
        np.all(
            result[~valid] == 0
        ),
        "결측 위치 채움값 불일치"
    )

    gpu_rows.append({
        "환자": subject,
        "영상": modality,
        "backend": backend,
        "CPU_GPU_equivalence":
            equivalence,
        "fallback_reason":
            fallback_reason,
        "seconds":
            time.perf_counter() - start
    })

    return result, params


# =============================================================================
# 9. 합성 데이터 검증
# =============================================================================

print("\n[5] 정규화 및 결측 정책 검증")

test_raw = np.array([
    -100.0,
    -10.0,
    0.0,
    10.0,
    100.0,
    np.nan
], dtype=np.float32)

test_valid = np.array([
    True,
    True,
    True,
    True,
    True,
    False
])

test_param = (
    normalization_parameters(
        test_raw,
        test_valid
    )
)

test_cpu = normalize_cpu(
    test_raw,
    test_valid,
    test_param
)

require(
    np.isfinite(test_cpu).all()
    and test_cpu[-1] == 0,
    "합성 정규화 검사 실패"
)

if GPU_AVAILABLE:

    try:

        test_gpu = normalize_gpu(
            test_raw,
            test_valid,
            test_param
        )

        GPU_VERIFIED = bool(
            np.allclose(
                test_cpu,
                test_gpu,
                atol=GPU_ATOL,
                rtol=GPU_RTOL
            )
        )

    except Exception:

        GPU_VERIFIED = False

    if not GPU_VERIFIED:

        require(
            ALLOW_CPU_FALLBACK,
            "GPU 정규화 검사 실패"
        )

        # 이후 영상 정규화는 CPU 사용

        GPU_AVAILABLE = False

save_json({
    "synthetic_normalization":
        True,

    "invalid_voxel_filled_zero":
        True,

    "validity_channel_required":
        True,

    "GPU_normalization_verified":
        GPU_VERIFIED,

    "dataset_level_fit":
        False

}, OUT / "04_정규화_합성검증.json")


# =============================================================================
# 10. NIfTI 저장 및 재현성 확인
# =============================================================================

def save_nifti_verified(
    arr,
    path,
    affine,
    dtype,
    subject,
    role
):

    arr = np.asarray(
        arr,
        dtype=dtype
    )

    require(
        np.isfinite(arr).all(),
        f"{role}: 저장 영상 비유한값"
    )

    img = nib.Nifti1Image(
        arr,
        affine
    )

    img.set_data_dtype(
        dtype
    )

    img.header.set_xyzt_units(
        xyz="mm"
    )

    img.set_qform(
        affine,
        code=1
    )

    img.set_sform(
        affine,
        code=1
    )

    # 환자별 파일 임시 저장 후 교체
    # 중간 실패 시 불완전 파일 방지

    temp_path = path.with_name(
        path.name.replace(
            ".nii.gz",
            ".tmp.nii.gz"
        )
    )

    nib.save(
        img,
        str(temp_path)
    )

    checked = nib.load(
        str(temp_path)
    )

    require(
        checked.shape == arr.shape
        and np.allclose(
            checked.affine,
            affine,
            atol=1e-4,
            rtol=0
        ),
        "NIfTI 저장 공간 정보 재현 실패"
    )

    require(
        checked.header.get_xyzt_units()[0]
        == "mm",
        "NIfTI 공간 단위 불일치"
    )

    reloaded = np.asanyarray(
        checked.dataobj
    )

    require(
        np.array_equal(
            reloaded,
            arr
        ),
        "NIfTI 저장값 재현 실패"
    )

    del reloaded
    del checked

    os.replace(
        temp_path,
        path
    )

    digest = sha256_file(
        path
    )

    output_rows.append({
        "환자": subject,
        "역할": role,
        "경로": str(path),
        "dtype": str(
            np.dtype(dtype)
        ),
        "shape": str(
            arr.shape
        ),
        "파일크기_bytes":
            path.stat().st_size,
        "SHA256": digest,
        "저장값재현": True
    })

    return digest


# =============================================================================
# 11. 환자별 3D 멀티모달 데이터 생성
# =============================================================================

def process_patient(
    subject,
    index
):

    started = time.perf_counter()

    print("\n" + "-" * 90)

    print(
        f"[환자 {index}/71] {subject}",
        flush=True
    )

    xp = (
        SOURCE95
        / "features_X"
        / subject
    )

    yp = (
        SOURCE95
        / "labels_y"
        / subject
    )

    meta_path = load_cached_file(
        subject,
        "PATIENT_METADATA",
        SOURCE95
        / "patient_metadata"
        / f"{subject}.json"
    )

    meta = read_json(
        meta_path
    )

    require(
        meta["환자"] == subject
        and meta["validation_fold"]
        == int(fold_map[subject])
        and meta["feature_names"]
        == FEATURE_NAMES
        and meta[
            "X_saved_before_label"
        ] is True,
        "환자 메타데이터 불일치"
    )

    shape = tuple(
        meta["shape"]
    )

    affine = np.asarray(
        meta["affine"],
        dtype=np.float64
    )

    spacing = np.asarray(
        meta["spacing_mm"],
        dtype=np.float64
    )

    require(
        affine.shape == (4, 4)
        and np.isfinite(affine).all()
        and len(shape) == 3
        and np.all(
            spacing > 0
        ),
        "영상 공간 정보 오류"
    )

    voxel_ml = float(
        abs(
            np.linalg.det(
                affine[:3, :3]
            )
        ) / 1000
    )

    require(
        np.isclose(
            voxel_ml,
            meta["voxel_volume_mL"],
            atol=1e-10,
            rtol=1e-6
        ),
        "voxel 부피 불일치"
    )

    require(
        np.allclose(
            nib.affines.voxel_sizes(
                affine
            ),
            spacing,
            atol=1e-5
        ),
        "voxel spacing 불일치"
    )

    # 저장 공간은 압축 전 최대 크기에
    # 가까운 보수적인 값으로 검사

    max_bytes = int(
        np.prod(shape)
    ) * (
        6 * 4
        + 7
        + 1
    )

    ensure_disk(
        max_bytes
    )

    # -------------------------------------------------------------------------
    # 11-1. 정답 접근 전 X 자료 로딩
    # -------------------------------------------------------------------------

    x_path = load_cached_file(
        subject,
        "X_CONTINUOUS",
        xp / "X_continuous.npy"
    )

    flat_path = load_cached_file(
        subject,
        "VOXEL_INDEX",
        xp / "voxel_flat_index.npy"
    )

    X = np.load(
        x_path,
        mmap_mode="r",
        allow_pickle=False
    )

    flat = np.load(
        flat_path,
        mmap_mode="r",
        allow_pickle=False
    )

    require(
        X.dtype == np.float32
        and X.shape
        == (75, len(flat))
        and flat.ndim == 1
        and flat.dtype == np.int64
        and len(flat)
        == meta["brain_voxel_count"],
        "27-95 특징 배열 오류"
    )

    require(
        flat[0] >= 0
        and flat[-1]
        < np.prod(shape)
        and np.all(
            np.diff(flat) > 0
        ),
        "voxel 인덱스 오류"
    )

    brain_img, brain = (
        load_brain_mask(
            subject,
            meta
        )
    )

    require(
        np.array_equal(
            np.flatnonzero(
                brain.ravel()
            ),
            flat
        ),
        "기존 HD-CTBET 인덱스 불일치"
    )

    # -------------------------------------------------------------------------
    # 11-2. 영상 6채널 및 유효성 6채널 생성
    # -------------------------------------------------------------------------

    generated_image_hashes = {}

    patient_channel_info = []

    for channel_id, modality in enumerate(
        MODALITIES
    ):

        modality_start = (
            time.perf_counter()
        )

        print(
            f"  [영상 {channel_id+1}/6] "
            f"{modality}",
            flush=True
        )

        raw = np.asarray(
            X[
                FEATURE_INDEX[
                    f"{modality}_RAW"
                ]
            ],
            dtype=np.float32
        )

        valid_values = np.asarray(
            X[
                FEATURE_INDEX[
                    f"{modality}_VALID"
                ]
            ]
        )

        require(
            np.isin(
                valid_values,
                [0, 1]
            ).all(),
            "유효성 채널 비이진값"
        )

        valid = (
            valid_values == 1
        )

        require(
            np.array_equal(
                np.isfinite(raw),
                valid
            ),
            "원본값과 유효성 채널 불일치"
        )

        # CTA 패딩 후보는 확인된 관측 불가 범위가
        # 아니므로 자동 제거하지 않음
        #
        # 후속 민감도 실험에서 별도 관리

        normalized, params = (
            normalize_checked(
                subject,
                modality,
                raw,
                valid
            )
        )

        image_3d = np.zeros(
            shape,
            dtype=np.float32
        )

        valid_3d = np.zeros(
            shape,
            dtype=np.uint8
        )

        image_3d.ravel()[
            flat
        ] = normalized

        valid_3d.ravel()[
            flat
        ] = valid.astype(
            np.uint8
        )

        require(
            not np.any(
                image_3d[~brain] != 0
            )
            and not np.any(
                valid_3d[~brain] != 0
            ),
            "뇌 후보 외부 영상 정책 불일치"
        )

        image_path = (
            IMAGES_TR
            / (
                f"{subject}_"
                f"{channel_id:04d}.nii.gz"
            )
        )

        valid_path = (
            IMAGES_TR
            / (
                f"{subject}_"
                f"{channel_id+6:04d}.nii.gz"
            )
        )

        digest = save_nifti_verified(
            image_3d,
            image_path,
            affine,
            np.float32,
            subject,
            modality
        )

        generated_image_hashes[
            str(image_path)
        ] = digest

        digest = save_nifti_verified(
            valid_3d,
            valid_path,
            affine,
            np.uint8,
            subject,
            f"{modality}_VALID"
        )

        generated_image_hashes[
            str(valid_path)
        ] = digest

        channel_info = {
            "환자": subject,
            "영상": modality,
            "channel_id": channel_id,
            "valid_channel_id":
                channel_id+6,
            "전체뇌voxel수":
                len(flat),

            "유효voxel수":
                int(valid.sum()),

            "미관측또는결측voxel수":
                int(
                    (~valid).sum()
                ),

            "유효비율_pct":
                100 * float(
                    valid.mean()
                ),

            "정규화중심":
                params["center"],

            "정규화scale":
                params["scale"],

            "clip_low":
                params["clip_low"],

            "clip_high":
                params["clip_high"],

            "정규화경고":
                params["warning"],

            "정규화방식":
                params["method"],

            "정답사용":
                False,

            "seconds":
                time.perf_counter()
                - modality_start
        }

        channel_rows.append(
            channel_info
        )

        patient_channel_info.append(
            channel_info
        )

        print(
            "    유효 비율:",
            round(
                100 * valid.mean(),
                2
            ),
            "%",
            "| 완료:",
            round(
                time.perf_counter()
                - modality_start,
                2
            ),
            "초",
            flush=True
        )

        del raw
        del valid
        del valid_values
        del normalized
        del image_3d
        del valid_3d

        gc.collect()

    # -------------------------------------------------------------------------
    # 11-3. HD-CTBET 채널 저장
    # -------------------------------------------------------------------------

    brain_path = (
        IMAGES_TR
        / f"{subject}_0012.nii.gz"
    )

    digest = save_nifti_verified(
        brain.astype(np.uint8),
        brain_path,
        affine,
        np.uint8,
        subject,
        "HDCTBET_BRAIN"
    )

    generated_image_hashes[
        str(brain_path)
    ] = digest

    require(
        len(
            generated_image_hashes
        ) == N_CHANNELS,
        "입력 영상 채널 수 불일치"
    )

    print(
        "  [13채널] X 저장 완료",
        flush=True
    )

    del X
    gc.collect()

    # -------------------------------------------------------------------------
    # 11-4. X 저장 후 정답 로딩
    # -------------------------------------------------------------------------

    y_path = load_cached_file(
        subject,
        "Y_VOXEL",
        yp / "y_voxel.npy"
    )

    full_path = load_cached_file(
        subject,
        "Y_FULL_REFERENCE",
        yp / "y_full_reference.npy"
    )

    y = np.load(
        y_path,
        mmap_mode="r",
        allow_pickle=False
    )

    full = np.load(
        full_path,
        mmap_mode="r",
        allow_pickle=False
    )

    require(
        full.shape == shape
        and full.dtype == np.uint8
        and y.dtype == np.uint8
        and np.isin(
            full,
            [0, 1]
        ).all(),
        "전체 정답 마스크 오류"
    )

    require(
        np.array_equal(
            full.ravel()[flat],
            y
        ),
        "뇌 내부 정답 재현 실패"
    )

    positive_total = int(
        full.sum()
    )

    positive_inside = int(
        y.sum()
    )

    positive_outside = (
        positive_total
        - positive_inside
    )

    old_patient = patient_index.loc[
        subject
    ]

    require(
        positive_total
        == int(
            old_patient[
                "전체정답voxel수"
            ]
        )

        and positive_inside
        == int(
            old_patient[
                "양성voxel수"
            ]
        )

        and len(flat)
        == int(
            old_patient[
                "뇌voxel수"
            ]
        ),
        "기존 환자별 정답 구성 변경"
    )

    # 정답을 brain mask로 자르지 않음

    label_path = (
        LABELS_TR
        / f"{subject}.nii.gz"
    )

    save_nifti_verified(
        full,
        label_path,
        affine,
        np.uint8,
        subject,
        "FINAL_LESION"
    )

    # -------------------------------------------------------------------------
    # 11-5. 기존 연결성분 재현성 검증
    # -------------------------------------------------------------------------

    reference = (
        full == 1
    )

    labels, n_components = ndi.label(
        reference,
        structure=np.ones(
            (3, 3, 3),
            dtype=bool
        )
    )

    counts = np.bincount(
        labels.ravel(),
        minlength=n_components+1
    )

    inside_counts = np.bincount(
        labels[brain],
        minlength=n_components+1
    )

    previous = (
        components95.loc[
            components95["환자"]
            == subject
        ]
        .set_index("연결성분")
    )

    require(
        set(
            previous.index.astype(int)
        )
        == set(
            range(
                1,
                n_components+1
            )
        ),
        "기존 병변 연결성분 ID 불일치"
    )

    for cid in range(
        1,
        n_components+1
    ):

        count = int(
            counts[cid]
        )

        inside_count = int(
            inside_counts[cid]
        )

        volume = count * voxel_ml

        require(
            count
            == int(
                previous.loc[
                    cid,
                    "voxel수"
                ]
            )
            and np.isclose(
                volume,
                previous.loc[
                    cid,
                    "병변부피_mL"
                ],
                atol=1e-7,
                rtol=0
            )
            and inside_count
            == int(
                previous.loc[
                    cid,
                    "뇌마스크내voxel수"
                ]
            ),
            "기존 연결성분 정보 변경"
        )

        component_rows.append({
            "환자": subject,
            "연결성분": cid,
            "voxel수": count,
            "병변부피_mL": volume,
            "크기구간":
                size_group(volume),
            "뇌내정답voxel수":
                inside_count,
            "뇌외정답voxel수":
                count-inside_count,
            "전체정답보존": True,
            "리샘플링수행": False
        })

    del labels
    del counts
    del inside_counts

    # -------------------------------------------------------------------------
    # 11-6. 정답 접근 후 입력 영상 변경 검사
    # -------------------------------------------------------------------------

    for path, before in (
        generated_image_hashes.items()
    ):

        require(
            sha256_file(
                Path(path)
            ) == before,
            "정답 접근 이후 X 변경"
        )

    # -------------------------------------------------------------------------
    # 11-7. nnU-Net 자동 crop 위험성 기록
    # -------------------------------------------------------------------------

    # 표준 nnU-Net은 비영점 영역을 기반으로
    # crop을 수행할 수 있습니다.
    #
    # X의 비영점 영역은 현재 brain domain에
    # 한정되므로 brain domain 외부의 정답이
    # crop 과정에서 누락될 가능성을 검사합니다.
    #
    # 이번 단계에서는 crop을 수행하지 않습니다.

    brain_bounds = ndi.find_objects(
        brain.astype(np.uint8)
    )[0]

    brain_bbox_volume = int(
        np.prod([
            s.stop-s.start
            for s in brain_bounds
        ])
    )

    reference_inside_bbox = int(
        reference[
            brain_bounds
        ].sum()
    )

    bbox_outside_reference = (
        positive_total
        - reference_inside_bbox
    )

    patient_qc = {
        "환자": subject,
        "outer_fold":
            int(fold_map[subject]),

        "shape": list(shape),

        "affine": affine.tolist(),

        "spacing_mm":
            spacing.tolist(),

        "voxel_volume_mL":
            voxel_ml,

        "brain_bbox": [
            [
                s.start,
                s.stop
            ]
            for s in brain_bounds
        ],

        "brain_bbox_volume_voxels":
            brain_bbox_volume,

        "brain_voxel_count":
            len(flat),

        "reference_voxel_count":
            positive_total,

        "reference_outside_brain":
            positive_outside,

        "reference_outside_brain_bbox":
            bbox_outside_reference,

        "full_reference_retained":
            True,

        "crop_performed":
            False,

        "resampling_performed":
            False,

        "image_channels":
            CHANNELS,

        "X_saved_before_y":
            True,

        "X_unchanged_after_y":
            True,

        "clinical_variables_included":
            False,

        "reperfusion_time_included":
            False,

        "normalization":
            patient_channel_info
    }

    save_json(
        patient_qc,
        QC_DIR / f"{subject}.json"
    )

    patient_rows.append({
        "환자": subject,

        "outer_fold":
            int(fold_map[subject]),

        "상태": "SUCCESS",

        "채널수":
            N_CHANNELS,

        "뇌voxel수":
            len(flat),

        "전체정답voxel수":
            positive_total,

        "뇌내정답voxel수":
            positive_inside,

        "뇌외정답voxel수":
            positive_outside,

        "뇌bbox외정답voxel수":
            bbox_outside_reference,

        "정답전체병변부피_mL":
            positive_total
            * voxel_ml,

        "연결성분수":
            n_components,

        "정답보존율_pct":
            100.0,

        "정답로딩전X저장":
            True,

        "정답로딩후X변경없음":
            True,

        "리샘플링":
            False,

        "crop":
            False,

        "seconds":
            time.perf_counter()
            - started
    })

    print(
        f"[완료 {index}/71]",
        subject,
        "| 채널:",
        N_CHANNELS,
        "| 병변 연결성분:",
        n_components,
        "| 소요시간:",
        round(
            time.perf_counter()
            - started,
            2
        ),
        "초",
        flush=True
    )

    del brain
    del brain_img
    del reference
    del y
    del full
    del flat

    gc.collect()


# =============================================================================
# 12. 전체 환자 3D 학습 자료 생성
# =============================================================================

print("\n[6] 개발군 71명 3D 영상 구성 시작")

save_json({
    "STEP": STEP,
    "VERSION": VERSION,
    "seed": SEED,
    "dataset_id": DATASET_ID,
    "dataset_name": DATASET_NAME,
    "channels": CHANNELS,
    "development_patients": 71,
    "holdout_patients": 18,
    "patient_specific_normalization": True,
    "global_dataset_normalization": False,
    "normalization_clip_percentiles": [
        CLIP_LOW,
        CLIP_HIGH
    ],
    "label_cropping": False,
    "image_resampling": False,
    "label_resampling": False,
    "full_reference_preserved": True,
    "clinical_information": False,
    "reperfusion_time": False,
    "external_pretrained_weights": False,
    "model_training": False,
    "team_model_integration": False

}, OUT / "00_실행설정.json")

for index, subject in enumerate(
    sorted(dev),
    start=1
):

    try:

        process_patient(
            subject,
            index
        )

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

        # 불완전 자료가 존재해도
        # 학습 단계로 자동 진행하지 않습니다.

        break

    finally:

        save_csv(
            patient_rows,
            "05_환자별_3D데이터구성결과.csv"
        )

        save_csv(
            channel_rows,
            "06_영상별_정규화및유효성.csv"
        )

        save_csv(
            gpu_rows,
            "07_CPU_GPU_연산검증.csv"
        )

        save_csv(
            component_rows,
            "08_병변연결성분_보존검증.csv"
        )

        save_csv(
            output_rows,
            "09_생성NIfTI_저장경로_SHA256.csv"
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

        gc.collect()

        if GPU_AVAILABLE:

            torch.cuda.empty_cache()

print(
    "\n3D 자료 생성 완료 환자:",
    len(patient_rows),
    "/ 71"
)


# =============================================================================
# 13. nnU-Net dataset.json 구성
# =============================================================================

# 환자별 사전 정규화가 완료되어 있으므로
# nnU-Net 내부의 추가 intensity normalization은
# NoNormalization으로 지정하도록 합니다.
#
# channel_names의 이름만으로 설치 버전에서
# 실제 NoNormalization이 적용되는지는
# 27-98 plans에서 별도로 강제 검증합니다.

dataset_json = {
    "channel_names": {
        str(i):
            f"noNorm_{name}"
        for i, name in enumerate(
            CHANNELS
        )
    },

    "labels": {
        "background": 0,
        "final_infarct": 1
    },

    "numTraining":
        len(patient_rows),

    "file_ending":
        ".nii.gz",

    "name":
        "BrainNova Multimodal Final Infarct Prediction",

    "description":
        (
            "NCCT, CTA, CBF, CBV, MTT, Tmax, "
            "six validity channels and HD-CTBET."
        ),

    "reference":
        "ISLES24",

    "release":
        VERSION,

    "overwrite_image_reader_writer":
        "NibabelIO"
}

save_json(
    dataset_json,
    RAW_DATASET / "dataset.json"
)


# =============================================================================
# 14. 기존 Outer Fold 분할을 nnU-Net 형식으로 변환
# =============================================================================

print("\n[7] 기존 Outer Fold 분할 저장")

nnunet_splits = []

split_rows = []

for outer_fold in range(
    1, 6
):

    train = sorted(
        s for s in dev
        if int(fold_map[s])
        != outer_fold
    )

    val = sorted(
        s for s in dev
        if int(fold_map[s])
        == outer_fold
    )

    require(
        not set(train).intersection(
            val
        )
        and (
            set(train) | set(val)
        ) == dev
        and not (
            set(train) | set(val)
        ).intersection(holdout),
        "nnU-Net 환자 분할 오류"
    )

    nnunet_splits.append({
        "train": train,
        "val": val
    })

    for s in train:

        split_rows.append({
            "nnunet_fold":
                outer_fold-1,
            "existing_outer_fold":
                outer_fold,
            "환자": s,
            "역할": "OUTER_TRAIN"
        })

    for s in val:

        split_rows.append({
            "nnunet_fold":
                outer_fold-1,
            "existing_outer_fold":
                outer_fold,
            "환자": s,
            "역할": "OUTER_VALIDATION"
        })

save_json(
    nnunet_splits,
    OUT / "10_splits_final_reference.json"
)

save_csv(
    split_rows,
    "11_nnUNet_OuterFold_환자분할.csv"
)

# 주의:
# 이 파일은 기존 분할의 참조용 파일입니다.
# 실제 학습에서는 Outer validation을
# early stopping에 사용하지 않도록
# Outer train 내부에서 별도의
# inner training/stopping split을 구성해야 합니다.


# =============================================================================
# 15. 전체 생성 자료 구성 검증
# =============================================================================

print("\n[8] 전체 3D 학습 자료 검증")

completed_ids = {
    r["환자"]
    for r in patient_rows
}

expected_images = {
    f"{s}_{i:04d}.nii.gz"
    for s in completed_ids
    for i in range(
        N_CHANNELS
    )
}

actual_images = {
    p.name
    for p in IMAGES_TR.glob(
        "*.nii.gz"
    )
}

expected_labels = {
    f"{s}.nii.gz"
    for s in completed_ids
}

actual_labels = {
    p.name
    for p in LABELS_TR.glob(
        "*.nii.gz"
    )
}

files_ok = (
    actual_images
    == expected_images

    and actual_labels
    == expected_labels
)

expected_output_count = (
    len(completed_ids)
    * (N_CHANNELS+1)
)

output_ok = (
    len(output_rows)
    == expected_output_count
    and all(
        Path(r["경로"]).is_file()
        for r in output_rows
    )
)

component_df = pd.DataFrame(
    component_rows
)

if len(component_df):

    unique_check(
        component_df,
        ["환자", "연결성분"],
        "생성 병변 연결성분 중복"
    )

    size_counts = (
        component_df[
            "크기구간"
        ]
        .value_counts()
        .to_dict()
    )

    total_volume = float(
        component_df[
            "병변부피_mL"
        ].sum()
    )

else:

    size_counts = {}
    total_volume = 0.0

total_brain = sum(
    r["뇌voxel수"]
    for r in patient_rows
)

total_reference = sum(
    r["전체정답voxel수"]
    for r in patient_rows
)

outside_reference = sum(
    r["뇌외정답voxel수"]
    for r in patient_rows
)

outside_bbox_reference = sum(
    r["뇌bbox외정답voxel수"]
    for r in patient_rows
)

crop_warning_patients = sum(
    r["뇌bbox외정답voxel수"] > 0
    for r in patient_rows
)


# =============================================================================
# 16. 입력 자료 SHA256 보존 검사
# =============================================================================

print("\n[9] 기존 자료 보존 검증")

integrity_rows = []

all_protected = dict(
    protected_hashes
)

all_protected.update(
    input_integrity
)

n_checks = len(
    all_protected
)

for index, (
    path, before
) in enumerate(
    all_protected.items(),
    start=1
):

    after = sha256_file(
        Path(path)
    )

    integrity_rows.append({
        "경로": path,
        "SHA256_before": before,
        "SHA256_after": after,
        "변경없음":
            before == after
    })

    if (
        index % 25 == 0
        or index == n_checks
    ):

        print(
            f"[입력 무결성 {index}/{n_checks}]",
            flush=True
        )

unchanged = all(
    r["변경없음"]
    for r in integrity_rows
)

save_csv(
    integrity_rows,
    "12_입력자료_SHA256보존검증.csv"
)

save_csv(
    access_rows,
    "13_실제자료접근기록.csv"
)

held_access = sum(
    r["환자"] in holdout
    for r in access_rows
)

outside_access = sum(
    r["환자"] not in dev
    for r in access_rows
)


# =============================================================================
# 17. 출력 자료 최종 SHA256 검사
# =============================================================================

print("\n[10] 생성 영상 최종 무결성 검증")

output_hash_checks = []

for index, row in enumerate(
    output_rows,
    start=1
):

    p = Path(
        row["경로"]
    )

    current = sha256_file(
        p
    )

    output_hash_checks.append({
        "환자": row["환자"],
        "역할": row["역할"],
        "경로": str(p),
        "SHA256_before":
            row["SHA256"],
        "SHA256_after":
            current,
        "변경없음":
            current
            == row["SHA256"]
    })

    if (
        index % 50 == 0
        or index
        == len(output_rows)
    ):

        print(
            f"[출력 무결성 "
            f"{index}/{len(output_rows)}]",
            flush=True
        )

output_integrity_ok = all(
    r["변경없음"]
    for r in output_hash_checks
)

save_csv(
    output_hash_checks,
    "14_생성자료_SHA256최종검증.csv"
)


# =============================================================================
# 18. 정답 접근 순서 검증
# =============================================================================

order_ok = True

access_df = pd.DataFrame(
    access_rows
)

if len(access_df):

    for subject, g in (
        access_df.groupby(
            "환자",
            sort=False
        )
    ):

        roles = g[
            "역할"
        ].tolist()

        expected = [
            "PATIENT_METADATA",
            "X_CONTINUOUS",
            "VOXEL_INDEX",
            "HDCTBET_BRAIN",
            "Y_VOXEL",
            "Y_FULL_REFERENCE"
        ]

        if roles != expected:

            order_ok = False


# =============================================================================
# 19. 후속 nnU-Net 학습 정책
# =============================================================================

save_json({

    "STEP": STEP,

    "primary_architecture":
        "nnUNet_v2_ResidualEncoder",

    "initial_planner_candidate":
        "nnUNetPlannerResEncM",

    "initial_GPU_memory_target_GB":
        8,

    "actual_patch_size":
        "NOT_FIXED_YET",

    "actual_batch_size":
        "NOT_FIXED_YET",

    "GPU_training_memory_test_required":
        True,

    "mixed_precision_training_test_required":
        True,

    "training_from_scratch":
        True,

    "outer_fold_fixed":
        True,

    "outer_validation_used_for_early_stopping":
        False,

    "inner_training_stopping_split_required":
        True,

    "planning_scope":
        "OUTER_TRAIN_ONLY",

    "preprocessing_fit_scope":
        "OUTER_TRAIN_ONLY",

    "additional_normalization":
        "MUST_VERIFY_NoNormalization",

    "validity_channel_interpolation":
        "NEAREST_NEIGHBOR_REQUIRED",

    "brain_mask_interpolation":
        "NEAREST_NEIGHBOR_REQUIRED",

    "label_interpolation":
        "SEGMENTATION_SAFE_REQUIRED",

    "resampling_component_preservation_check":
        True,

    "nonzero_cropping":
        "MUST_DISABLE_OR_USE_LABEL_INDEPENDENT_SAFE_DOMAIN",

    "full_reference_evaluation":
        True,

    "no_label_based_crop":
        True,

    "small_lesion_sampling":
        "TRAIN_ONLY",

    "hard_negative_sampling":
        "TRAIN_ONLY",

    "postprocessing_selection":
        "INNER_VALIDATION_ONLY",

    "clinical_time_data":
        "27_97A_REQUIRED",

    "held_patient_access":
        False,

    "whole_dataset_fingerprint_generated":
        False,

    "whole_dataset_plans_generated":
        False,

    "training_started":
        False,

    "next_step":
        "27-97A_CLINICAL_TIME_AUDIT"

}, OUT / "15_후속ResidualEncoder_학습정책.json")


# =============================================================================
# 20. 최종 기술적 필수조건
# =============================================================================

conditions = {

    "개발군71명완료":
        len(patient_rows) == 71,

    "기존개발군구성":
        completed_ids == dev,

    "처리오류0건":
        len(error_rows) == 0,

    "환자당13채널":
        len(patient_rows) == 71
        and all(
            r["채널수"] == 13
            for r in patient_rows
        ),

    "영상923개":
        len(actual_images) == 923,

    "전체정답71개":
        len(actual_labels) == 71,

    "파일구성일치":
        files_ok,

    "생성NIfTI994개":
        len(output_rows) == 994,

    "출력자료검증":
        output_ok,

    "출력SHA256변경없음":
        output_integrity_ok,

    "전체뇌voxel수재현":
        total_brain
        == 273128369,

    "전체정답voxel수재현":
        total_reference
        == 6248902,

    "뇌외정답171051voxel보존":
        outside_reference
        == 171051,

    "전체연결성분960개":
        len(component_rows) == 960,

    "크기별연결성분재현":
        size_counts == {
            "<=1mL": 860,
            "1-5mL": 50,
            ">5mL": 50
        },

    "전체병변부피재현":
        bool(
            np.isclose(
                total_volume,
                summary95[
                    "정답전체병변부피_mL"
                ],
                atol=1e-3,
                rtol=0
            )
        ),

    "정답100pct보존":
        len(patient_rows) == 71
        and all(
            r["정답보존율_pct"] == 100
            for r in patient_rows
        ),

    "정답로딩순서보존":
        bool(order_ok),

    "정답접근후X변경없음":
        len(patient_rows) == 71
        and all(
            r["정답로딩후X변경없음"]
            for r in patient_rows
        ),

    "원본자료변경없음":
        unchanged,

    "기존분할파일보존":
        sha256_file(
            SPLIT_FILE
        ) == EXPECTED_SPLIT_SHA,

    "기존Fold파일보존":
        sha256_file(
            FOLD_FILE
        ) == EXPECTED_FOLD_SHA,

    "OuterFold기록355행":
        len(split_rows) == 355,

    "보관군접근0건":
        held_access == 0,

    "허용외환자접근0건":
        outside_access == 0,

    "영상정규화426건":
        len(channel_rows) == 426,

    "CPU_GPU연산기록426건":
        len(gpu_rows) == 426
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
    "16_최종필수조건검증.csv"
)

environment_ok = bool(
    NNUNET_AVAILABLE
    and RESENC_AVAILABLE
    and NETWORK_AVAILABLE
    and NO_NORMALIZATION_AVAILABLE
    and SMOKE_TEST_OK
    and GPU_AVAILABLE
)

print("\n[11] 최종 필수조건")

for k, v in conditions.items():

    print(
        "[PASS]" if v else "[FAIL]",
        k
    )


# =============================================================================
# 21. 최종 결과 요약
# =============================================================================

gpu_count = sum(
    r["backend"] == "GPU"
    for r in gpu_rows
)

cpu_count = sum(
    r["backend"] != "GPU"
    for r in gpu_rows
)

fallback_count = sum(
    r["backend"] == "CPU_FALLBACK"
    for r in gpu_rows
)

summary = {

    "STEP": STEP,
    "VERSION": VERSION,

    "개발군수": 71,
    "보관군수": 18,

    "검사성공환자수":
        len(patient_rows),

    "검사오류환자수":
        len(error_rows),

    "전체채널수":
        N_CHANNELS,

    "원본영상채널수": 6,

    "유효성채널수": 6,

    "HDCTBET채널수": 1,

    "생성영상수":
        len(actual_images),

    "생성정답수":
        len(actual_labels),

    "생성NIfTI총수":
        len(output_rows),

    "전체뇌voxel수":
        total_brain,

    "전체정답voxel수":
        total_reference,

    "뇌외정답voxel수":
        outside_reference,

    "뇌bbox외정답voxel수":
        outside_bbox_reference,

    "뇌bbox외정답존재환자수":
        crop_warning_patients,

    "병변연결성분수":
        len(component_rows),

    "1mL이하연결성분수":
        int(
            size_counts.get(
                "<=1mL",
                0
            )
        ),

    "정답전체병변부피_mL":
        total_volume,

    "정답보존율_pct": (
        100.0
        if technical_ok
        else None
    ),

    "GPU정규화연산수":
        gpu_count,

    "CPU정규화연산수":
        cpu_count,

    "CPUfallback수":
        fallback_count,

    "GPU정규화동등성검증":
        GPU_VERIFIED,

    "nnUNet환경준비":
        environment_ok,

    "ResidualEncoder합성검증":
        SMOKE_TEST_OK,

    "실제학습Patch메모리검증":
        False,

    "기존입력보존":
        unchanged,

    "보관군접근수":
        held_access,

    "허용외환자접근수":
        outside_access,

    "HDCTBET유지":
        True,

    "CTA실제관측범위확정":
        False,

    "영상정합임상승인":
        False,

    "전체개발군정규화":
        False,

    "전체개발군Fingerprint생성":
        False,

    "전체개발군Plans생성":
        False,

    "임상정보포함":
        False,

    "재관류시간포함":
        False,

    "신규모델학습":
        False,

    "외부사전학습모델사용":
        False,

    "팀원모델통합":
        False,

    "기술적조건충족":
        technical_ok,

    "전체학습준비최종승인":
        False,

    "STEP27_97A자동실행":
        False,

    "STEP27_98자동실행":
        False,

    "총저장용량_GiB":
        sum(
            r["파일크기_bytes"]
            for r in output_rows
        ) / 1024**3,

    "총실행시간_seconds":
        time.perf_counter()
        - START,

    "종합판정": (
        "PASS_RAW_DATASET_ENVIRONMENT_READY_FOR_REVIEW"
        if technical_ok and environment_ok
        else
        "REVIEW_ENVIRONMENT_REQUIRED"
        if technical_ok
        else
        "FAIL_DATASET_VALIDATION"
    ),

    "결과폴더":
        str(OUT)
}

save_json(
    summary,
    OUT / "17_최종검증요약.json"
)

if technical_ok:

    save_json({

        "STEP": STEP,

        "status":
            "RAW_DATASET_READY",

        "environment_ready":
            environment_ok,

        "summary_SHA256":
            sha256_file(
                OUT / "17_최종검증요약.json"
            ),

        "training_allowed":
            False,

        "holdout_access_allowed":
            False,

        "next_review_required":
            True

    }, OUT / "_RAW_DATASET_READY.json")

print("\n" + "=" * 90)
print("STEP 27-97 최종 검증 결과")
print("=" * 90)

print(
    json.dumps(
        json_clean(summary),
        ensure_ascii=False,
        indent=2
    )
)

if not environment_ok:

    print(
        "\n[REVIEW] nnU-Net 또는 GPU 환경 확인 필요"
    )

    print(
        "자동 패키지 설치는 수행하지 않았습니다."
    )

    print(
        "기존 환경을 임의로 변경하지 마십시오."
    )

print("\n주의사항:")
print("27-96 Logistic Regression 결과는 유지했습니다.")
print("원본 3D 정답은 삭제하거나 crop하지 않았습니다.")
print("새로운 모델 학습은 수행하지 않았습니다.")
print("전체 개발군 기반 nnU-Net plans는 생성하지 않았습니다.")
print("실제 학습용 patch 크기는 아직 확정하지 않았습니다.")
print("27-97A 임상 및 시간 변수 검증이 필요합니다.")
print("27-98 모델 학습은 자동 실행되지 않습니다.")

require(
    technical_ok,
    "27-97 데이터 구성 기술적 검증 실패"
)
