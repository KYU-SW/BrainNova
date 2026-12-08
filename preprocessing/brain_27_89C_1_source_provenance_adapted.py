# =============================================================================
# STEP 27-89C-1.
# ORIGINAL DWI, LESION MASK AND REGISTRATION PROVENANCE AUDIT
# =============================================================================

from pathlib import Path
from datetime import datetime
from collections import Counter
import os
import re
import json
import hashlib
import zipfile
import tarfile
import traceback

import numpy as np
import pandas as pd
import nibabel as nib


# =============================================================================
# 1. 기본 설정
# =============================================================================

데이터루트 = Path(os.environ.get("BRAIN_27_89C1_DATA_ROOT", r"D:\Brain(Dataset)\Brain"))

작업폴더 = Path(
    r"C:\Users\konyang\Documents\ChatGPT\3-2 융합설계 (Brain)"
)

기준폴더 = 데이터루트 / (
    r"ISLES24_outputs_v7\atlas_batch\20261105_231601"
)

작업폴더 = Path(os.environ.get("BRAIN_27_89C1_WORK_ROOT", str(작업폴더)))
기준폴더 = Path(os.environ.get("BRAIN_27_89C1_AUDIT_ROOT", str(기준폴더)))
이전C기본폴더 = 기준폴더 / "27_89C_anatomical_registration_audit_20261130_014116_501829"

분할파일 = 기준폴더 / (
    r"27_25_exploratory_baseline_20261115_042915_671523"
    r"\27_25_patient_split.csv"
)

영상목록파일 = 기준폴더 / "27_89_ctp_audit_manifest.csv"

저장폴더 = 기준폴더 / (
    f"27_89C_1_source_provenance_audit_"
    f"{datetime.now():%Y%m%d_%H%M%S_%f}"
)

# 기본 탐색 범위
# 다른 데이터 저장 위치가 있다면 이 목록에 추가할 수 있습니다.

탐색루트 = [
    데이터루트,
    작업폴더,
]

# 압축파일 내부 파일명만 검사합니다.
압축파일목록검사 = True

# 파일 내용을 읽는 것은 코드 및 문서 파일에 한정합니다.
# 이미지 후보는 NIfTI 헤더만 검사합니다.

최대텍스트파일크기 = 20 * 1024 * 1024

AFFINE_ATOL = 1e-4

제외폴더 = {
    ".git",
    ".codex",
    ".agents",
    ".aws",
    "__pycache__",
    "node_modules",
    ".next",
    ".cache",
    "site-packages",
    ".ipynb_checkpoints",
    ".pytest_cache",
    ".mypy_cache",
}

변환파일확장자 = (
    ".tfm",
    ".mat",
    ".h5",
    ".hdf5",
    ".lta",
    ".xfm",
    ".trf",
    ".trans",
    ".aff",
    ".nrrd",
    ".mha",
    ".mhd",
)

변환관련토큰 = {
    "transform",
    "transformation",
    "affine",
    "warp",
    "deformation",
    "displacement",
    "inverse",
    "rigid",
    "reg",
    "registration",
    "cpp",
    "flow",
    "fwd",
    "inv",
}

코드확장자 = {
    ".py",
    ".ipynb",
    ".sh",
    ".bat",
    ".ps1",
    ".cmd",
    ".m",
    ".r",
    ".yaml",
    ".yml",
    ".toml",
}

설명파일키워드 = (
    "readme",
    "dataset_description",
    "data_description",
    "documentation",
    "protocol",
    "metadata",
    "license",
    "changes",
    "preprocessing",
    "registration",
    "manifest",
)

검색패턴 = {
    "NiftyReg_reg_aladin": r"\breg_aladin\b",
    "NiftyReg_reg_f3d": r"\breg_f3d\b",
    "NiftyReg_reg_resample": r"\breg_resample\b",
    "NiftyReg_reg_transform": r"\breg_transform\b",
    "NiftyReg": r"\bniftyreg\b",
    "ANTs": r"\b(?:antsRegistration|antsApplyTransforms|ants\.registration|ants\.apply_transforms)\b",
    "SimpleITK": r"\b(?:SimpleITK|ResampleImageFilter|ReadTransform|WriteTransform)\b",
    "Nibabel_resampling": r"\b(?:resample_from_to|resample_to_output)\b",
    "Scipy_affine": r"\baffine_transform\b",
    "NearestNeighbor": r"nearest.?neighbor|sitkNearestNeighbor|order\s*=\s*0",
    "Linear_interpolation": r"sitkLinear|order\s*=\s*1|trilinear",
    "Cubic_interpolation": r"sitkBSpline|order\s*=\s*3|cubic",
    "Float16": r"\bfloat16\b|\bhalf\s*\(",
    "Float32": r"\bfloat32\b",
    "Special_65504": r"\b65504\b",
    "Padding_value": r"\b(?:padding|cval|pad_value|default_pixel_value)\b",
    "NaN_Inf_processing": r"\b(?:nan_to_num|isfinite|isinf|isnan)\b",
    "Source_DWI": r"(?:native|original|raw|source).{0,80}dwi|dwi.{0,80}(?:native|original|raw|source)",
    "Source_lesion": r"(?:native|original|raw|source).{0,80}(?:lesion|infarct|mask)",
    "NCCT_space": r"space[-_]ncct",
    "Perfusion_generation": r"\b(?:deconvolution|perfusion|Tmax|CBF|CBV|MTT)\b",
}

컴파일패턴 = {
    이름: re.compile(
        패턴,
        flags=re.IGNORECASE
    )
    for 이름, 패턴 in 검색패턴.items()
}

print("=" * 90)
print("STEP 27-89C-1. SOURCE DATA AND REGISTRATION PROVENANCE")
print("=" * 90)


# =============================================================================
# 2. 공통 함수
# =============================================================================

def CSV읽기(경로):

    return pd.read_csv(
        경로,
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False
    )


def CSV저장(자료, 파일명, columns=None):

    if isinstance(자료, pd.DataFrame):

        DF = 자료

    else:

        DF = pd.DataFrame(
            자료,
            columns=columns
        )

    DF.to_csv(
        저장폴더 / 파일명,
        encoding="utf-8-sig",
        index=False
    )


def JSON저장(자료, 파일명):

    with (저장폴더 / 파일명).open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            자료,
            f,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        )


def SHA256(경로):

    h = hashlib.sha256()

    with Path(경로).open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):

            h.update(block)

    return h.hexdigest()


def 환자ID탐색(문자열):

    return set(
        re.findall(
            r"sub-stroke\d+(?!\d)",
            str(문자열).lower()
        )
    )


def NIfTI파일여부(이름):

    return str(이름).lower().endswith(
        (".nii", ".nii.gz")
    )


def 파일명기본값(이름):

    이름 = str(이름).replace(
        "\\", "/"
    ).split("/")[-1]

    return re.sub(
        r"\.nii(\.gz)?$",
        "",
        이름,
        flags=re.IGNORECASE
    )


def 토큰추출(이름):

    return set(
        re.split(
            r"[^a-z0-9]+",
            파일명기본값(이름).lower()
        )
    )


def 상대경로가능여부(경로, 기준):

    try:

        Path(경로).resolve().relative_to(
            Path(기준).resolve()
        )

        return True

    except (ValueError, OSError):

        return False


def 공간단위변환계수(단위):

    return {
        "mm": 1.0,
        "meter": 1000.0,
        "micron": 0.001,
    }.get(단위)


# =============================================================================
# 3. 개발군 및 보관군 검증
# =============================================================================

for 경로 in (분할파일, 영상목록파일):
    if not 경로.is_file():
        raise FileNotFoundError(f"필수 입력표를 찾지 못했습니다. {경로}")

분할표 = CSV읽기(분할파일)

필수분할열 = {
    "subject",
    "split",
}

if not 필수분할열 <= set(분할표.columns):

    raise ValueError(
        "분할 파일 필수 컬럼 누락"
    )

if 분할표["subject"].duplicated().any():

    raise ValueError(
        "분할표 환자 ID 중복"
    )

개발군 = set(
    분할표.loc[
        분할표["split"] == "개발자료",
        "subject"
    ]
)

보관군 = set(
    분할표.loc[
        분할표["split"] == "보관평가자료",
        "subject"
    ]
)

if len(개발군) != 71:

    raise ValueError(
        "개발군 71명 불일치"
    )

if len(보관군) != 18:

    raise ValueError(
        "보관군 18명 불일치"
    )

if 개발군 & 보관군:

    raise ValueError(
        "개발군과 보관군 중복"
    )

영상목록 = CSV읽기(영상목록파일)
if "subject" not in 영상목록.columns:
    raise ValueError(f"영상 목록에 subject 열이 필요합니다. {영상목록파일}")

if 영상목록["subject"].duplicated().any():

    raise ValueError(
        "영상 목록 환자 ID 중복"
    )

if set(영상목록["subject"]) != 개발군:

    raise ValueError(
        "영상 목록과 개발군 불일치"
    )

영상목록 = 영상목록.set_index("subject")

print(f"개발군: {len(개발군)}명")
print(f"보관군: {len(보관군)}명")
print("개발군-보관군 중복: 0명")


# =============================================================================
# 4. 기존 STEP 27-89C 결과 연결
# =============================================================================

# 확인된 27-89C 실행을 우선 사용하고, 이동된 경우 같은 개발군의 완료 결과를 찾습니다.
필수역할 = {"CT", "정합DWI", "정합병변"}
다른결과 = sorted(기준폴더.glob("27_89C_anatomical_registration_audit_*"), reverse=True)
검토후보 = dict.fromkeys([이전C기본폴더, *다른결과])
연결오류 = []
for 폴더 in 검토후보:
    요약파일 = 폴더 / "19_최종검증요약.json"
    경로파일 = 폴더 / "01_환자별_영상경로검증.csv"
    try:
        if not 요약파일.is_file() or not 경로파일.is_file():
            raise FileNotFoundError("완료 요약 또는 영상 경로표가 없습니다.")
        with 요약파일.open(encoding="utf-8-sig") as f:
            요약 = json.load(f)
        if not (
            요약.get("개발군수") == len(개발군)
            and 요약.get("보관군수") == len(보관군)
            and 요약.get("기본검사성공환자수") == len(개발군)
            and 요약.get("치명적오류환자수") == 0
        ):
            raise ValueError("27-89C 개발군 또는 완료 상태가 일치하지 않습니다.")
        표 = CSV읽기(경로파일)
        if not {"환자", *필수역할} <= set(표.columns):
            raise ValueError("환자·CT·정합DWI·정합병변 열이 필요합니다.")
        if 표["환자"].duplicated().any() or set(표["환자"]) != 개발군:
            raise ValueError("환자 목록이 현재 개발군과 다릅니다.")
        for 행 in 표.to_dict("records"):
            환자 = 행["환자"]
            for 역할 in sorted(필수역할):
                경로 = Path(행[역할])
                if 환자ID탐색(경로) != {환자} or not 경로.is_file():
                    raise FileNotFoundError(f"{환자} | {역할} | {경로}")
    except (OSError, ValueError, pd.errors.ParserError) as 오류:
        연결오류.append(f"{폴더.name} | {오류}")
        continue
    이전C폴더, 이전C경로파일, 이전C경로표 = 폴더, 경로파일, 표
    break
else:
    raise FileNotFoundError("연결 가능한 27-89C 결과가 없습니다.\n" + "\n".join(연결오류))

이전C경로표 = 이전C경로표.set_index(
    "환자"
)

print(
    "\n사용할 STEP 27-89C 결과:",
    이전C폴더
)


# =============================================================================
# 5. 기존 정합 영상 경로 등록
# =============================================================================

기존정합경로 = {}

for 환자 in sorted(개발군):

    row = 이전C경로표.loc[환자]

    경로목록 = {
        "정합DWI": row.get(
            "정합DWI", ""
        ),
        "정합병변": row.get(
            "정합병변", ""
        ),
        "정합CTP": row.get(
            "정합CTP", ""
        ),
        "CT": row.get(
            "CT", ""
        ),
        "CTA": row.get(
            "CTA", ""
        ),
        "동맥Atlas": row.get(
            "동맥Atlas", ""
        ),
        "BrainnetomeAtlas": row.get(
            "BrainnetomeAtlas", ""
        ),
    }

    for 역할, 경로 in 경로목록.items():

        if not str(경로).strip():

            continue

        경로 = Path(경로).resolve()

        if 환자ID탐색(경로) != {환자}:

            raise ValueError(
                f"기존 정합 영상 환자 ID 불일치: {경로}"
            )

        기존정합경로[
            str(경로).lower()
        ] = {
            "환자": 환자,
            "역할": 역할,
        }


# =============================================================================
# 6. 영상 및 정합 변환 후보 분류 함수
# =============================================================================

def 영상종류판별(경로):

    이름 = 파일명기본값(
        경로
    ).lower()

    tokens = 토큰추출(
        이름
    )

    # 변환 필드는 일반 영상보다 먼저 구분합니다.

    if tokens & 변환관련토큰:

        if tokens & {
            "warp",
            "deformation",
            "displacement",
            "cpp",
            "flow",
            "transform",
            "transformation",
        }:

            return "정합변환필드후보"

    # 모델 예측 마스크를 실제 병변 정답 후보와 구분합니다.

    if tokens & {
        "pred",
        "prediction",
        "prob",
        "probability",
        "logit",
        "logits",
        "candidate",
        "heatmap",
    }:

        return "모델출력후보"

    병변키워드 = bool(
        tokens & {
            "lesion",
            "infarct",
            "infarction",
            "lesions",
            "infarcts",
            "lesionmask",
            "infarctmask",
        }
    )

    마스크키워드 = bool(
        tokens & {
            "mask",
            "msk",
            "seg",
            "segmentation",
            "label",
            "labels",
            "gt",
            "groundtruth",
        }
    )

    if 병변키워드:

        return "병변마스크후보"

    if (
        tokens & {"dwi", "adc"}
        and 마스크키워드
    ):

        return "MRI마스크_종류검토필요"

    if "adc" in tokens:

        return "ADC후보"

    if (
        "dwi" in tokens
        or "diffusion" in tokens
        or "tracew" in tokens
        or "trace" in tokens
    ):

        return "DWI영상후보"

    if tokens & {
        "flair",
        "t1",
        "t1w",
        "t2",
        "t2w",
        "b0",
        "b1000",
    }:

        return "기타MRI후보"

    if 마스크키워드:

        return "일반마스크_종류검토필요"

    return None


def 출처분류(경로):

    경로문자열 = str(
        경로
    ).replace("\\", "/").lower()

    tokens = set(
        re.split(
            r"[^a-z0-9]+",
            경로문자열
        )
    )

    if (
        "space-ncct" in 경로문자열
        or "space_ncct" in 경로문자열
        or "space-ct" in 경로문자열
        or "space_ct" in 경로문자열
    ):

        return "CT공간정합표기"

    if tokens & {
        "registered",
        "warped",
        "resampled",
        "aligned",
        "reslice",
    }:

        return "정합또는리샘플링표기"

    if (
        "/derivatives/" in 경로문자열
    ):

        return "derivatives_출처확인필요"

    if (
        "/raw_data/" in 경로문자열
        or "/rawdata/" in 경로문자열
        or tokens & {
            "native",
            "original",
            "source",
            "unregistered",
        }
    ):

        return "원본가능경로_미확정"

    if (
        "outputs" in 경로문자열
        or "atlas_batch" in 경로문자열
    ):

        return "연구산출물_출처확인필요"

    return "출처미확정"


def 변환후보판별(경로):

    이름 = Path(경로).name.lower()

    tokens = 토큰추출(이름)

    if 이름.endswith(
        변환파일확장자
    ):

        return True

    if NIfTI파일여부(이름):

        return bool(
            tokens & {
                "warp",
                "deformation",
                "displacement",
                "cpp",
                "flow",
                "transform",
            }
        )

    if 이름.endswith(
        (".txt", ".json", ".csv", ".npy", ".npz")
    ):

        return bool(
            tokens & 변환관련토큰
        )

    return False


def 코드기록후보판별(경로):

    경로 = Path(경로)

    이름 = 경로.name.lower()

    if 경로.suffix.lower() in 코드확장자:

        return True

    if 경로.suffix.lower() == ".log":

        return True

    if 경로.suffix.lower() in {
        ".txt",
        ".md",
        ".json",
    }:

        return any(
            k in 이름
            for k in (
                "registration",
                "preprocess",
                "transform",
                "command",
                "execution",
                "pipeline",
                "history",
                "provenance",
                "niftyreg",
                "handoff",
                "brain_chat",
            )
        )

    return False


# =============================================================================
# 7. 전체 탐색 준비
# =============================================================================

영상후보결과 = []
변환후보결과 = []
코드후보결과 = []
문서후보결과 = []
압축파일후보 = []
DICOM후보폴더 = set()
오류결과 = []

탐색파일수 = 0
탐색폴더수 = 0
개발군외영상건너뜀수 = 0

탐색경로기록 = set()
유효탐색루트 = []

for 루트 in 탐색루트:

    루트 = Path(루트).resolve()

    if not 루트.is_dir():

        print(
            "탐색 경로 미존재:",
            루트
        )

        오류결과.append({
            "단계": "탐색루트",
            "경로": str(루트),
            "오류내용": "디렉터리 미존재",
        })

        continue

    if not any(
        상대경로가능여부(
            루트,
            기존루트
        )
        for 기존루트 in 유효탐색루트
    ):

        유효탐색루트.append(루트)

if not 유효탐색루트:
    raise FileNotFoundError("유효한 탐색 루트가 없습니다.")

저장폴더.mkdir(exist_ok=False)
print(f"결과 저장 위치: {저장폴더}", flush=True)


def 탐색오류기록(e):

    오류결과.append({
        "단계": "폴더탐색",
        "경로": str(
            getattr(e, "filename", "")
        ),
        "오류내용": str(e),
    })


def 폴더제외여부(폴더):

    이름 = 폴더.name.lower()

    if 이름 in 제외폴더:

        return True

    if 이름.startswith(
        (".venv", "venv", "conda_env")
    ):

        return True

    if 상대경로가능여부(
        폴더,
        저장폴더
    ):

        return True

    # 개발군 외 환자의 독립 폴더는 열지 않습니다.

    IDs = 환자ID탐색(폴더)

    if IDs and not IDs <= 개발군:

        return True

    if 폴더.is_symlink():

        return True

    return False


# =============================================================================
# 8. 전체 데이터 및 프로젝트 폴더 탐색
# =============================================================================

print("\n" + "=" * 90)
print("SEARCHING DATA AND PROJECT DIRECTORIES")
print("=" * 90)

for 루트 in 유효탐색루트:

    print(
        "\n탐색 시작:",
        루트,
        flush=True
    )

    for 현재폴더, 하위폴더, 파일목록 in os.walk(
        루트,
        topdown=True,
        followlinks=False,
        onerror=탐색오류기록
    ):

        현재폴더 = Path(현재폴더)

        if 폴더제외여부(
            현재폴더
        ):

            하위폴더[:] = []
            continue

        하위폴더[:] = sorted([
            이름
            for 이름 in 하위폴더
            if not 폴더제외여부(
                현재폴더 / 이름
            )
        ])

        탐색폴더수 += 1

        for 파일명 in sorted(파일목록):

            경로 = 현재폴더 / 파일명

            탐색파일수 += 1

            try:

                if 경로.is_symlink():

                    continue

                절대경로 = 경로.resolve()

                경로키 = str(
                    절대경로
                ).lower()

                if 경로키 in 탐색경로기록:

                    continue

                탐색경로기록.add(경로키)

                발견ID = 환자ID탐색(
                    절대경로
                )

                # 보관군 또는 개발군 외 환자 전용 파일은
                # 열거나 내용을 분석하지 않습니다.

                if 발견ID and not 발견ID <= 개발군:

                    개발군외영상건너뜀수 += 1
                    continue

                환자 = (
                    next(iter(발견ID))
                    if len(발견ID) == 1
                    else ""
                )

                파일명소문자 = 파일명.lower()

                파일정보 = 경로.stat()

                기본정보 = {
                    "환자": 환자,
                    "경로": str(절대경로),
                    "파일명": 파일명,
                    "파일크기_bytes": (
                        파일정보.st_size
                    ),
                    "출처분류": 출처분류(
                        절대경로
                    ),
                }

                # -------------------------------------------------------------
                # A. NIfTI 영상 후보
                # -------------------------------------------------------------

                if (
                    NIfTI파일여부(파일명)
                    and 환자 in 개발군
                ):

                    종류 = 영상종류판별(
                        파일명
                    )

                    if 종류 is not None:

                        기존정보 = (
                            기존정합경로.get(
                                경로키
                            )
                        )

                        영상후보결과.append({
                            **기본정보,
                            "영상종류": 종류,
                            "기존정합영상과동일경로": (
                                기존정보 is not None
                            ),
                            "기존정합역할": (
                                기존정보["역할"]
                                if 기존정보
                                else ""
                            ),
                            "원본확정": False,
                        })

                # -------------------------------------------------------------
                # B. 정합 변환 기록 후보
                # -------------------------------------------------------------

                if 변환후보판별(
                    절대경로
                ):

                    변환후보결과.append({
                        **기본정보,
                        "환자연결확정": (
                            환자 in 개발군
                        ),
                        "변환방향확정": False,
                        "실제사용변환확정": False,
                    })

                # -------------------------------------------------------------
                # C. DICOM 후보 폴더
                # -------------------------------------------------------------

                if (
                    환자 in 개발군
                    and 파일명소문자.endswith(
                        (".dcm", ".dicom", ".ima")
                    )
                ):

                    DICOM후보폴더.add((
                        환자,
                        str(현재폴더)
                    ))

                # -------------------------------------------------------------
                # D. 전처리 코드 및 실행 기록
                # -------------------------------------------------------------

                if 코드기록후보판별(
                    절대경로
                ):

                    코드후보결과.append(
                        기본정보.copy()
                    )

                # -------------------------------------------------------------
                # E. 데이터셋 설명 및 메타데이터
                # -------------------------------------------------------------

                if (
                    any(
                        k in 파일명소문자
                        for k in 설명파일키워드
                    )
                    and 경로.suffix.lower() in {
                        ".txt",
                        ".md",
                        ".json",
                        ".csv",
                        ".tsv",
                        ".pdf",
                        ".docx",
                        ".yaml",
                        ".yml",
                    }
                ):

                    문서후보결과.append({
                        **기본정보,
                        "공식자료여부": "미확정",
                        "내용검토": "별도확인필요",
                    })

                # -------------------------------------------------------------
                # F. 압축파일 후보
                # -------------------------------------------------------------

                if 파일명소문자.endswith((
                    ".zip",
                    ".tar",
                    ".tar.gz",
                    ".tgz",
                    ".tar.bz2",
                    ".tar.xz",
                    ".7z",
                    ".rar",
                )):

                    압축파일후보.append(
                        기본정보.copy()
                    )

            except Exception as e:

                오류결과.append({
                    "단계": "파일탐색",
                    "경로": str(경로),
                    "오류내용": str(e),
                })

            if 탐색파일수 % 10000 == 0:

                print(
                    f"  탐색 파일: {탐색파일수:,}개 | "
                    f"영상 후보: {len(영상후보결과):,}개 | "
                    f"변환 후보: {len(변환후보결과):,}개",
                    flush=True
                )

print("\n전체 파일명 탐색 완료")

print(
    "탐색 파일 수:",
    f"{탐색파일수:,}"
)

print(
    "영상 후보 수:",
    len(영상후보결과)
)

print(
    "변환 파일 후보 수:",
    len(변환후보결과)
)


# =============================================================================
# 9. 탐색 결과 저장
# =============================================================================

CSV저장(
    영상후보결과,
    "01_DWI_병변_MRI_전체후보.csv"
)

CSV저장(
    변환후보결과,
    "02_정합변환_파일후보.csv"
)

CSV저장(
    코드후보결과,
    "03_전처리코드_실행기록후보.csv"
)

CSV저장(
    문서후보결과,
    "04_데이터셋설명_메타데이터후보.csv"
)

CSV저장(
    압축파일후보,
    "05_압축파일_후보.csv"
)

CSV저장(
    [
        {
            "환자": 환자,
            "DICOM후보폴더": 폴더,
            "영상종류확정": False,
        }
        for 환자, 폴더 in sorted(
            DICOM후보폴더
        )
    ],
    "06_DICOM_후보폴더.csv",
    columns=[
        "환자",
        "DICOM후보폴더",
        "영상종류확정",
    ]
)


# =============================================================================
# 10. 압축파일 내부 파일명 검사
# =============================================================================

압축내부후보 = []
압축검사결과 = []

if 압축파일목록검사:

    print("\n[압축파일 내부 목록 검사]")

    for 행 in 압축파일후보:

        경로 = Path(
            행["경로"]
        )

        이름 = 경로.name.lower()

        검사파일수 = 0
        발견후보수 = 0

        def 내부파일검사(
            내부경로,
            크기
        ):

            global 검사파일수
            global 발견후보수

            검사파일수 += 1

            발견ID = 환자ID탐색(
                str(경로) + "/" + 내부경로
            )

            if (
                len(발견ID) != 1
                or not 발견ID <= 개발군
            ):

                return

            환자 = next(iter(발견ID))

            종류 = 영상종류판별(
                내부경로
            )

            변환후보 = 변환후보판별(
                내부경로
            )

            if not (
                (
                    NIfTI파일여부(내부경로)
                    and 종류 is not None
                )
                or 변환후보
            ):

                return

            압축내부후보.append({
                "환자": 환자,
                "압축파일": str(경로),
                "내부경로": 내부경로,
                "파일크기_bytes": 크기,
                "영상종류": (
                    종류
                    if 종류 is not None
                    else "정합변환후보"
                ),
                "출처분류": 출처분류(
                    내부경로
                ),
                "압축해제": False,
                "원본확정": False,
            })

            발견후보수 += 1

        try:

            if 이름.endswith(".zip"):

                with zipfile.ZipFile(
                    경로,
                    "r"
                ) as z:

                    for info in z.infolist():

                        if info.is_dir():

                            continue

                        내부파일검사(
                            info.filename,
                            info.file_size
                        )

                상태 = "ZIP_목록검사완료"

            elif 이름.endswith((
                ".tar",
                ".tar.gz",
                ".tgz",
                ".tar.bz2",
                ".tar.xz",
            )):

                # 파일을 실제 추출하지 않고
                # 내부 항목의 메타데이터만 조사합니다.

                with tarfile.open(
                    경로,
                    mode="r:*"
                ) as tar:

                    for member in tar:

                        if not member.isfile():

                            continue

                        내부파일검사(
                            member.name,
                            member.size
                        )

                상태 = "TAR_목록검사완료"

            else:

                상태 = "지원하지않는압축형식_수동확인"

            압축검사결과.append({
                "압축파일": str(경로),
                "검사상태": 상태,
                "내부파일검사수": 검사파일수,
                "개발군관련후보수": 발견후보수,
            })

            print(
                f"  {경로.name} | "
                f"후보={발견후보수} | "
                f"{상태}",
                flush=True
            )

        except Exception as e:

            압축검사결과.append({
                "압축파일": str(경로),
                "검사상태": "ERROR",
                "오류내용": str(e),
            })

            오류결과.append({
                "단계": "압축파일목록검사",
                "경로": str(경로),
                "오류내용": str(e),
            })

CSV저장(
    압축내부후보,
    "07_압축파일내부_원본영상변환후보.csv",
    columns=[
        "환자",
        "압축파일",
        "내부경로",
        "파일크기_bytes",
        "영상종류",
        "출처분류",
        "압축해제",
        "원본확정",
    ]
)

CSV저장(
    압축검사결과,
    "08_압축파일_검사결과.csv"
)


# =============================================================================
# 11. 기존 정합 영상 헤더 확보
# =============================================================================

기준영상헤더 = {}
헤더캐시 = {}

실제영상헤더검사환자 = set()


def 헤더읽기(경로, 환자):

    경로 = Path(경로).resolve()

    if 환자 not in 개발군:

        raise ValueError(
            "개발군 외 영상 접근 차단"
        )

    if 환자ID탐색(경로) != {환자}:

        raise ValueError(
            f"영상 환자 ID 불일치: {경로}"
        )

    키 = str(경로).lower()

    if 키 in 헤더캐시:

        return 헤더캐시[키]

    영상 = nib.load(
        str(경로),
        mmap=True
    )

    affine = 영상.affine

    if not np.isfinite(
        affine
    ).all():

        raise ValueError(
            "Affine 비유한값 존재"
        )

    determinant = float(
        np.linalg.det(
            affine[:3, :3]
        )
    )

    if abs(determinant) < 1e-8:

        raise ValueError(
            "Affine 역행렬 계산 불가"
        )

    qform, qcode = 영상.get_qform(
        coded=True
    )

    sform, scode = 영상.get_sform(
        coded=True
    )

    q_s일치 = None

    if qcode > 0 and scode > 0:

        q_s일치 = bool(
            np.allclose(
                qform,
                sform,
                atol=1e-3,
                rtol=0
            )
        )

    공간단위, 시간단위 = (
        영상.header.get_xyzt_units()
    )

    계수 = 공간단위변환계수(
        공간단위
    )

    voxel_ml = (
        abs(determinant)
        * 계수 ** 3
        / 1000.0
        if 계수 is not None
        else None
    )

    결과 = {
        "shape": tuple(
            int(x)
            for x in 영상.shape
        ),
        "차원수": len(영상.shape),
        "affine": affine.copy(),
        "orientation": "".join(
            nib.aff2axcodes(affine)
        ),
        "spacing": tuple(
            float(x)
            for x in 영상.header.get_zooms()
        ),
        "공간단위": 공간단위,
        "시간단위": 시간단위,
        "voxel부피_mL": voxel_ml,
        "저장자료형": str(
            영상.get_data_dtype()
        ),
        "qform_code": int(qcode),
        "sform_code": int(scode),
        "qform_sform일치": q_s일치,
        "description": str(
            영상.header["descrip"].item()
        ),
        "intent": str(
            영상.header.get_intent()
        ),
    }

    헤더캐시[키] = 결과

    실제영상헤더검사환자.add(환자)

    return 결과


def 헤더격자일치(A, B):

    if A is None or B is None:

        return None

    return bool(
        A["shape"][:3] == B["shape"][:3]
        and np.allclose(
            A["affine"],
            B["affine"],
            atol=AFFINE_ATOL,
            rtol=0
        )
    )


for 환자 in sorted(개발군):

    row = 이전C경로표.loc[환자]

    for 역할 in [
        "CT",
        "정합DWI",
        "정합병변",
    ]:

        경로 = row.get(
            역할,
            ""
        )

        if not str(경로).strip():

            continue

        try:

            기준영상헤더[
                (환자, 역할)
            ] = 헤더읽기(
                경로,
                환자
            )

        except Exception as e:

            오류결과.append({
                "단계": "기존기준영상헤더",
                "환자": 환자,
                "경로": 경로,
                "오류내용": str(e),
            })


# =============================================================================
# 12. 원본 후보 NIfTI 헤더 검증
# =============================================================================

print("\n" + "=" * 90)
print("NIFTI SOURCE CANDIDATE HEADER AUDIT")
print("=" * 90)

헤더검사결과 = []

주요영상종류 = {
    "DWI영상후보",
    "병변마스크후보",
    "ADC후보",
    "기타MRI후보",
    "MRI마스크_종류검토필요",
    "일반마스크_종류검토필요",
}

for 순번, 행 in enumerate(
    영상후보결과,
    start=1
):

    if 행["영상종류"] not in 주요영상종류:

        continue

    환자 = 행["환자"]

    경로 = 행["경로"]

    try:

        정보 = 헤더읽기(
            경로,
            환자
        )

        CT헤더 = 기준영상헤더.get(
            (환자, "CT")
        )

        정합DWI헤더 = 기준영상헤더.get(
            (환자, "정합DWI")
        )

        정합병변헤더 = 기준영상헤더.get(
            (환자, "정합병변")
        )

        CT격자일치 = 헤더격자일치(
            정보,
            CT헤더
        )

        정합DWI격자일치 = 헤더격자일치(
            정보,
            정합DWI헤더
        )

        정합병변격자일치 = 헤더격자일치(
            정보,
            정합병변헤더
        )

        출처 = 행["출처분류"]

        if 행["기존정합영상과동일경로"]:

            판정 = "기존정합영상"

        elif 출처 in {
            "CT공간정합표기",
            "정합또는리샘플링표기",
        }:

            판정 = "정합영상후보"

        elif CT격자일치 is True:

            판정 = "CT동일격자_원본판정불가"

        elif (
            출처 == "원본가능경로_미확정"
            and 정보["차원수"] in {3, 4}
            and CT격자일치 is False
        ):

            판정 = "원본가능성높은후보_미확정"

        else:

            판정 = "출처수동검토필요"

        헤더검사결과.append({
            **행,
            "헤더검사성공": True,
            "shape": str(정보["shape"]),
            "차원수": 정보["차원수"],
            "orientation": 정보["orientation"],
            "spacing": str(정보["spacing"]),
            "공간단위": 정보["공간단위"],
            "시간단위": 정보["시간단위"],
            "voxel부피_mL": 정보["voxel부피_mL"],
            "저장자료형": 정보["저장자료형"],
            "qform_code": 정보["qform_code"],
            "sform_code": 정보["sform_code"],
            "qform_sform일치": (
                정보["qform_sform일치"]
            ),
            "CT격자일치": CT격자일치,
            "정합DWI격자일치": 정합DWI격자일치,
            "정합병변격자일치": 정합병변격자일치,
            "description": 정보["description"],
            "intent": 정보["intent"],
            "affine": json.dumps(
                정보["affine"].tolist()
            ),
            "후보판정": 판정,
            "원본최종확정": False,
        })

    except Exception as e:

        오류결과.append({
            "단계": "영상후보헤더검사",
            "환자": 환자,
            "경로": 경로,
            "오류내용": str(e),
        })

        헤더검사결과.append({
            **행,
            "헤더검사성공": False,
            "후보판정": "헤더검사실패",
            "원본최종확정": False,
            "오류내용": str(e),
        })

    if 순번 % 100 == 0:

        print(
            f"  헤더 검사 진행: "
            f"{순번}/{len(영상후보결과)}",
            flush=True
        )

CSV저장(
    헤더검사결과,
    "09_영상후보_NIfTI헤더검증.csv"
)


# =============================================================================
# 13. 기존 정합 영상과 동일 파일 여부 추가 확인
# =============================================================================

# 기존 정합 영상과 파일 크기가 동일한 후보에 한해
# SHA256을 계산하여 단순 복사본인지 확인합니다.
#
# 압축 방식이 다르면 영상 내용이 동일하더라도
# 파일 SHA256은 달라질 수 있습니다.

동일파일결과 = []
해시캐시 = {}


def 캐시SHA256(경로):

    키 = str(
        Path(경로).resolve()
    ).lower()

    if 키 not in 해시캐시:

        해시캐시[키] = SHA256(
            경로
        )

    return 해시캐시[키]


for 행 in 헤더검사결과:

    if not 행.get(
        "헤더검사성공",
        False
    ):

        continue

    종류 = 행["영상종류"]

    if 종류 == "DWI영상후보":

        비교역할 = "정합DWI"

    elif 종류 == "병변마스크후보":

        비교역할 = "정합병변"

    else:

        continue

    환자 = 행["환자"]

    비교경로 = 이전C경로표.loc[
        환자
    ].get(
        비교역할,
        ""
    )

    if not str(비교경로).strip():

        continue

    후보경로 = Path(
        행["경로"]
    ).resolve()

    비교경로 = Path(
        비교경로
    ).resolve()

    if not 비교경로.is_file():

        continue

    동일경로 = (
        후보경로 == 비교경로
    )

    동일해시 = None

    try:
        동일크기 = 후보경로.stat().st_size == 비교경로.stat().st_size

        if 동일경로:

            동일해시 = True

        elif 동일크기:

            동일해시 = (
                캐시SHA256(후보경로)
                ==
                캐시SHA256(비교경로)
            )

        동일파일결과.append({
            "환자": 환자,
            "영상종류": 종류,
            "후보경로": str(후보경로),
            "기존정합경로": str(비교경로),
            "동일경로": 동일경로,
            "동일파일크기": 동일크기,
            "SHA256동일": 동일해시,
            "정합파일복사본확인": (
                동일경로
                or 동일해시 is True
            ),
        })

    except Exception as e:

        오류결과.append({
            "단계": "정합파일복사본검사",
            "환자": 환자,
            "경로": str(후보경로),
            "오류내용": str(e),
        })

CSV저장(
    동일파일결과,
    "10_기존정합영상_동일파일검증.csv"
)

정합복사본경로 = {
    str(
        Path(r["후보경로"]).resolve()
    ).lower()
    for r in 동일파일결과
    if r["정합파일복사본확인"]
}


# =============================================================================
# 14. 기존 전처리 코드 및 실행 기록 조사
# =============================================================================

print("\n" + "=" * 90)
print("REGISTRATION AND PREPROCESSING CODE SEARCH")
print("=" * 90)

코드검색결과 = []
코드검사상태 = []


def 텍스트읽기(경로):

    경로 = Path(경로)

    if 경로.stat().st_size > 최대텍스트파일크기:

        return None, "파일크기제한초과"

    if 경로.suffix.lower() == ".ipynb":

        with 경로.open(
            encoding="utf-8-sig"
        ) as f:

            notebook = json.load(f)

        # Notebook 출력값은 읽어 분석하지 않습니다.
        # 코드 셀과 Markdown 셀의 source만 검사합니다.

        blocks = []

        for i, cell in enumerate(
            notebook.get("cells", [])
        ):

            source = cell.get(
                "source",
                ""
            )

            if isinstance(
                source,
                list
            ):

                source = "".join(source)

            blocks.append(
                f"\n# CELL {i}\n{source}"
            )

        return (
            "\n".join(blocks),
            "Notebook_source"
        )

    for encoding in (
        "utf-8-sig",
        "cp949",
        "utf-16",
    ):

        try:

            return (
                경로.read_text(
                    encoding=encoding
                ),
                encoding
            )

        except UnicodeError:

            continue

    return None, "텍스트인코딩확인불가"


for 순번, 행 in enumerate(
    코드후보결과,
    start=1
):

    경로 = Path(
        행["경로"]
    )

    try:

        # 현재 보완 단계의 코드와 결과를
        # 기존 정합 이력으로 오인하지 않도록 표시합니다.

        최근검증코드 = bool(
            re.search(
                r"27[_-]89(?:[A-Da-d])?",
                str(경로)
            )
        )

        내용, 읽기상태 = 텍스트읽기(
            경로
        )

        if 내용 is None:

            코드검사상태.append({
                "경로": str(경로),
                "읽기상태": 읽기상태,
                "발견패턴수": 0,
            })

            continue

        발견패턴 = set()

        for 줄번호, 줄 in enumerate(
            내용.splitlines(),
            start=1
        ):

            # 개발군 외 환자 ID가 포함된 개별 기록은
            # 결과에 저장하지 않습니다.

            IDs = 환자ID탐색(줄)

            if IDs and not IDs <= 개발군:

                continue

            for 이름, 패턴 in 컴파일패턴.items():

                if not 패턴.search(줄):

                    continue

                발견패턴.add(이름)

                # 지나치게 긴 로그나 JSON 한 줄은
                # 전체를 저장하지 않습니다.

                코드검색결과.append({
                    "경로": str(경로),
                    "줄번호": 줄번호,
                    "검색항목": 이름,
                    "코드또는기록": 줄.strip()[:400],
                    "최근검증단계코드": 최근검증코드,
                    "실제정합수행근거확정": False,
                })

        코드검사상태.append({
            "경로": str(경로),
            "읽기상태": 읽기상태,
            "발견패턴수": len(발견패턴),
            "최근검증단계코드": 최근검증코드,
        })

    except Exception as e:

        오류결과.append({
            "단계": "전처리코드검색",
            "경로": str(경로),
            "오류내용": str(e),
        })

        코드검사상태.append({
            "경로": str(경로),
            "읽기상태": "ERROR",
            "오류내용": str(e),
        })

    if 순번 % 100 == 0:

        print(
            f"  코드 검사: "
            f"{순번}/{len(코드후보결과)}",
            flush=True
        )

CSV저장(
    코드검색결과,
    "11_정합전처리_코드검색근거.csv"
)

CSV저장(
    코드검사상태,
    "12_코드파일_검사상태.csv"
)

# 실제 정합 명령어와 관련된 후보를 별도로 저장합니다.

정합실행패턴 = {
    "NiftyReg_reg_aladin",
    "NiftyReg_reg_f3d",
    "NiftyReg_reg_resample",
    "NiftyReg_reg_transform",
    "ANTs",
    "SimpleITK",
    "Nibabel_resampling",
    "Scipy_affine",
}

정합코드후보 = [
    r for r in 코드검색결과
    if (
        r["검색항목"] in 정합실행패턴
        and not r["최근검증단계코드"]
    )
]

CSV저장(
    정합코드후보,
    "13_기존정합_실행코드후보.csv"
)


# =============================================================================
# 15. 데이터셋 설명 자료 내용 검색
# =============================================================================

설명자료결과 = []

설명검색패턴 = re.compile(
    r"dwi|diffusion|lesion|infarct|"
    r"registered|registration|"
    r"raw_data|derivatives|native|"
    r"perfusion|resampl|transform|"
    r"niftyreg|space.ncct",
    flags=re.IGNORECASE
)

for 행 in 문서후보결과:

    경로 = Path(
        행["경로"]
    )

    if 경로.suffix.lower() not in {
        ".txt",
        ".md",
        ".json",
        ".yaml",
        ".yml",
    }:

        continue

    try:

        내용, 상태 = 텍스트읽기(
            경로
        )

        if 내용 is None:

            continue

        for 줄번호, 줄 in enumerate(
            내용.splitlines(),
            start=1
        ):

            IDs = 환자ID탐색(줄)

            if IDs and not IDs <= 개발군:

                continue

            if 설명검색패턴.search(줄):

                설명자료결과.append({
                    "경로": str(경로),
                    "줄번호": 줄번호,
                    "내용후보": 줄.strip()[:500],
                    "공식제공범위확정": False,
                })

    except Exception as e:

        오류결과.append({
            "단계": "데이터셋설명검색",
            "경로": str(경로),
            "오류내용": str(e),
        })

CSV저장(
    설명자료결과,
    "14_데이터셋제공범위_설명근거후보.csv"
)


# =============================================================================
# 16. 원본 가능 후보 선별
# =============================================================================

원본가능후보 = []

for 행 in 헤더검사결과:

    if not 행.get(
        "헤더검사성공",
        False
    ):

        continue

    if 행["영상종류"] not in {
        "DWI영상후보",
        "병변마스크후보",
        "ADC후보",
        "MRI마스크_종류검토필요",
    }:

        continue

    경로키 = str(
        Path(
            행["경로"]
        ).resolve()
    ).lower()

    if 경로키 in 정합복사본경로:

        continue

    if 행["후보판정"] in {
        "기존정합영상",
        "정합영상후보",
    }:

        continue

    # CT 동일 격자는 원본이 아니라고 단정하지 않습니다.
    # 단, 원본 가능성이 높은 후보로 자동 분류하지 않습니다.

    우선검토 = (
        행["후보판정"]
        ==
        "원본가능성높은후보_미확정"
    )

    원본가능후보.append({
        "환자": 행["환자"],
        "영상종류": 행["영상종류"],
        "경로": 행["경로"],
        "출처분류": 행["출처분류"],
        "후보판정": 행["후보판정"],
        "우선검토": 우선검토,
        "shape": 행["shape"],
        "orientation": 행["orientation"],
        "공간단위": 행["공간단위"],
        "CT격자일치": 행["CT격자일치"],
        "기존정합복사본": False,
        "원본최종확정": False,
    })

CSV저장(
    원본가능후보,
    "15_원본가능영상_수동검토후보.csv",
    columns=[
        "환자",
        "영상종류",
        "경로",
        "출처분류",
        "후보판정",
        "우선검토",
        "shape",
        "orientation",
        "공간단위",
        "CT격자일치",
        "기존정합복사본",
        "원본최종확정",
    ]
)


# =============================================================================
# 17. 환자별 원본 DWI-병변 후보 격자 대조
# =============================================================================

원본쌍후보결과 = []

for 환자 in sorted(개발군):

    환자후보 = [
        r for r in 원본가능후보
        if r["환자"] == 환자
    ]

    DWI후보 = [
        r for r in 환자후보
        if r["영상종류"] == "DWI영상후보"
    ]

    병변후보 = [
        r for r in 환자후보
        if r["영상종류"] in {
            "병변마스크후보",
            "MRI마스크_종류검토필요",
        }
    ]

    for DWI행 in DWI후보:

        for 병변행 in 병변후보:

            DWI헤더 = 헤더읽기(
                DWI행["경로"],
                환자
            )

            병변헤더 = 헤더읽기(
                병변행["경로"],
                환자
            )

            격자일치 = 헤더격자일치(
                DWI헤더,
                병변헤더
            )

            if (
                병변헤더["차원수"] != 3
            ):

                상태 = "병변차원검토필요"

            elif 격자일치:

                상태 = "동일격자쌍후보_출처검토필요"

            else:

                상태 = "격자불일치_추가변환필요"

            원본쌍후보결과.append({
                "환자": 환자,
                "DWI후보경로": DWI행["경로"],
                "병변후보경로": 병변행["경로"],
                "DWI_병변격자일치": 격자일치,
                "DWIshape": str(
                    DWI헤더["shape"]
                ),
                "병변shape": str(
                    병변헤더["shape"]
                ),
                "DWI공간단위": (
                    DWI헤더["공간단위"]
                ),
                "병변공간단위": (
                    병변헤더["공간단위"]
                ),
                "쌍후보상태": 상태,
                "실제원본쌍확정": False,
            })

CSV저장(
    원본쌍후보결과,
    "16_원본DWI_병변_쌍후보검증.csv"
)


# =============================================================================
# 18. 환자별 원본 및 변환 기록 확보 가능성 요약
# =============================================================================

환자별요약 = []
수동확정템플릿 = []

for 환자 in sorted(개발군):

    후보 = [
        r for r in 원본가능후보
        if r["환자"] == 환자
    ]

    DWI후보 = [
        r for r in 후보
        if r["영상종류"] == "DWI영상후보"
    ]

    병변후보 = [
        r for r in 후보
        if r["영상종류"] == "병변마스크후보"
    ]

    ADC후보 = [
        r for r in 후보
        if r["영상종류"] == "ADC후보"
    ]

    미확정MRI마스크 = [
        r for r in 후보
        if r["영상종류"] ==
        "MRI마스크_종류검토필요"
    ]

    원본우선DWI = [
        r for r in DWI후보
        if r["우선검토"]
    ]

    원본우선병변 = [
        r for r in 병변후보
        if r["우선검토"]
    ]

    환자변환후보 = [
        r for r in 변환후보결과
        if r["환자"] == 환자
    ]

    환자압축후보 = [
        r for r in 압축내부후보
        if r["환자"] == 환자
    ]

    동일격자쌍후보 = [
        r for r in 원본쌍후보결과
        if (
            r["환자"] == 환자
            and r["DWI_병변격자일치"] is True
        )
    ]

    if DWI후보 and 병변후보:

        상태 = "DWI및병변후보확보_출처검토"

    elif DWI후보:

        상태 = "DWI후보만확보"

    elif 병변후보:

        상태 = "병변후보만확보"

    elif 미확정MRI마스크:

        상태 = "MRI마스크종류검토필요"

    elif 환자압축후보:

        상태 = "압축파일내부후보검토"

    else:

        상태 = "탐색범위내원본후보미확보"

    환자별요약.append({
        "환자": 환자,
        "원본가능DWI후보수": len(DWI후보),
        "원본가능병변후보수": len(병변후보),
        "원본가능ADC후보수": len(ADC후보),
        "미확정MRI마스크수": len(
            미확정MRI마스크
        ),
        "우선검토DWI후보수": len(
            원본우선DWI
        ),
        "우선검토병변후보수": len(
            원본우선병변
        ),
        "동일격자DWI병변쌍후보수": len(
            동일격자쌍후보
        ),
        "환자별변환기록후보수": len(
            환자변환후보
        ),
        "압축파일내부후보수": len(
            환자압축후보
        ),
        "DICOM후보폴더수": sum(
            p == 환자
            for p, 폴더
            in DICOM후보폴더
        ),
        "원본확보가능성상태": 상태,
        "원본DWI확정": False,
        "원본병변확정": False,
        "정합변환확정": False,
    })

    # 출처 검토 후 이전 27-89C에서 재사용할 수 있는
    # 원본 확정 목록 템플릿입니다.
    #
    # 단일 후보라도 자동 승인하지 않습니다.

    for 역할, 역할후보 in (
        ("원본DWI", DWI후보),
        ("원본병변", 병변후보),
    ):

        제안경로 = (
            역할후보[0]["경로"]
            if len(역할후보) == 1
            else ""
        )

        수동확정템플릿.append({
            "subject": 환자,
            "role": 역할,
            "path": 제안경로,
            "candidate_count": len(
                역할후보
            ),
            "source_evidence": "",
            "review_status": "미검토",
        })

CSV저장(
    환자별요약,
    "17_환자별_원본자료확보가능성.csv"
)

CSV저장(
    수동확정템플릿,
    "18_원본자료_수동확정용템플릿.csv"
)


# =============================================================================
# 19. 정합 변환 파일 검토 템플릿
# =============================================================================

변환검토템플릿 = []

for 행 in 변환후보결과:

    변환검토템플릿.append({
        "subject": 행["환자"],
        "transform_path": 행["경로"],
        "source_image": "",
        "target_image": "",
        "source_space": "",
        "target_space": "",
        "transform_direction": "",
        "transform_type": "",
        "registration_software": "",
        "interpolation": "",
        "execution_evidence": "",
        "review_status": "미검토",
    })

CSV저장(
    변환검토템플릿,
    "19_정합변환_수동검토템플릿.csv",
    columns=[
        "subject",
        "transform_path",
        "source_image",
        "target_image",
        "source_space",
        "target_space",
        "transform_direction",
        "transform_type",
        "registration_software",
        "interpolation",
        "execution_evidence",
        "review_status",
    ]
)


# =============================================================================
# 20. 재현성 및 탐색 범위 기록
# =============================================================================

입력기록 = []

for 경로 in [
    분할파일,
    영상목록파일,
    이전C경로파일,
    이전C폴더 / "19_최종검증요약.json",
]:

    if 경로.is_file():

        입력기록.append({
            "경로": str(경로),
            "파일크기_bytes": (
                경로.stat().st_size
            ),
            "SHA256": SHA256(경로),
        })

CSV저장(
    입력기록,
    "20_입력자료_재현성기록.csv"
)

탐색설정 = {
    "검색루트": [
        str(p)
        for p in 유효탐색루트
    ],
    "제외폴더": sorted(제외폴더),
    "압축파일목록검사": 압축파일목록검사,
    "최대텍스트파일크기_bytes": (
        최대텍스트파일크기
    ),
    "기존연구산출물포함": True,
    "개발군환자수": len(개발군),
    "보관군환자수": len(보관군),
    "이미지voxel읽기": False,
    "파일내용해시검사": (
        "기존정합영상과동일크기인후보만"
    ),
    "의료영상수정": False,
    "압축파일추출": False,
    "공식온라인데이터셋검증": False,
}

JSON저장(
    탐색설정,
    "21_탐색설정.json"
)

CSV저장(
    오류결과,
    "22_처리오류.csv",
    columns=[
        "단계",
        "환자",
        "경로",
        "오류내용",
    ]
)


# =============================================================================
# 21. 최종 검증 요약
# =============================================================================

원본DWI후보환자수 = sum(
    r["원본가능DWI후보수"] > 0
    for r in 환자별요약
)

원본병변후보환자수 = sum(
    r["원본가능병변후보수"] > 0
    for r in 환자별요약
)

DWI병변동시후보환자수 = sum(
    r["원본가능DWI후보수"] > 0
    and r["원본가능병변후보수"] > 0
    for r in 환자별요약
)

동일격자쌍후보환자수 = sum(
    r["동일격자DWI병변쌍후보수"] > 0
    for r in 환자별요약
)

변환후보환자수 = sum(
    r["환자별변환기록후보수"] > 0
    for r in 환자별요약
)

우선검토DWI환자수 = sum(
    r["우선검토DWI후보수"] > 0
    for r in 환자별요약
)

우선검토병변환자수 = sum(
    r["우선검토병변후보수"] > 0
    for r in 환자별요약
)

영상후보검사성공수 = sum(
    r.get("헤더검사성공", False)
    for r in 헤더검사결과
)

실제헤더검사_보관군중복 = (
    실제영상헤더검사환자 & 보관군
)

if 실제헤더검사_보관군중복:

    raise RuntimeError(
        "보관 평가 환자 영상 헤더 접근 감지"
    )

if (
    우선검토DWI환자수 > 0
    or 우선검토병변환자수 > 0
):

    후속방향 = (
        "원본우선후보출처확인후"
        "병변보존검증가능성평가"
    )

elif DWI병변동시후보환자수 > 0:

    후속방향 = (
        "원본가능후보출처및"
        "실제원본쌍검토필요"
    )

elif 압축내부후보:

    후속방향 = (
        "압축파일내부후보출처검토필요"
    )

else:

    후속방향 = (
        "공식제공범위확인및"
        "정합영상중심QC검증"
    )

요약 = {
    "개발군수": len(개발군),
    "보관군수": len(보관군),
    "사용한27_89C결과폴더": str(
        이전C폴더
    ),
    "탐색루트수": len(
        유효탐색루트
    ),
    "전체탐색폴더수": 탐색폴더수,
    "전체탐색파일수": 탐색파일수,
    "개발군외파일건너뜀수": (
        개발군외영상건너뜀수
    ),
    "전체영상후보수": len(
        영상후보결과
    ),
    "영상후보헤더검사수": len(
        헤더검사결과
    ),
    "영상후보헤더검사성공수": (
        영상후보검사성공수
    ),
    "정합영상복사본확인수": sum(
        r["정합파일복사본확인"]
        for r in 동일파일결과
    ),
    "원본가능DWI후보환자수": (
        원본DWI후보환자수
    ),
    "원본가능병변후보환자수": (
        원본병변후보환자수
    ),
    "원본우선검토DWI환자수": (
        우선검토DWI환자수
    ),
    "원본우선검토병변환자수": (
        우선검토병변환자수
    ),
    "DWI병변동시후보환자수": (
        DWI병변동시후보환자수
    ),
    "동일격자DWI병변쌍후보환자수": (
        동일격자쌍후보환자수
    ),
    "정합변환파일후보수": len(
        변환후보결과
    ),
    "환자연결정합변환후보환자수": (
        변환후보환자수
    ),
    "코드파일후보수": len(
        코드후보결과
    ),
    "코드검색근거행수": len(
        코드검색결과
    ),
    "기존정합실행코드후보행수": len(
        정합코드후보
    ),
    "데이터셋설명자료후보수": len(
        문서후보결과
    ),
    "데이터셋설명검색근거행수": len(
        설명자료결과
    ),
    "압축파일후보수": len(
        압축파일후보
    ),
    "압축파일내부후보수": len(
        압축내부후보
    ),
    "압축파일검사오류수": sum(
        r["검사상태"] == "ERROR"
        for r in 압축검사결과
    ),
    "압축파일수동확인필요수": sum(
        r["검사상태"] ==
        "지원하지않는압축형식_수동확인"
        for r in 압축검사결과
    ),
    "DICOM후보폴더수": len(
        DICOM후보폴더
    ),
    "실제원본DWI확정환자수": 0,
    "실제원본병변확정환자수": 0,
    "실제정합변환확정환자수": 0,
    "처리오류건수": len(오류결과),
    "보관군영상헤더접근수": 0,
    "영상voxel분석수": 0,
    "환자자동제외": False,
    "의료영상수정": False,
    "모델학습": False,
    "공식데이터셋제공범위확정": False,
    "원본자료부재최종확정": False,
    "후속연구방향": 후속방향,
    "최종판정": "REVIEW",
}

JSON저장(
    요약,
    "23_최종검증요약.json"
)


# =============================================================================
# 22. 최종 출력
# =============================================================================

print("\n" + "=" * 90)
print("PATIENT-WISE SOURCE AVAILABILITY")
print("=" * 90)

환자별요약DF = pd.DataFrame(
    환자별요약
)

print(
    환자별요약DF[
        [
            "환자",
            "원본가능DWI후보수",
            "원본가능병변후보수",
            "동일격자DWI병변쌍후보수",
            "환자별변환기록후보수",
            "원본확보가능성상태",
        ]
    ].to_string(index=False)
)

print("\n" + "=" * 90)
print("SOURCE CANDIDATE STATUS")
print("=" * 90)

print(
    json.dumps(
        dict(
            Counter(
                r["원본확보가능성상태"]
                for r in 환자별요약
            )
        ),
        ensure_ascii=False,
        indent=2
    )
)

print("\n" + "=" * 90)
print("REGISTRATION CODE SEARCH SUMMARY")
print("=" * 90)

print(
    json.dumps(
        dict(
            Counter(
                r["검색항목"]
                for r in 정합코드후보
            )
        ),
        ensure_ascii=False,
        indent=2
    )
)

print("\n" + "=" * 90)
print("STEP 27-89C-1. FINAL AUDIT SUMMARY")
print("=" * 90)

print(
    json.dumps(
        요약,
        ensure_ascii=False,
        indent=2
    )
)

print(
    "\n저장 위치:",
    저장폴더
)

print(
    "\n주의 1: 파일명이 원본으로 보이더라도 "
    "실제 원본 영상이라는 의미는 아닙니다."
)

print(
    "주의 2: 정합 변환 후보 파일이 존재하더라도 "
    "해당 환자 영상에 실제 사용된 변환인지 "
    "추가 검증해야 합니다."
)

print(
    "주의 3: 원본 영상 후보의 CT 격자가 다르더라도 "
    "원본 영상임을 확정할 수 없습니다."
)

print(
    "주의 4: 검색된 코드의 정합 명령어는 "
    "실제 실행 이력이 아닐 수 있습니다."
)

print(
    "주의 5: 탐색 범위에서 원본이 발견되지 않아도 "
    "공식 데이터셋에 원본이 제공되지 않는다고 "
    "단정하지 않습니다."
)

print(
    "주의 6: 이번 단계에서는 영상 헤더와 파일 정보를 "
    "검사했으며 병변 voxel 분석을 수행하지 않았습니다."
)

print(
    "주의 7: 원본 영상과 변환 기록을 확정한 뒤에만 "
    "병변 보존 및 실제 촬영 범위 복원에 사용합니다."
)

