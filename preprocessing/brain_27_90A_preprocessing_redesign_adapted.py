
# =============================================================================
# STEP 27-90A
# 기존 전처리 추적 및 재설계 검증
# =============================================================================

from pathlib import Path
from datetime import datetime

import ast
import gc
import re
import json
import hashlib
import traceback

import numpy as np
import pandas as pd
import nibabel as nib

from scipy import ndimage

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =============================================================================
# 1. 기본 설정
# =============================================================================

코드버전 = "27-90A-v1-환경맞춤"

작업폴더 = Path(
    r"C:\Users\konyang\Documents\ChatGPT\3-2 융합설계 (Brain)"
)

데이터루트 = Path(
    r"D:\Brain(Dataset)\Brain"
)

기준폴더 = 데이터루트 / (
    r"ISLES24_outputs_v7\atlas_batch\20261105_231601"
)

분할파일 = 기준폴더 / (
    r"27_25_exploratory_baseline_20261115_042915_671523"
    r"\27_25_patient_split.csv"
)

이전90폴더 = 기준폴더 / (
    "27_90_relative_perfusion_candidate_audit_20261130_184019_682392"
)

저장폴더 = 기준폴더 / (
    f"27_90A_preprocessing_redesign_audit_"
    f"{datetime.now():%Y%m%d_%H%M%S_%f}"
)

관류종류목록 = [
    "CBF",
    "CBV",
    "MTT",
    "Tmax",
]

두개골기준목록 = [
    150.0,
    250.0,
]

Closing_mm = 4.0

최소단면면적_mm2 = 100.0

특수값 = 65504.0

최소참조voxel수 = 1000

AFFINE_ATOL = 1e-4

# 기존 QC에서 문제가 발견된 환자

우선검토환자 = {
    "sub-stroke0001",
    "sub-stroke0005",
    "sub-stroke0079",
    "sub-stroke0097",
    "sub-stroke0037",
    "sub-stroke0094",
    "sub-stroke0113",
}

# 코드 탐색은 기존 실행 코드 폴더로 제한합니다.
# 팀원 저장소 및 외부 프로젝트는 탐색하지 않습니다.

코드탐색최대용량 = 20 * 1024 * 1024

코드탐색최대파일수 = 3000

print("=" * 90)
print("27-90A 전처리 추적 및 재설계 검증")
print("=" * 90)


# =============================================================================
# 2. 공통 함수
# =============================================================================

def CSV읽기(경로):

    return pd.read_csv(
        경로,
        encoding="utf-8-sig"
    )


def CSV저장(자료, 파일명):

    DF = (
        자료
        if isinstance(자료, pd.DataFrame)
        else pd.DataFrame(자료)
    )

    DF.to_csv(
        저장폴더 / 파일명,
        index=False,
        encoding="utf-8-sig"
    )


def JSON읽기(경로):

    with Path(경로).open(
        encoding="utf-8"
    ) as f:

        return json.load(f)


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


def 비율(분자, 분모):

    if 분모 == 0:

        return None

    return float(
        분자 / 분모 * 100.0
    )


def 숫자(x):

    try:

        x = float(x)

        return x if np.isfinite(x) else None

    except (TypeError, ValueError):

        return None


def Dice(A, B):

    분모 = int(A.sum()) + int(B.sum())

    if 분모 == 0:

        return None

    return float(
        2 * np.count_nonzero(A & B)
        / 분모
    )


def 컬럼검증(DF, 열목록, 이름):

    누락 = set(열목록) - set(DF.columns)

    if 누락:

        raise RuntimeError(
            f"{이름}: 컬럼 누락 {sorted(누락)}"
        )


# =============================================================================
# 3. 개발군 및 보관군 검증
# =============================================================================

분할표 = CSV읽기(분할파일)

컬럼검증(
    분할표,
    ["subject", "split"],
    "환자분할표"
)

if 분할표["subject"].isna().any():

    raise RuntimeError(
        "환자 ID 결측"
    )

if 분할표["subject"].duplicated().any():

    raise RuntimeError(
        "환자 ID 중복"
    )

개발군 = set(
    분할표.loc[
        분할표["split"] == "개발자료",
        "subject"
    ].astype(str)
)

보관군 = set(
    분할표.loc[
        분할표["split"] == "보관평가자료",
        "subject"
    ].astype(str)
)

if len(개발군) != 71:

    raise RuntimeError(
        "개발군 71명 불일치"
    )

if len(보관군) != 18:

    raise RuntimeError(
        "보관군 18명 불일치"
    )

if 개발군 & 보관군:

    raise RuntimeError(
        "개발군과 보관군 중복"
    )

if not 우선검토환자 <= 개발군:

    raise RuntimeError(
        "우선검토환자 구성 오류"
    )


def 개발군검증(
    DF,
    환자열,
    이름,
    중복금지=False
):

    if DF[환자열].isna().any():

        raise RuntimeError(
            f"{이름}: 환자 ID 결측"
        )

    환자집합 = set(
        DF[환자열].astype(str)
    )

    if 환자집합 != 개발군:

        raise RuntimeError(
            f"{이름}: 개발군 구성 불일치"
        )

    if 중복금지:

        if DF[환자열].duplicated().any():

            raise RuntimeError(
                f"{이름}: 환자 ID 중복"
            )


print("개발군:", len(개발군))
print("보관군:", len(보관군))
print("환자 중복:", len(개발군 & 보관군))


# =============================================================================
# 4. 정상 완료된 STEP 27-90 연결
# =============================================================================

if not 이전90폴더.is_dir():
    raise FileNotFoundError(f"27-90 완료 결과 폴더를 찾을 수 없습니다. {이전90폴더}")

이전90요약파일 = 이전90폴더 / (
    "20_최종검증요약.json"
)

이전90정책파일 = 이전90폴더 / (
    "19_STEP27_91_후속분석정책.json"
)

이전90설정파일 = 이전90폴더 / (
    "00_실험설정.json"
)

이전90경로파일 = 이전90폴더 / (
    "01_초기영상_입력경로기록.csv"
)

이전90마스크파일 = 이전90폴더 / (
    "11_생성NIfTI_저장경로.csv"
)

이전90환자파일 = 이전90폴더 / (
    "03_환자별_검사결과.csv"
)

이전90요약 = JSON읽기(이전90요약파일)
if not (
    이전90요약.get("개발군수") == len(개발군)
    and 이전90요약.get("보관군수") == len(보관군)
    and 이전90요약.get("검사성공환자수") == len(개발군)
    and 이전90요약.get("검사오류환자수") == 0
    and 이전90요약.get("필수조건충족") is True
    and 이전90요약.get("보관군영상접근수") == 0
    and 이전90요약.get("최종병변정답접근") is False
    and 이전90요약.get("팀원모델통합") is False
):
    raise RuntimeError(f"27-90 완료 조건을 확인하세요. {이전90요약파일}")

이전90설정 = JSON읽기(
    이전90설정파일
)

이전90정책 = JSON읽기(
    이전90정책파일
)

# 이전 실행 설정과 현재 재현 설정이 같은지 검증

if (
    이전90설정.get("두개골기준목록")
    != 두개골기준목록
):

    raise RuntimeError(
        "두개골 기준 설정 불일치"
    )

if (
    이전90설정.get("두개골Closing_mm")
    != Closing_mm
):

    raise RuntimeError(
        "Closing 설정 불일치"
    )

if (
    이전90설정.get("기본관류정책")
    != "P1_NO_65504"
):

    raise RuntimeError(
        "기존 P1 정책 불일치"
    )

if (
    이전90정책["NCCT분석범위"]
    ["최종학습영역강제제한"]
    is not False
):

    raise RuntimeError(
        "기존 연구 정책 충돌"
    )

이전90환자표 = CSV읽기(
    이전90환자파일
)

컬럼검증(
    이전90환자표, ["환자", "기본독립후보부피_mL"], "27-90 환자 결과"
)

개발군검증(
    이전90환자표,
    "환자",
    "STEP 27-90 환자 결과",
    중복금지=True
)

이전90환자표 = 이전90환자표.set_index(
    "환자"
)

이전90경로표 = CSV읽기(
    이전90경로파일
)

이전90마스크표 = CSV읽기(
    이전90마스크파일
)

컬럼검증(이전90경로표, ["환자", "영상역할", "경로"], "기존 영상 입력 경로")
컬럼검증(이전90마스크표, ["환자", "역할", "경로"], "기존 생성 NIfTI 경로")

개발군검증(
    이전90경로표,
    "환자",
    "STEP 27-90 입력 경로"
)

개발군검증(
    이전90마스크표,
    "환자",
    "STEP 27-90 생성 마스크"
)

print("\n[이전 연구 연결]")
print("STEP 27-90:", 이전90폴더)
print("연결 검증: PASS")


# =============================================================================
# 5. 27-90 영상 경로 및 접근 통제
# =============================================================================

허용역할 = {
    "CT",
    "CBF",
    "CBV",
    "MTT",
    "Tmax",
    "ATLAS",
    "Brainnetome",
    "Geometry",
    "Dynamic",
    "Independent150",
    "Independent250",
}

영상접근기록 = []
입력기록 = {}

if 이전90경로표.duplicated(
    ["환자", "영상역할"]
).any():

    raise RuntimeError(
        "입력 영상 역할 중복"
    )

이전90경로표 = 이전90경로표.set_index(
    ["환자", "영상역할"]
)


def 경로검증(
    경로,
    환자,
    역할
):

    if 환자 not in 개발군:

        raise RuntimeError(
            "개발군 외 영상 접근 금지"
        )

    if 역할 not in 허용역할:

        raise RuntimeError(
            f"허용되지 않은 역할: {역할}"
        )

    if not isinstance(경로, (str, Path)) or not str(경로).strip():
        raise ValueError(f"{환자} / {역할}: 입력표의 경로가 비어 있습니다.")

    경로 = Path(경로).resolve()

    문자열 = str(경로).lower()

    IDs = set(
        re.findall(
            r"sub-stroke\d+(?!\d)",
            문자열
        )
    )

    if IDs != {환자.lower()}:

        raise RuntimeError(
            f"환자 경로 불일치: {경로}"
        )

    금지토큰 = (
        "_dwi.",
        "_dwi_",
        "_adc.",
        "_adc_",
        "lesion-msk",
        "lesion_mask",
        "ses-02",
    )

    if any(
        token in 문자열
        for token in 금지토큰
    ):

        raise RuntimeError(
            f"추적영상 또는 정답 접근 금지: {경로}"
        )

    if not 경로.is_file():
        raise FileNotFoundError(f"{환자} / {역할}: {경로}")

    if not 경로.name.endswith(
        (".nii", ".nii.gz")
    ):

        raise RuntimeError(
            f"NIfTI 형식 확인 실패: {경로}"
        )

    stat = 경로.stat()

    key = str(경로)

    if key not in 입력기록:

        입력기록[key] = {
            "경로": key,
            "파일크기_bytes": stat.st_size,
            "수정시간_ns": stat.st_mtime_ns,
        }

    return 경로


환자경로 = {}

for 환자 in sorted(개발군):

    paths = {}

    for 역할 in [
        "CT",
        "CBF",
        "CBV",
        "MTT",
        "Tmax",
        "ATLAS",
        "Brainnetome",
        "Geometry",
        "Dynamic",
    ]:

        키 = (환자, 역할)
        if 키 not in 이전90경로표.index:
            raise ValueError(f"{환자} / {역할}: 27-90 입력 경로표에 행이 없습니다.")
        경로 = 이전90경로표.loc[키, "경로"]

        paths[역할] = 경로검증(
            경로,
            환자,
            역할
        )

    for 기준 in [150, 250]:

        파일명 = (
            f"intracranial_candidate_{기준}.nii.gz"
        )

        후보 = 이전90마스크표.loc[
            (
                이전90마스크표["환자"]
                == 환자
            )
            &
            (
                이전90마스크표["역할"]
                == "INDEPENDENT_DOMAIN_CANDIDATE"
            )
            &
            (
                이전90마스크표["경로"]
                .map(lambda p: Path(p).name if isinstance(p, str) else "")
                == 파일명
            )
        ]

        if len(후보) != 1:

            raise RuntimeError(
                f"{환자}: {파일명} 확인 실패"
            )

        역할 = f"Independent{기준}"

        paths[역할] = 경로검증(
            후보.iloc[0]["경로"],
            환자,
            역할
        )

    환자경로[환자] = paths

메타데이터목록 = [
    분할파일,
    이전90요약파일,
    이전90정책파일,
    이전90설정파일,
    이전90경로파일,
    이전90마스크파일,
    이전90환자파일,
]

메타데이터해시 = {
    str(p): SHA256(p)
    for p in 메타데이터목록
}

print(f"입력 경로 검증 완료: {len(환자경로)}명 · {len(입력기록)}개 파일", flush=True)

# =============================================================================
# 6. 저장 폴더 생성
# =============================================================================

저장폴더.mkdir(
    parents=True,
    exist_ok=False
)

QC폴더 = 저장폴더 / (
    "preprocessing_redesign_QC"
)

후보폴더 = 저장폴더 / (
    "comparison_domain_nifti"
)

QC폴더.mkdir()
후보폴더.mkdir()

print("저장 위치:", 저장폴더)


# =============================================================================
# 7. 기존 전처리 코드 추적
# =============================================================================

print("\n" + "=" * 90)
print("1부. 기존 전처리 코드 추적")
print("=" * 90)

# 코드 파일에서 관련 연산을 탐색합니다.
# 코드를 직접 실행하거나 변경하지 않습니다.

검색패턴 = {
    "RESAMPLING": (
        r"resampl|interpolat|"
        r"spacingd|zoom\s*\("
    ),

    "RESIZE": (
        r"resize|resized|"
        r"resizewithpadorcrop"
    ),

    "CROP": (
        r"crop|bounding_box|"
        r"bbox|foreground"
    ),

    "MASK": (
        r"brain_mask|brainmask|"
        r"atlas_mask|valid_mask|"
        r"analysis_mask|"
        r"foreground_mask|"
        r"intracranial"
    ),

    "NORMALIZATION": (
        r"normaliz|standardiz|"
        r"zscore|z_score|"
        r"standardscaler|"
        r"robustscaler|minmax"
    ),

    "CLIPPING": (
        r"clip\s*\(|clamp\s*\(|"
        r"winsoriz|percentile|quantile"
    ),

    "SPECIAL_VALUES": (
        r"nan_to_num|isfinite|"
        r"isnan|isinf|65504"
    ),

    "DTYPE": (
        r"float16|float32|"
        r"astype\s*\(|set_data_dtype"
    ),

    "CONNECTED_COMPONENT": (
        r"connected.component|"
        r"ndimage\.label|"
        r"largest.component|"
        r"최대연결요소"
    ),

    "PATCH_SAMPLING": (
        r"patch|oversampl|"
        r"randcrop|positive_sample"
    ),

    "LABEL_TRANSFORM": (
        r"label.*resampl|"
        r"mask.*resampl|"
        r"nearest.neighbor|"
        r"lesion.*resize"
    ),

    "DATA_LEAKAGE_REVIEW": (
        r"train_test_split|"
        r"groupkfold|"
        r"fit_transform|"
        r"scaler\.fit|"
        r"holdout|보관군|"
        r"보관평가자료"
    ),
}

패턴 = {
    이름: re.compile(
        식,
        re.IGNORECASE
    )
    for 이름, 식 in 검색패턴.items()
}

코드목록 = []
코드검색오류 = []
코드발견기록 = []
코드파일기록 = []

# 기존 연구의 실행 코드 스냅샷 폴더만 탐색
# 프로젝트 전체 저장소는 무조건 검색하지 않습니다.

코드탐색루트 = sorted([
    p
    for p in 기준폴더.iterdir()

    if p.is_dir()

    and not p.name.startswith("27_90A_")

    and re.match(
        r"27[_-]\d+",
        p.name
    )

    and (
        "실행코드" in p.name
        or "script" in p.name.lower()
    )
])

for 폴더 in 코드탐색루트:

    for p in sorted(
        폴더.rglob("*.py")
    ):

        if p.is_symlink() or p.resolve() == Path(__file__).resolve():

            continue

        if p.stat().st_size > 코드탐색최대용량:

            continue

        코드목록.append(p)

코드목록 = sorted(
    set(코드목록)
)

# 지나치게 많은 파일을 발견할 경우
# 임의로 일부 파일만 선택하지 않고 중단합니다.

if len(코드목록) > 코드탐색최대파일수:

    raise RuntimeError(
        "코드 탐색 범위가 너무 큽니다. "
        "실행 코드 폴더를 명시적으로 제한하세요."
    )


def 코드라인검사(
    경로,
    소스,
    구분
):

    lines = 소스.splitlines()

    함수정보 = []

    # Python AST로 함수 위치를 찾습니다.
    # 코드가 실제 실행되었다는 뜻은 아닙니다.

    try:

        tree = ast.parse(소스)

        for node in ast.walk(tree):

            if isinstance(
                node,
                (
                    ast.FunctionDef,
                    ast.AsyncFunctionDef,
                )
            ):

                함수정보.append((
                    node.lineno,
                    getattr(
                        node,
                        "end_lineno",
                        node.lineno
                    ),
                    node.name
                ))

    except SyntaxError:

        함수정보 = []

    for i, line in enumerate(
        lines,
        start=1
    ):

        stripped = line.strip()

        if not stripped:

            continue

        함수후보 = [
            (end - start, name)

            for start, end, name
            in 함수정보

            if start <= i <= end
        ]

        함수명 = (
            min(함수후보)[1]
            if 함수후보
            else ""
        )

        for 종류, regex in 패턴.items():

            if not regex.search(line):

                continue

            코드발견기록.append({
                "파일경로": str(경로),

                "소스구분": 구분,

                "라인번호": i,

                "함수명": 함수명,

                "연산종류": 종류,

                "코드내용": stripped[:500],

                "주석라인": (
                    stripped.startswith("#")
                ),

                "실제실행확정": False,

                "오류확정": False,
            })


for p in 코드목록:

    try:

        소스 = p.read_text(
            encoding="utf-8-sig"
        )

        코드파일기록.append({
            "파일경로": str(p),

            "SHA256": SHA256(p),

            "파일크기_bytes": (
                p.stat().st_size
            ),

            "실제학습사용확정": False,
        })

        코드라인검사(
            p,
            소스,
            "PYTHON_SNAPSHOT"
        )

    except Exception as e:

        코드검색오류.append({
            "파일경로": str(p),
            "오류": str(e),
        })

코드발견DF = pd.DataFrame(
    코드발견기록,

    columns=[
        "파일경로",
        "소스구분",
        "라인번호",
        "함수명",
        "연산종류",
        "코드내용",
        "주석라인",
        "실제실행확정",
        "오류확정",
    ]
)

CSV저장(
    코드발견DF,
    "01_기존전처리코드_연산추적.csv"
)

CSV저장(
    pd.DataFrame(
        코드파일기록,
        columns=[
            "파일경로",
            "SHA256",
            "파일크기_bytes",
            "실제학습사용확정",
        ]
    ),
    "02_기존실행코드_파일목록.csv"
)

CSV저장(
    pd.DataFrame(
        코드검색오류,
        columns=["파일경로", "오류"]
    ),
    "03_코드검색오류.csv"
)

if len(코드발견DF):

    코드연산요약 = (
        코드발견DF
        .groupby("연산종류")
        .agg(
            발견수=("연산종류", "size"),
            관련파일수=("파일경로", "nunique"),
            주석발견수=("주석라인", "sum"),
        )
        .reset_index()
    )

else:

    코드연산요약 = pd.DataFrame(
        columns=[
            "연산종류",
            "발견수",
            "관련파일수",
            "주석발견수",
        ]
    )

CSV저장(
    코드연산요약,
    "04_기존전처리연산_요약.csv"
)

print("탐색 코드 폴더:", len(코드탐색루트))
print("탐색 코드 파일:", len(코드목록))
print("전처리 관련 발견:", len(코드발견DF))
print("코드 탐색 오류:", len(코드검색오류))


# =============================================================================
# 8. 영상 읽기 및 저장 함수
# =============================================================================

def 영상읽기(
    경로,
    환자,
    역할,
    기준영상=None
):

    경로 = 경로검증(
        경로,
        환자,
        역할
    )

    img = nib.load(
        str(경로),
        mmap=True
    )

    영상접근기록.append({
        "환자": 환자,
        "역할": 역할,
        "경로": str(경로),
    })

    if len(img.shape) != 3:

        raise RuntimeError(
            f"{역할}: 3D 영상 아님"
        )

    if not np.isfinite(img.affine).all():

        raise RuntimeError(
            f"{역할}: Affine 이상"
        )

    if 기준영상 is not None:

        if (
            img.shape != 기준영상.shape

            or not np.allclose(
                img.affine,
                기준영상.affine,
                atol=AFFINE_ATOL,
                rtol=0
            )
        ):

            raise RuntimeError(
                f"{역할}: CT 격자 불일치"
            )

    arr = img.get_fdata(
        dtype=np.float32,
        caching="unchanged"
    )

    return arr, img


def 마스크읽기(
    경로,
    환자,
    역할,
    기준영상
):

    arr, _ = 영상읽기(
        경로,
        환자,
        역할,
        기준영상
    )

    if not np.isfinite(arr).all():

        raise RuntimeError(
            f"{역할}: 비유한값 포함"
        )

    if 역할 in {
        "ATLAS",
        "Brainnetome"
    }:

        if (
            (arr < 0).any()

            or not np.allclose(
                arr,
                np.rint(arr),
                atol=1e-5,
                rtol=0
            )
        ):

            raise RuntimeError(
                f"{역할}: Atlas 라벨 오류"
            )

    else:

        if not np.all(
            (arr == 0) | (arr == 1)
        ):

            raise RuntimeError(
                f"{역할}: 이진 마스크 아님"
            )

    return arr > 0


def NIfTI저장(
    mask,
    기준영상,
    경로
):

    img = nib.Nifti1Image(
        mask.astype(np.uint8),
        기준영상.affine
    )

    img.set_data_dtype(np.uint8)

    img.header.set_xyzt_units("mm")

    img.set_sform(
        기준영상.affine,
        code=1
    )

    img.set_qform(
        기준영상.affine,
        code=0
    )

    img.header.set_slope_inter(
        1.0,
        0.0
    )

    nib.save(
        img,
        str(경로)
    )


# =============================================================================
# 9. 기존 독립 후보 생성 단계 분리
# =============================================================================

def 최대연결요소(
    mask,
    structure
):

    labels, n = ndimage.label(
        mask,
        structure=structure
    )

    if n == 0:

        return np.zeros_like(
            mask,
            dtype=bool
        ), 0

    counts = np.bincount(
        labels.ravel()
    )

    counts[0] = 0

    결과 = labels == int(
        counts.argmax()
    )

    return 결과, int(n)


def 타원구조2D(
    radius,
    spacing
):

    r0 = max(
        1,
        int(np.ceil(
            radius / spacing[0]
        ))
    )

    r1 = max(
        1,
        int(np.ceil(
            radius / spacing[1]
        ))
    )

    x, y = np.ogrid[
        -r0:r0 + 1,
        -r1:r1 + 1
    ]

    return (
        (x * spacing[0]) ** 2
        +
        (y * spacing[1]) ** 2
        <= radius ** 2
    )


def 기존독립후보_단계별재현(
    환자,
    CT,
    CT영상,
    기준,
    동맥Atlas
):

    orientation = nib.aff2axcodes(
        CT영상.affine
    )

    축후보 = [
        i
        for i, code in enumerate(orientation)
        if code in {"S", "I"}
    ]

    if len(축후보) != 1:

        raise RuntimeError(
            "상하 방향 축 확인 실패"
        )

    axial_axis = 축후보[0]

    spacing = nib.affines.voxel_sizes(
        CT영상.affine
    )

    다른축 = [
        i
        for i in range(3)
        if i != axial_axis
    ]

    단면면적 = float(
        np.linalg.norm(
            np.cross(
                CT영상.affine[:3, 다른축[0]],
                CT영상.affine[:3, 다른축[1]]
            )
        )
    )

    CT_axial = np.moveaxis(
        CT,
        axial_axis,
        -1
    )

    atlas_axial = np.moveaxis(
        동맥Atlas,
        axial_axis,
        -1
    )

    구조 = 타원구조2D(
        Closing_mm,
        spacing[다른축]
    )

    연결구조2D = np.ones(
        (3, 3),
        dtype=bool
    )

    # 각 단계의 3D 결과를 독립적으로 보존합니다.

    폐곡선후보 = np.zeros(
        CT_axial.shape,
        dtype=bool
    )

    단면최대후보 = np.zeros_like(
        폐곡선후보
    )

    최소면적통과후보 = np.zeros_like(
        폐곡선후보
    )

    단면기록 = []

    for z in range(
        CT_axial.shape[-1]
    ):

        sl = CT_axial[..., z]

        finite = np.isfinite(sl)

        bone = (
            finite & (sl >= 기준)
        )

        closed = ndimage.binary_closing(
            bone,
            structure=구조
        )

        filled = ndimage.binary_fill_holes(
            closed
        )

        inside = (
            filled & ~closed
        )

        largest, n = 최대연결요소(
            inside,
            연결구조2D
        )

        inside_finite = (
            inside & finite
        )

        largest &= finite

        area = (
            int(largest.sum())
            * 단면면적
        )

        passed = largest.copy()

        if area < 최소단면면적_mm2:

            passed[:] = False

        폐곡선후보[..., z] = inside_finite

        단면최대후보[..., z] = largest

        최소면적통과후보[..., z] = passed

        atlas_sl = atlas_axial[..., z]

        atlas_n = int(
            atlas_sl.sum()
        )

        단면기록.append({
            "환자": 환자,

            "두개골기준": 기준,

            "단면축": axial_axis,
            "slice_index": z,

            "두개골voxel수": int(
                bone.sum()
            ),

            "closing후voxel수": int(
                closed.sum()
            ),

            "폐곡선내부voxel수": int(
                inside_finite.sum()
            ),

            "단면연결요소수": n,

            "단면최대연결요소voxel수": int(
                largest.sum()
            ),

            "최소면적통과voxel수": int(
                passed.sum()
            ),

            "동맥Atlasvoxel수": atlas_n,

            "폐곡선Atlas중첩voxel수": int(
                np.count_nonzero(
                    inside_finite & atlas_sl
                )
            ),

            "단면최대Atlas중첩voxel수": int(
                np.count_nonzero(
                    largest & atlas_sl
                )
            ),

            "최소면적통과Atlas중첩voxel수": int(
                np.count_nonzero(
                    passed & atlas_sl
                )
            ),

            "Atlas존재_폐곡선없음": bool(
                atlas_n > 0
                and not inside_finite.any()
            ),
        })

    폐곡선후보 = np.moveaxis(
        폐곡선후보,
        -1,
        axial_axis
    )

    단면최대후보 = np.moveaxis(
        단면최대후보,
        -1,
        axial_axis
    )

    최소면적통과후보 = np.moveaxis(
        최소면적통과후보,
        -1,
        axial_axis
    )

    최종후보, n3d = 최대연결요소(
        최소면적통과후보,

        np.ones(
            (3, 3, 3),
            dtype=bool
        )
    )

    for row in 단면기록:

        z = row["slice_index"]

        final_sl = np.take(
            최종후보,
            z,
            axis=axial_axis
        )

        atlas_sl = atlas_axial[..., z]

        row["3D최대연결요소voxel수"] = int(
            final_sl.sum()
        )

        row["3D최대Atlas중첩voxel수"] = int(
            np.count_nonzero(
                final_sl & atlas_sl
            )
        )

    단계별후보 = {
        "A_CLOSED_CAVITIES": 폐곡선후보,

        "B_SLICE_LARGEST": 단면최대후보,

        "C_MIN_AREA_PASSED": 최소면적통과후보,

        "D_VOLUME_LARGEST": 최종후보,
    }

    return 단계별후보, 단면기록, n3d


# =============================================================================
# 10. 분석 영역 비교
# =============================================================================

def 영역비교(
    환자,
    이름,
    mask,
    atlas,
    voxel_ml
):

    mask_n = int(
        mask.sum()
    )

    atlas_n = int(
        atlas.sum()
    )

    overlap = int(
        np.count_nonzero(
            mask & atlas
        )
    )

    return {
        "환자": 환자,
        "후보종류": 이름,

        "후보voxel수": mask_n,

        "후보부피_mL": float(
            mask_n * voxel_ml
        ),

        "Atlasvoxel수": atlas_n,

        "Atlas중첩voxel수": overlap,

        "Atlas누락voxel수": (
            atlas_n - overlap
        ),

        "Atlas포함률_pct": 비율(
            overlap,
            atlas_n
        ),

        "후보내Atlas비율_pct": 비율(
            overlap,
            mask_n
        ),

        "Dice": Dice(
            mask,
            atlas
        ),

        "실제뇌분할성능지표": False,
    }


# =============================================================================
# 11. 관류값 분포 검사
# =============================================================================

def 관류분포검사(
    환자,
    지도종류,
    영역명,
    arr,
    mask
):

    n = int(mask.sum())

    values = arr[mask]

    finite = np.isfinite(
        values
    )

    p1 = (
        finite
        &
        (
            np.abs(values)
            != 특수값
        )
    )

    x = values[p1]

    zero = int(
        np.count_nonzero(
            x == 0
        )
    )

    negative = int(
        np.count_nonzero(
            x < 0
        )
    )

    positive = x[x > 0]

    row = {
        "환자": 환자,
        "관류종류": 지도종류,
        "분석영역": 영역명,

        "전체voxel수": n,

        "유한값voxel수": int(
            finite.sum()
        ),

        "P1유효voxel수": int(
            p1.sum()
        ),

        "NaN수": int(
            np.isnan(values).sum()
        ),

        "Inf수": int(
            np.isinf(values).sum()
        ),

        "특수값65504수": int(
            np.count_nonzero(
                np.abs(values) == 특수값
            )
        ),

        "P1유효비율_pct": 비율(
            int(p1.sum()),
            n
        ),

        "P1유효값중0수": zero,

        "P1유효값중음수수": negative,

        "P1유효값중0비율_pct": 비율(
            zero,
            x.size
        ),

        "P1유효값중음수비율_pct": 비율(
            negative,
            x.size
        ),

        "P1유효값중양수비율_pct": 비율(
            positive.size,
            x.size
        ),

        "절댓값100초과": int(
            np.count_nonzero(
                np.abs(x) > 100
            )
        ),

        "절댓값1000초과": int(
            np.count_nonzero(
                np.abs(x) > 1000
            )
        ),

        "절댓값10000초과": int(
            np.count_nonzero(
                np.abs(x) > 10000
            )
        ),

        "실제관류단위확정": False,
        "실제촬영범위확정": False,
    }

    qs = [
        0,
        1,
        10,
        20,
        30,
        50,
        70,
        80,
        90,
        99,
        100,
    ]

    if x.size:

        percentiles = np.percentile(
            x,
            qs
        )

        for q, v in zip(
            qs,
            percentiles
        ):

            row[f"P{q:02d}"] = float(v)

    else:

        for q in qs:

            row[f"P{q:02d}"] = None

    if positive.size:

        pos_q = np.percentile(
            positive,
            [10, 20, 30, 50, 90]
        )

        for q, v in zip(
            [10, 20, 30, 50, 90],
            pos_q
        ):

            row[
                f"양수참조_P{q:02d}"
            ] = float(v)

    else:

        for q in [10, 20, 30, 50, 90]:

            row[
                f"양수참조_P{q:02d}"
            ] = None

    return row


# =============================================================================
# 12. CBF 및 CBV 백분위수 정책 민감도 검사
# =============================================================================

def 저신호정책비교(
    환자,
    지도종류,
    영역명,
    arr,
    영역
):

    valid = (
        np.isfinite(arr)

        &

        (np.abs(arr) != 특수값)
    )

    평가영역 = (
        valid & 영역
    )

    전체값 = arr[평가영역]

    결과 = []

    참조정책목록 = {
        "ALL_P1_VALID": 전체값,

        "POSITIVE_REFERENCE": (
            전체값[전체값 > 0]
        ),
    }

    for 정책, 참조값 in (
        참조정책목록.items()
    ):

        for 수준 in [10, 20, 30]:

            if 참조값.size < 최소참조voxel수:

                결과.append({
                    "환자": 환자,
                    "관류종류": 지도종류,
                    "참조영역": 영역명,
                    "참조정책": 정책,
                    "상대수준": 수준,
                    "평가가능": False,
                    "참조voxel수": int(
                        참조값.size
                    ),
                    "임계값": None,
                    "평가가능voxel수": int(
                        전체값.size
                    ),
                    "엄격미만후보voxel수": None,
                    "미만동일후보voxel수": None,
                    "동률voxel수": None,
                    "엄격미만후보비율_pct": None,
                    "미만동일후보비율_pct": None,
                    "임계값동률비율_pct": None,
                })

                continue

            t = float(
                np.percentile(
                    참조값,
                    수준
                )
            )

            # 양수 참조 정책에서도 평가 대상은
            # 동일한 전체 P1 유효 영역입니다.
            #
            # 0값을 자동 정상 또는 자동 결측으로
            # 확정하는 정책이 아닙니다.

            strict = int(
                np.count_nonzero(
                    전체값 < t
                )
            )

            inclusive = int(
                np.count_nonzero(
                    전체값 <= t
                )
            )

            ties = int(
                np.count_nonzero(
                    전체값 == t
                )
            )

            결과.append({
                "환자": 환자,
                "관류종류": 지도종류,
                "참조영역": 영역명,
                "참조정책": 정책,
                "상대수준": 수준,
                "평가가능": True,

                "참조voxel수": int(
                    참조값.size
                ),

                "임계값": t,

                "평가가능voxel수": int(
                    전체값.size
                ),

                "엄격미만후보voxel수": strict,

                "미만동일후보voxel수": inclusive,

                "동률voxel수": ties,

                "엄격미만후보비율_pct": 비율(
                    strict,
                    전체값.size
                ),

                "미만동일후보비율_pct": 비율(
                    inclusive,
                    전체값.size
                ),

                "임계값동률비율_pct": 비율(
                    ties,
                    전체값.size
                ),

                "임상임계값확정": False,
                "최종정책선정": False,
            })

    return 결과


# =============================================================================
# 13. QC 이미지 생성
# =============================================================================

def QC저장(
    환자,
    CT,
    CT영상,
    폐곡선후보,
    최소면적후보,
    최종후보,
    합집합후보,
    동맥Atlas,
    Geometry,
    Dynamic
):

    def canonical(arr):

        img = nib.Nifti1Image(
            arr,
            CT영상.affine
        )

        img = nib.as_closest_canonical(
            img
        )

        return np.asarray(
            img.dataobj
        ), img

    C, RAS영상 = canonical(CT)

    masks = {}

    for 이름, mask in {
        "폐곡선": 폐곡선후보,
        "3D이전": 최소면적후보,
        "기존최종": 최종후보,
        "합집합": 합집합후보,
        "Atlas": 동맥Atlas,
        "Geometry": Geometry,
        "Dynamic": Dynamic,
    }.items():

        masks[이름], _ = canonical(
            mask.astype(np.uint8)
        )

    spacing = nib.affines.voxel_sizes(
        RAS영상.affine
    )

    결과경로 = []

    for 방향, 축 in [
        ("Axial", 2),
        ("Coronal", 1),
        ("Sagittal", 0),
    ]:

        다른축 = [
            i for i in range(3)
            if i != 축
        ]

        # 기존 잘린 후보가 아닌 합집합 후보의
        # 공간 범위를 기준으로 표시 단면을 선택

        면적 = masks["합집합"].sum(
            axis=tuple(다른축)
        )

        indices = np.flatnonzero(
            면적 > 0
        )

        if len(indices):

            lo = int(indices.min())
            hi = int(indices.max())

        else:

            lo = 0
            hi = C.shape[축] - 1

        slices = [
            int(round(
                lo + q * (hi - lo)
            ))

            for q in [
                0.10,
                0.30,
                0.50,
                0.70,
                0.90,
            ]
        ]

        aspect = (
            spacing[다른축[1]]
            /
            spacing[다른축[0]]
        )

        fig, axes = plt.subplots(
            5,
            6,
            figsize=(20, 14)
        )

        titles = [
            "NCCT",
            "Closed cavities",
            "Before 3D largest CC",
            "Original final mask",
            "Union comparison",
            "CTP coverage candidates",
        ]

        def sl(arr, index):

            return np.take(
                arr,
                index,
                axis=축
            ).T

        def contour(ax, mask, color):

            if mask.any() and not mask.all():

                ax.contour(
                    mask,
                    levels=[0.5],
                    colors=[color],
                    linewidths=0.7,
                    origin="lower"
                )

        for r, index in enumerate(slices):

            ct_sl = sl(
                C,
                index
            )

            for c in range(6):

                ax = axes[r, c]

                ax.imshow(
                    ct_sl,
                    cmap="gray",
                    vmin=0,
                    vmax=100,
                    origin="lower",
                    aspect=aspect
                )

                ax.axis("off")

                if r == 0:

                    ax.set_title(
                        titles[c],
                        fontsize=11
                    )

            axes[r, 0].text(
                0.02,
                0.04,
                f"Slice {index}",
                color="white",
                fontsize=9,
                transform=axes[r, 0].transAxes
            )

            contour(
                axes[r, 1],
                sl(
                    masks["폐곡선"],
                    index
                ) > 0,
                "lime"
            )

            contour(
                axes[r, 2],
                sl(
                    masks["3D이전"],
                    index
                ) > 0,
                "lime"
            )

            contour(
                axes[r, 3],
                sl(
                    masks["기존최종"],
                    index
                ) > 0,
                "lime"
            )

            contour(
                axes[r, 3],
                sl(
                    masks["Atlas"],
                    index
                ) > 0,
                "cyan"
            )

            contour(
                axes[r, 4],
                sl(
                    masks["합집합"],
                    index
                ) > 0,
                "yellow"
            )

            contour(
                axes[r, 4],
                sl(
                    masks["기존최종"],
                    index
                ) > 0,
                "lime"
            )

            contour(
                axes[r, 5],
                sl(
                    masks["Geometry"],
                    index
                ) > 0,
                "cyan"
            )

            contour(
                axes[r, 5],
                sl(
                    masks["Dynamic"],
                    index
                ) > 0,
                "magenta"
            )

        fig.suptitle(
            f"{환자} | {방향} | RAS+ voxel planes\n"
            "Preprocessing stage comparison "
            "- not validated brain segmentation",
            fontsize=15
        )

        fig.text(
            0.5,
            0.025,
            "Green: stage mask | "
            "Cyan: arterial atlas / geometry | "
            "Yellow: comparison union | "
            "Magenta: dynamic candidate",
            ha="center",
            fontsize=10
        )

        fig.tight_layout(
            rect=[0, 0.04, 1, 0.95]
        )

        경로 = QC폴더 / (
            f"{환자}_{방향}_preprocessing_QC.png"
        )

        fig.savefig(
            경로,
            dpi=130
        )

        plt.close(fig)

        결과경로.append(
            str(경로)
        )

    return 결과경로


# =============================================================================
# 14. 환자별 전처리 재설계 검증
# =============================================================================

def 환자분석(환자):

    paths = 환자경로[환자]

    CT, CT영상 = 영상읽기(
        paths["CT"],
        환자,
        "CT"
    )

    if CT영상.header.get_xyzt_units()[0] != "mm":

        raise RuntimeError(
            "CT 공간단위 mm 미확정"
        )

    voxel_ml = float(
        abs(
            np.linalg.det(
                CT영상.affine[:3, :3]
            )
        ) / 1000.0
    )

    if (
        not np.isfinite(voxel_ml)
        or voxel_ml <= 0
    ):

        raise RuntimeError(
            "voxel 부피 오류"
        )

    masks = {}

    for 역할 in [
        "ATLAS",
        "Brainnetome",
        "Geometry",
        "Dynamic",
        "Independent150",
        "Independent250",
    ]:

        masks[역할] = 마스크읽기(
            paths[역할],
            환자,
            역할,
            CT영상
        )

    동맥Atlas = masks["ATLAS"]
    BNA = masks["Brainnetome"]

    G = masks["Geometry"]
    D = masks["Dynamic"]

    I150 = masks["Independent150"]
    I250 = masks["Independent250"]

    단계별결과 = []
    단면결과 = []
    재현검사결과 = []
    손실원인결과 = []

    모든단계 = {}

    # -------------------------------------------------------------------------
    # A. 이전 두개강 분석 후보 재현
    # -------------------------------------------------------------------------

    for 기준 in 두개골기준목록:

        stages, slice_rows, n3d = (
            기존독립후보_단계별재현(
                환자,
                CT,
                CT영상,
                기준,
                동맥Atlas
            )
        )

        단면결과.extend(
            slice_rows
        )

        기존 = (
            I150 if 기준 == 150.0
            else I250
        )

        재현 = stages[
            "D_VOLUME_LARGEST"
        ]

        mismatch = int(
            np.count_nonzero(
                재현 != 기존
            )
        )

        재현검사결과.append({
            "환자": 환자,
            "두개골기준": 기준,

            "기존후보voxel수": int(
                기존.sum()
            ),

            "재현후보voxel수": int(
                재현.sum()
            ),

            "불일치voxel수": mismatch,

            "Dice": Dice(
                기존,
                재현
            ),

            "완전재현": mismatch == 0,

            "3D최대연결선택전연결요소수": n3d,
        })

        # 단계별 영역이 부분집합 관계인지 확인

        단계목록 = list(
            stages.items()
        )

        for i, (이름, mask) in enumerate(
            단계목록
        ):

            row = 영역비교(
                환자,
                이름,
                mask,
                동맥Atlas,
                voxel_ml
            )

            row["두개골기준"] = 기준

            단계별결과.append(row)

            if i == 0:

                이전mask = 동맥Atlas

                손실 = (
                    동맥Atlas & ~mask
                )

                손실구분 = (
                    "ATLAS_OUTSIDE_CLOSED_CAVITY"
                )

                단계간신규추가 = None

            else:

                이전이름, 이전mask = (
                    단계목록[i - 1]
                )

                손실 = (
                    이전mask
                    &
                    ~mask
                    &
                    동맥Atlas
                )

                단계간신규추가 = int(
                    np.count_nonzero(
                        mask & ~이전mask
                    )
                )

                if 단계간신규추가:

                    raise RuntimeError(
                        "단계별 후보 부분집합 관계 오류"
                    )

                손실구분 = (
                    f"{이전이름}_TO_{이름}"
                )

            손실원인결과.append({
                "환자": 환자,
                "두개골기준": 기준,

                "손실구분": 손실구분,

                "동맥Atlas누락voxel수": int(
                    손실.sum()
                ),

                "동맥Atlas누락부피_mL": float(
                    손실.sum() * voxel_ml
                ),

                "전체동맥Atlas대비누락_pct": 비율(
                    int(손실.sum()),
                    int(동맥Atlas.sum())
                ),

                "단계간신규추가voxel수": (
                    단계간신규추가
                ),

                "실제뇌조직손실확정": False,
            })

        # Atlas voxel 기준으로 단계별 손실이
        # 최종 누락량과 정확하게 일치하는지 검사

        관련손실 = [
            r["동맥Atlas누락voxel수"]

            for r in 손실원인결과

            if r["두개골기준"] == 기준
        ]

        최종누락 = int(
            np.count_nonzero(
                동맥Atlas & ~재현
            )
        )

        if sum(관련손실) != 최종누락:

            raise RuntimeError(
                "단계별 Atlas 누락량 재현 실패"
            )

        if 기준 == 250.0:

            모든단계 = stages

        else:

            del stages

        gc.collect()

    # -------------------------------------------------------------------------
    # B. 대체 분석 영역 후보 생성
    # -------------------------------------------------------------------------

    # 합집합은 기존 Atlas에 의존하므로
    # 독립적인 뇌 추출 결과가 아닙니다.

    U150250 = I150 | I250

    Uarterial = (
        U150250 | 동맥Atlas
    )

    Uall = (
        Uarterial | BNA
    )

    후보목록 = {
        "ORIGINAL_150": I150,
        "ORIGINAL_250": I250,
        "PRE_3D_LARGEST_250": 모든단계[
            "C_MIN_AREA_PASSED"
        ],
        "UNION_150_250": U150250,
        "UNION_INDEPENDENT_ARTERIAL": Uarterial,
        "UNION_INDEPENDENT_ALL_ATLAS": Uall,
    }

    영역비교결과 = []

    for 이름, mask in 후보목록.items():

        for atlas_name, atlas in [
            ("ARTERIAL", 동맥Atlas),
            ("BRAINNETOME", BNA),
        ]:

            row = 영역비교(
                환자,
                이름,
                mask,
                atlas,
                voxel_ml
            )

            row["비교Atlas"] = atlas_name

            row["합집합에비교Atlas사용"] = (
                (
                    이름 == "UNION_INDEPENDENT_ARTERIAL"
                    and atlas_name == "ARTERIAL"
                )
                or
                (
                    이름 == "UNION_INDEPENDENT_ALL_ATLAS"
                )
            )

            영역비교결과.append(row)

    # 비교용 후보만 저장
    # 전체 뇌 분할 또는 최종 학습 범위로 승인하지 않음

    환자폴더 = 후보폴더 / 환자

    환자폴더.mkdir()

    저장경로기록 = []

    for 이름 in [
        "PRE_3D_LARGEST_250",
        "UNION_150_250",
        "UNION_INDEPENDENT_ARTERIAL",
        "UNION_INDEPENDENT_ALL_ATLAS",
    ]:

        경로 = 환자폴더 / (
            이름.lower() + ".nii.gz"
        )

        NIfTI저장(
            후보목록[이름],
            CT영상,
            경로
        )

        저장경로기록.append({
            "환자": 환자,
            "후보종류": 이름,
            "경로": str(경로),
            "최종뇌마스크확정": False,
            "최종학습범위확정": False,
            "DWI정답사용": False,
        })

    # -------------------------------------------------------------------------
    # C. 관류 관측 범위 후보를 서로 배타적으로 구분
    # -------------------------------------------------------------------------

    # 넓은 합집합 후보는 관류값 비교 영역을
    # 구축하기 위한 탐색적 참조입니다.

    관류비교영역 = {
        "ORIGINAL_250": I250,

        "UNION_ALL": Uall,

        "UNION_ALL_BOTH_COVERAGE": (
            Uall & G & D
        ),

        "UNION_ALL_GEOMETRY_ONLY": (
            Uall & G & ~D
        ),

        "UNION_ALL_DYNAMIC_ONLY": (
            Uall & ~G & D
        ),

        "UNION_ALL_NEITHER_COVERAGE": (
            Uall & ~G & ~D
        ),
    }

    구획합 = sum(
        int(
            관류비교영역[k].sum()
        )

        for k in [
            "UNION_ALL_BOTH_COVERAGE",
            "UNION_ALL_GEOMETRY_ONLY",
            "UNION_ALL_DYNAMIC_ONLY",
            "UNION_ALL_NEITHER_COVERAGE",
        ]
    )

    if 구획합 != int(Uall.sum()):

        raise RuntimeError(
            "CTP 관측 후보 구획 합계 오류"
        )

    # -------------------------------------------------------------------------
    # D. 관류지도별 저장값 및 극단값 검사
    # -------------------------------------------------------------------------

    관류분포결과 = []
    저신호비교결과 = []

    for 지도종류 in 관류종류목록:

        print(
            f"    {지도종류} 관측 후보 내외부 분석",
            flush=True
        )

        arr, _ = 영상읽기(
            paths[지도종류],
            환자,
            지도종류,
            CT영상
        )

        for 영역명, mask in (
            관류비교영역.items()
        ):

            관류분포결과.append(
                관류분포검사(
                    환자,
                    지도종류,
                    영역명,
                    arr,
                    mask
                )
            )

        if 지도종류 in {
            "CBF",
            "CBV"
        }:

            for 영역명 in [
                "ORIGINAL_250",
                "UNION_ALL",
                "UNION_ALL_BOTH_COVERAGE",
            ]:

                저신호비교결과.extend(
                    저신호정책비교(
                        환자,
                        지도종류,
                        영역명,
                        arr,
                        관류비교영역[영역명]
                    )
                )

        del arr

        gc.collect()

    # -------------------------------------------------------------------------
    # E. QC 이미지
    # -------------------------------------------------------------------------

    QC경로 = []

    if 환자 in 우선검토환자:

        QC경로 = QC저장(
            환자,
            CT,
            CT영상,

            모든단계[
                "A_CLOSED_CAVITIES"
            ],

            모든단계[
                "C_MIN_AREA_PASSED"
            ],

            I250,
            Uall,
            동맥Atlas,
            G,
            D
        )

    # -------------------------------------------------------------------------
    # F. 환자별 결과
    # -------------------------------------------------------------------------

    기존동맥포함률 = 비율(
        np.count_nonzero(
            I250 & 동맥Atlas
        ),
        int(동맥Atlas.sum())
    )

    재현성공 = all(
        r["완전재현"]
        for r in 재현검사결과
    )

    이전기록부피 = float(
        이전90환자표.loc[
            환자,
            "기본독립후보부피_mL"
        ]
    )

    실제기존부피 = float(
        I250.sum() * voxel_ml
    )

    기존부피재현 = bool(
        np.isclose(
            이전기록부피,
            실제기존부피,
            atol=1e-4,
            rtol=1e-8
        )
    )

    손실250 = [
        r
        for r in 손실원인결과
        if r["두개골기준"] == 250.0
    ]

    최대손실단계 = max(
        손실250,

        key=lambda r: (
            r["동맥Atlas누락voxel수"]
        )
    )

    summary = {
        "환자": 환자,
        "검사성공": True,

        "기존후보완전재현": 재현성공,
        "기존부피재현": 기존부피재현,

        "기존250후보부피_mL": 실제기존부피,

        "기존250동맥Atlas포함률_pct": (
            기존동맥포함률
        ),

        "3D최대선택전부피_mL": float(
            모든단계[
                "C_MIN_AREA_PASSED"
            ].sum() * voxel_ml
        ),

        "3D최대선택제거부피_mL": float(
            np.count_nonzero(
                모든단계[
                    "C_MIN_AREA_PASSED"
                ]
                &
                ~모든단계[
                    "D_VOLUME_LARGEST"
                ]
            )
            * voxel_ml
        ),

        "150_250합집합부피_mL": float(
            U150250.sum() * voxel_ml
        ),

        "전체합집합후보부피_mL": float(
            Uall.sum() * voxel_ml
        ),

        "기존250대비추가후보부피_mL": float(
            np.count_nonzero(
                Uall & ~I250
            ) * voxel_ml
        ),

        "최대Atlas누락단계": (
            최대손실단계["손실구분"]
        ),

        "최대Atlas누락단계부피_mL": (
            최대손실단계[
                "동맥Atlas누락부피_mL"
            ]
        ),

        "Geometry_Dynamic_전체Dice": Dice(
            G,
            D
        ),

        "합집합내Geometry_Dynamic_Dice": Dice(
            Uall & G,
            Uall & D
        ),

        "합집합내두관측후보교집합비율_pct": 비율(
            np.count_nonzero(
                Uall & G & D
            ),
            int(Uall.sum())
        ),

        "합집합내두관측후보모두외부비율_pct": 비율(
            np.count_nonzero(
                Uall & ~G & ~D
            ),
            int(Uall.sum())
        ),

        "관류분포검사수": len(
            관류분포결과
        ),

        "저신호정책비교수": len(
            저신호비교결과
        ),

        "생성NIfTI수": len(
            저장경로기록
        ),

        "QC이미지수": len(
            QC경로
        ),

        "QC경로": ";".join(QC경로),

        "최종뇌마스크확정": False,
        "실제CTP촬영범위확정": False,
        "최종관류정책확정": False,
        "환자자동제외": False,
        "DWI정답사용": False,

        "판정": (
            "REVIEW"
            if 재현성공 and 기존부피재현
            else "REPRODUCTION_MISMATCH"
        ),
    }

    return {
        "요약": summary,
        "단계별": 단계별결과,
        "단면": 단면결과,
        "재현": 재현검사결과,
        "손실": 손실원인결과,
        "영역": 영역비교결과,
        "관류": 관류분포결과,
        "저신호": 저신호비교결과,
        "저장": 저장경로기록,
    }


# =============================================================================
# 15. 환자별 실행
# =============================================================================

print("\n" + "=" * 90)
print("2부. 환자별 전처리 검사")
print("=" * 90)

전체결과 = []

진행기록 = []

처리오류 = []

for i, 환자 in enumerate(
    sorted(개발군),
    start=1
):

    print(
        f"\n[{i:02d}/71] {환자}",
        flush=True
    )

    try:

        결과 = 환자분석(
            환자
        )

        전체결과.append(
            결과
        )

        요약 = 결과["요약"]

        진행기록.append(
            요약
        )

        print(
            "  완료 | "
            f"기존후보 재현 {요약['기존후보완전재현']} | "
            f"최대누락단계 {요약['최대Atlas누락단계']}",
            flush=True
        )

    except Exception as e:

        처리오류.append({
            "환자": 환자,
            "오류내용": str(e),
            "traceback": traceback.format_exc(),
        })

        진행기록.append({
            "환자": 환자,
            "검사성공": False,
            "오류내용": str(e),
        })

        print(
            f"  오류: {e}",
            flush=True
        )

    finally:

        plt.close("all")
        gc.collect()

    CSV저장(
        진행기록,
        "05_환자별_검사결과_진행중.csv"
    )

    CSV저장(
        pd.DataFrame(
            처리오류,
            columns=[
                "환자",
                "오류내용",
                "traceback",
            ]
        ),
        "06_처리오류.csv"
    )


# =============================================================================
# 16. 결과 통합
# =============================================================================

if not 전체결과:

    raise RuntimeError(
        "성공한 환자 없음"
    )


def 통합(키):

    return pd.DataFrame([
        row
        for 결과 in 전체결과
        for row in 결과[키]
    ])


환자DF = pd.DataFrame([
    r["요약"]
    for r in 전체결과
])

단계DF = 통합("단계별")

단면DF = 통합("단면")

재현DF = 통합("재현")

손실DF = 통합("손실")

영역DF = 통합("영역")

관류DF = 통합("관류")

저신호DF = 통합("저신호")

저장DF = 통합("저장")

CSV저장(
    환자DF,
    "05_환자별_검사결과.csv"
)

CSV저장(
    재현DF,
    "07_기존독립후보_재현성검사.csv"
)

CSV저장(
    단면DF,
    "08_단면별_전처리손실추적.csv"
)

CSV저장(
    단계DF,
    "09_전처리단계별_공간비교.csv"
)

CSV저장(
    손실DF,
    "10_단계별_Atlas누락원인.csv"
)

CSV저장(
    영역DF,
    "11_대체분석영역_비교결과.csv"
)

CSV저장(
    관류DF,
    "12_관측후보내외부_관류값분포.csv"
)

CSV저장(
    저신호DF,
    "13_CBF_CBV_저신호정책비교.csv"
)

CSV저장(
    저장DF,
    "14_비교후보NIfTI_저장경로.csv"
)

CSV저장(
    영상접근기록,
    "15_실제영상접근기록.csv"
)


# =============================================================================
# 17. 단계별 분석 영역 손실 종합
# =============================================================================

단계요약 = []

for (
    기준,
    단계
), G in 단계DF.groupby(
    [
        "두개골기준",
        "후보종류",
    ]
):

    단계요약.append({
        "두개골기준": float(기준),

        "전처리단계": 단계,

        "환자수": G["환자"].nunique(),

        "평균후보부피_mL": 숫자(
            G["후보부피_mL"].mean()
        ),

        "중앙후보부피_mL": 숫자(
            G["후보부피_mL"].median()
        ),

        "최소후보부피_mL": 숫자(
            G["후보부피_mL"].min()
        ),

        "평균Atlas포함률_pct": 숫자(
            G["Atlas포함률_pct"].mean()
        ),

        "최소Atlas포함률_pct": 숫자(
            G["Atlas포함률_pct"].min()
        ),

        "평균AtlasDice": 숫자(
            G["Dice"].mean()
        ),
    })

단계요약DF = pd.DataFrame(
    단계요약
)

CSV저장(
    단계요약DF,
    "16_단계별공간손실_종합요약.csv"
)

손실요약 = (
    손실DF
    .groupby([
        "두개골기준",
        "손실구분",
    ])
    .agg(
        환자수=("환자", "nunique"),

        손실발생환자수=(
            "동맥Atlas누락voxel수",
            lambda x: int((x > 0).sum())
        ),

        누락부피합계_mL=(
            "동맥Atlas누락부피_mL",
            "sum"
        ),

        평균누락부피_mL=(
            "동맥Atlas누락부피_mL",
            "mean"
        ),

        평균Atlas누락비율_pct=(
            "전체동맥Atlas대비누락_pct",
            "mean"
        ),
    )
    .reset_index()
)

CSV저장(
    손실요약,
    "17_단계별누락원인_종합요약.csv"
)


# =============================================================================
# 18. 대체 분석 영역 비교 종합
# =============================================================================

영역요약 = (
    영역DF
    .groupby([
        "후보종류",
        "비교Atlas",
        "합집합에비교Atlas사용",
    ])
    .agg(
        환자수=("환자", "nunique"),

        평균후보부피_mL=(
            "후보부피_mL",
            "mean"
        ),

        중앙후보부피_mL=(
            "후보부피_mL",
            "median"
        ),

        평균Atlas포함률_pct=(
            "Atlas포함률_pct",
            "mean"
        ),

        최소Atlas포함률_pct=(
            "Atlas포함률_pct",
            "min"
        ),

        평균Dice=("Dice", "mean"),
    )
    .reset_index()
)

CSV저장(
    영역요약,
    "18_대체분석영역_종합요약.csv"
)


# =============================================================================
# 19. 관류값 관측 후보 내외부 비교 종합
# =============================================================================

관류요약 = (
    관류DF
    .groupby([
        "관류종류",
        "분석영역",
    ])
    .agg(
        환자수=("환자", "nunique"),

        영역존재환자수=(
            "전체voxel수",
            lambda x: int((x > 0).sum())
        ),

        전체voxel수=(
            "전체voxel수",
            "sum"
        ),

        P1유효voxel수=(
            "P1유효voxel수",
            "sum"
        ),

        평균P1유효비율_pct=(
            "P1유효비율_pct",
            "mean"
        ),

        평균0비율_pct=(
            "P1유효값중0비율_pct",
            "mean"
        ),

        평균음수비율_pct=(
            "P1유효값중음수비율_pct",
            "mean"
        ),

        전체Inf수=("Inf수", "sum"),

        극단값1000초과=(
            "절댓값1000초과",
            "sum"
        ),

        환자별중앙값의중앙값=(
            "P50",
            "median"
        ),
    )
    .reset_index()
)

CSV저장(
    관류요약,
    "19_관측후보별_관류값분포요약.csv"
)

# -------------------------------------------------------------------------
# 환자 내 paired 비교
# -------------------------------------------------------------------------

관측내외차이 = []

for (
    환자,
    지도종류
), G in 관류DF.groupby(
    ["환자", "관류종류"]
):

    G = G.set_index("분석영역")

    inside = G.loc[
        "UNION_ALL_BOTH_COVERAGE"
    ]

    outside = G.loc[
        "UNION_ALL_NEITHER_COVERAGE"
    ]

    if (
        inside["P1유효voxel수"] == 0

        or outside["P1유효voxel수"] == 0
    ):

        비교가능 = False

    else:

        비교가능 = True

    관측내외차이.append({
        "환자": 환자,

        "관류종류": 지도종류,

        "비교가능": 비교가능,

        "관측후보교집합_0비율_pct": 숫자(
            inside[
                "P1유효값중0비율_pct"
            ]
        ),

        "두관측후보외부_0비율_pct": 숫자(
            outside[
                "P1유효값중0비율_pct"
            ]
        ),

        "외부_내부_0비율차이_pctp": (
            숫자(
                outside[
                    "P1유효값중0비율_pct"
                ]
                -
                inside[
                    "P1유효값중0비율_pct"
                ]
            )
            if 비교가능
            else None
        ),

        "패딩값확정": False,

        "실제촬영범위확정": False,
    })

관측내외DF = pd.DataFrame(
    관측내외차이
)

CSV저장(
    관측내외DF,
    "20_관측후보내외부_환자별비교.csv"
)


# =============================================================================
# 20. CBF 및 CBV 저신호 정책 종합
# =============================================================================

저신호요약 = (
    저신호DF
    .groupby([
        "관류종류",
        "참조영역",
        "참조정책",
        "상대수준",
    ])
    .agg(
        환자수=("환자", "nunique"),

        평가가능환자수=(
            "평가가능",
            "sum"
        ),

        엄격미만후보0환자수=(
            "엄격미만후보voxel수",
            lambda x: int((x == 0).sum())
        ),

        임계값중앙값=(
            "임계값",
            "median"
        ),

        평균엄격미만후보비율_pct=(
            "엄격미만후보비율_pct",
            "mean"
        ),

        평균미만동일후보비율_pct=(
            "미만동일후보비율_pct",
            "mean"
        ),

        평균동률비율_pct=(
            "임계값동률비율_pct",
            "mean"
        ),
    )
    .reset_index()
)

CSV저장(
    저신호요약,
    "21_CBF_CBV_정책민감도_종합요약.csv"
)


# =============================================================================
# 21. 입력 자료 변경 검사
# =============================================================================

입력변경 = []

for 경로, row in 입력기록.items():

    stat = Path(경로).stat()

    if (
        stat.st_size
        != row["파일크기_bytes"]

        or stat.st_mtime_ns
        != row["수정시간_ns"]
    ):

        입력변경.append({
            "경로": 경로,
            "변경종류": "IMAGE_STAT_CHANGED",
        })

for 경로, 기존해시 in (
    메타데이터해시.items()
):

    if SHA256(경로) != 기존해시:

        입력변경.append({
            "경로": 경로,
            "변경종류": "METADATA_HASH_CHANGED",
        })

for row in 코드파일기록:

    if SHA256(
        row["파일경로"]
    ) != row["SHA256"]:

        입력변경.append({
            "경로": row["파일경로"],
            "변경종류": "SOURCE_CODE_HASH_CHANGED",
        })

CSV저장(
    pd.DataFrame(
        입력변경,
        columns=[
            "경로",
            "변경종류",
        ]
    ),
    "22_입력자료변경검사.csv"
)

CSV저장(
    list(입력기록.values()),
    "23_영상입력_재현성기록.csv"
)

JSON저장(
    메타데이터해시,
    "24_메타데이터_SHA256.json"
)


# =============================================================================
# 22. 주요 환자 우선 검토표
# =============================================================================

우선표 = 환자DF.copy()

우선표["기존우선검토대상"] = (
    우선표["환자"].isin(
        우선검토환자
    )
)

우선표["Atlas포함률80미만"] = (
    우선표[
        "기존250동맥Atlas포함률_pct"
    ] < 80.0
)

우선표 = 우선표.sort_values(
    [
        "기존우선검토대상",
        "기존250동맥Atlas포함률_pct",
    ],
    ascending=[False, True]
)

CSV저장(
    우선표,
    "25_전처리재설계_우선검토환자.csv"
)


# =============================================================================
# 23. 전처리 구성요소별 정책 정의
# =============================================================================

# 아래 정책은 최종 승인된 전처리가 아니라
# 후속 연구를 위한 재설계 제안입니다.

정책표 = [
    {
        "구성요소": "환자코호트",
        "조치": "KEEP",
        "근거": "기존 개발군 및 보관군 분리 유지",
        "최종확정": True,
    },

    {
        "구성요소": "기존교차검증Fold",
        "조치": "KEEP_VERIFY",
        "근거": "동일 환자 분할 유지, 실제 Fold 재현 필요",
        "최종확정": False,
    },

    {
        "구성요소": "원본의료영상",
        "조치": "KEEP",
        "근거": "원본 영상 변경 금지",
        "최종확정": True,
    },

    {
        "구성요소": "영상정합",
        "조치": "KEEP_REVIEW",
        "근거": "격자 일치는 실제 해부학적 정합 보장이 아님",
        "최종확정": False,
    },

    {
        "구성요소": "독립두개강분석후보",
        "조치": "REPLACE",
        "근거": "일부 환자에서 공간 누락 확인",
        "최종확정": False,
    },

    {
        "구성요소": "Atlas",
        "조치": "KEEP_AS_FEATURE",
        "근거": "해부학적 특징으로 활용하고 강제 제외 금지",
        "최종확정": False,
    },

    {
        "구성요소": "합집합분석후보",
        "조치": "COMPARISON_ONLY",
        "근거": "전체 뇌 분할 정답으로 검증되지 않음",
        "최종확정": False,
    },

    {
        "구성요소": "P1수치적유효성",
        "조치": "KEEP_PROVISIONAL",
        "근거": "비유한값 및 특수값 제외용 잠정 정책",
        "최종확정": False,
    },

    {
        "구성요소": "CTP관측범위",
        "조치": "REDESIGN",
        "근거": "수치적 유효성과 실제 관측 가능성 구분",
        "최종확정": False,
    },

    {
        "구성요소": "관류지도0값",
        "조치": "SENSITIVITY_ANALYSIS",
        "근거": "실제 신호와 패딩 가능성 모두 존재",
        "최종확정": False,
    },

    {
        "구성요소": "관류지도정규화",
        "조치": "REBUILD",
        "근거": "학습 Fold 내부 강건한 정규화 비교",
        "최종확정": False,
    },

    {
        "구성요소": "ROI특징",
        "조치": "REEXTRACT_IF_AFFECTED",
        "근거": "변경된 전처리에 영향을 받은 특징 재추출",
        "최종확정": False,
    },

    {
        "구성요소": "Voxel_Patch데이터",
        "조치": "REBUILD",
        "근거": "새로운 입력 정책으로 데이터 재구축",
        "최종확정": False,
    },

    {
        "구성요소": "기존학습모델",
        "조치": "KEEP_AS_BASELINE",
        "근거": "동일 조건 비교 가능 여부 확인 후 활용",
        "최종확정": False,
    },

    {
        "구성요소": "최종예측모델",
        "조치": "RETRAIN",
        "근거": "개선된 전처리 후 모델 재학습",
        "최종확정": False,
    },
]

CSV저장(
    정책표,
    "26_전처리구성요소별_재설계정책.csv"
)


# =============================================================================
# 24. 결과 일관성 및 진행 조건 검사
# =============================================================================

성공환자집합 = set(
    환자DF["환자"]
)

접근환자집합 = {
    r["환자"]
    for r in 영상접근기록
}

보관군접근수 = len(
    접근환자집합 & 보관군
)

금지영상접근수 = sum(
    r["역할"] not in 허용역할
    for r in 영상접근기록
)

출력존재 = all(
    Path(p).is_file()
    for p in 저장DF["경로"]
)

출력역할중복 = bool(
    저장DF.duplicated(
        ["환자", "후보종류"]
    ).any()
)

기대관류조합 = {
    (m, r)

    for m in 관류종류목록

    for r in [
        "ORIGINAL_250",
        "UNION_ALL",
        "UNION_ALL_BOTH_COVERAGE",
        "UNION_ALL_GEOMETRY_ONLY",
        "UNION_ALL_DYNAMIC_ONLY",
        "UNION_ALL_NEITHER_COVERAGE",
    ]
}

관류조합일치 = True

for 환자, G in 관류DF.groupby("환자"):

    actual = set(
        zip(
            G["관류종류"],
            G["분석영역"]
        )
    )

    if (
        actual != 기대관류조합

        or len(G) != len(기대관류조합)
    ):

        관류조합일치 = False

진행조건 = [
    {
        "검증조건": "개발군71명검사완료",
        "충족": 성공환자집합 == 개발군,
        "필수": True,
    },

    {
        "검증조건": "실행오류없음",
        "충족": len(처리오류) == 0,
        "필수": True,
    },

    {
        "검증조건": "기존독립후보142개완전재현",
        "충족": (
            len(재현DF) == 142
            and bool(재현DF["완전재현"].all())
        ),
        "필수": True,
    },

    {
        "검증조건": "기존환자별후보부피재현",
        "충족": bool(
            환자DF["기존부피재현"].all()
        ),
        "필수": True,
    },

    {
        "검증조건": "보관군영상접근없음",
        "충족": 보관군접근수 == 0,
        "필수": True,
    },

    {
        "검증조건": "금지영상접근없음",
        "충족": 금지영상접근수 == 0,
        "필수": True,
    },

    {
        "검증조건": "환자별관류조합일치",
        "충족": 관류조합일치,
        "필수": True,
    },

    {
        "검증조건": "관류분포1704행",
        "충족": len(관류DF) == 1704,
        "필수": True,
    },

    {
        "검증조건": "저신호정책비교2556행",
        "충족": len(저신호DF) == 2556,
        "필수": True,
    },

    {
        "검증조건": "비교NIfTI284개",
        "충족": (
            len(저장DF) == 284
            and 출력존재
            and not 출력역할중복
        ),
        "필수": True,
    },

    {
        "검증조건": "우선환자QC21개",
        "충족": int(
            환자DF["QC이미지수"].sum()
        ) == 21,
        "필수": True,
    },

    {
        "검증조건": "입력자료변경없음",
        "충족": len(입력변경) == 0,
        "필수": True,
    },

    {
        "검증조건": "기존실행코드후보확보",
        "충족": (
            len(코드파일기록) > 0
        ),
        "필수": False,
    },

    {
        "검증조건": "기존모델실제전처리계보확정",
        "충족": False,
        "필수": False,
    },

    {
        "검증조건": "독립뇌분할방법최종확정",
        "충족": False,
        "필수": False,
    },

    {
        "검증조건": "실제CTP촬영범위확정",
        "충족": False,
        "필수": False,
    },

    {
        "검증조건": "최종관류값처리정책확정",
        "충족": False,
        "필수": False,
    },
]

for row in 진행조건:

    row["판정"] = (
        "PASS"
        if row["충족"]
        else (
            "FAIL"
            if row["필수"]
            else "REVIEW"
        )
    )

필수조건충족 = all(
    row["충족"]

    for row in 진행조건

    if row["필수"]
)

CSV저장(
    진행조건,
    "27_STEP27_90B_진행조건검증.csv"
)


# =============================================================================
# 25. 후속 전처리 재설계 정책
# =============================================================================

후속정책 = {
    "연구단계": "27-90A",

    "기존연구보존": True,

    "환자분할유지": True,

    "원본영상변경": False,

    "기존모델실제전처리계보확정": False,

    "brain_analysis_domain": {

        "기존250마스크최종사용": False,

        "기존150마스크최종사용": False,

        "합집합후보최종사용": False,

        "Atlas강제제외금지": True,

        "검증된CT뇌추출방법우선검토": True,

        "DWI정답기반마스크수정금지": True,
    },

    "perfusion_observation": {

        "P1수치적유효성유지": True,

        "P1을실제촬영범위로해석금지": True,

        "Geometry확정촬영범위사용": False,

        "Dynamic확정촬영범위사용": False,

        "두관측후보불일치별도관리": True,

        "관측후보외부를정상조직으로처리금지": True,

        "관류정보부족을환자제외근거로사용금지": True,
    },

    "normalization": {

        "학습Fold내부기준적합": True,

        "전체개발군정규화기준적합후CV금지": True,

        "RobustScaling비교": True,

        "Winsorization비교": True,

        "MTT포함제외비교": True,

        "임상적단위미확정상태의절대임계값금지": True,
    },

    "STEP27_90B": {

        "뇌추출방법검토": True,

        "새로운뇌후보생성및검증": True,

        "원본영상보존": True,

        "보관군접근허용": False,

        "최종병변정답기반방법튜닝": False,
    },

    "STEP27_90C": {

        "관류지도별유효성관리": True,

        "수치유효성및관측후보분리": True,

        "전처리정규화비교": True,
    },

    "STEP27_91": {

        "전체정답병변분모유지": True,

        "후보외부병변별도보고": True,

        "동일조건전처리비교": True,

        "후보부피보정비교": True,

        "보관군접근허용": False,
    },

    "최종모델학습승인": False,

    "팀원데이터통합": False,

    "팀원모델통합": False,
}

JSON저장(
    후속정책,
    "28_후속전처리_재설계정책.json"
)


# =============================================================================
# 26. 실험 설정 및 재현성 정보
# =============================================================================

실험설정 = {
    "코드버전": 코드버전,

    "실행코드경로": str(
        Path(__file__).resolve()
    ),

    "실행코드_SHA256": SHA256(
        Path(__file__)
    ),

    "사용한STEP27_90": str(
        이전90폴더
    ),

    "개발군수": len(개발군),
    "보관군수": len(보관군),

    "두개골기준목록": 두개골기준목록,

    "Closing_mm": Closing_mm,

    "최소단면면적_mm2": (
        최소단면면적_mm2
    ),

    "최소참조voxel수": 최소참조voxel수,

    "P1특수제외값": 특수값,

    "코드탐색루트": [
        str(p)
        for p in 코드탐색루트
    ],

    "우선검토환자": sorted(
        우선검토환자
    ),

    "원본영상수정": False,

    "추적DWI사용": False,

    "추적ADC사용": False,

    "최종병변정답사용": False,

    "모델학습": False,

    "팀원모델통합": False,
}

JSON저장(
    실험설정,
    "29_실험설정.json"
)


# =============================================================================
# 27. 최종 검증 결과
# =============================================================================

최종요약 = {
    "코드버전": 코드버전,

    "개발군수": len(개발군),
    "보관군수": len(보관군),

    "사용한STEP27_90": str(
        이전90폴더
    ),

    "기존코드탐색폴더수": len(
        코드탐색루트
    ),

    "기존코드탐색파일수": len(
        코드목록
    ),

    "기존코드읽기성공수": len(
        코드파일기록
    ),

    "전처리관련코드발견수": len(
        코드발견DF
    ),

    "코드검색오류수": len(
        코드검색오류
    ),

    "기존모델실제전처리계보확정": False,

    "검사성공환자수": len(
        성공환자집합
    ),

    "검사오류환자수": len(
        처리오류
    ),

    "기존독립후보검사수": len(
        재현DF
    ),

    "기존독립후보완전재현수": int(
        재현DF["완전재현"].sum()
    ),

    "기존후보재현불일치수": int(
        (
            ~재현DF["완전재현"]
        ).sum()
    ),

    "기존부피재현불일치환자수": int(
        (
            ~환자DF["기존부피재현"]
        ).sum()
    ),

    "단면별손실추적행수": len(
        단면DF
    ),

    "단계별분석행수": len(
        단계DF
    ),

    "단계별누락원인행수": len(
        손실DF
    ),

    "대체영역비교행수": len(
        영역DF
    ),

    "관류분포검사행수": len(
        관류DF
    ),

    "저신호정책비교행수": len(
        저신호DF
    ),

    "관측내외환자별비교행수": len(
        관측내외DF
    ),

    "기존250후보평균부피_mL": 숫자(
        환자DF[
            "기존250후보부피_mL"
        ].mean()
    ),

    "3D최대선택전평균부피_mL": 숫자(
        환자DF[
            "3D최대선택전부피_mL"
        ].mean()
    ),

    "3D최대선택평균제거부피_mL": 숫자(
        환자DF[
            "3D최대선택제거부피_mL"
        ].mean()
    ),

    "전체합집합후보평균부피_mL": 숫자(
        환자DF[
            "전체합집합후보부피_mL"
        ].mean()
    ),

    "기존250대비평균추가후보부피_mL": 숫자(
        환자DF[
            "기존250대비추가후보부피_mL"
        ].mean()
    ),

    "기존250동맥Atlas포함률80미만환자수": int(
        (
            환자DF[
                "기존250동맥Atlas포함률_pct"
            ] < 80.0
        ).sum()
    ),

    "생성비교후보NIfTI수": len(
        저장DF
    ),

    "QC이미지수": int(
        환자DF["QC이미지수"].sum()
    ),

    "입력자료변경건수": len(
        입력변경
    ),

    "보관군영상접근수": 보관군접근수,

    "금지영상접근수": 금지영상접근수,

    "추적DWI사용": False,

    "추적ADC사용": False,

    "최종병변정답사용": False,

    "실제뇌분할정확성확정": False,

    "실제CTP촬영범위확정": False,

    "기존모델성능저하원인확정": False,

    "최종전처리정책확정": False,

    "환자자동제외수": 0,

    "원본영상수정": False,

    "모델학습": False,

    "팀원모델통합": False,

    "필수조건충족": 필수조건충족,

    "STEP27_90B후보개발가능": (
        필수조건충족
    ),

    "최종모델학습승인": False,

    "종합판정": (
        "PASS_FOR_PREPROCESSING_REDESIGN"

        if 필수조건충족

        else "HOLD"
    ),
}

JSON저장(
    최종요약,
    "30_최종검증요약.json"
)


# =============================================================================
# 28. 최종 결과 출력
# =============================================================================

print("\n" + "=" * 90)
print("기존 전처리 코드 요약")
print("=" * 90)

print(
    코드연산요약.to_string(
        index=False
    )
)

print("\n" + "=" * 90)
print("전처리 단계별 비교")
print("=" * 90)

print(
    단계요약DF.round(5).to_string(
        index=False
    )
)

print("\n" + "=" * 90)
print("단계별 Atlas 누락")
print("=" * 90)

print(
    손실요약.round(5).to_string(
        index=False
    )
)

print("\n" + "=" * 90)
print("대체 분석 영역 비교")
print("=" * 90)

print(
    영역요약.round(5).to_string(
        index=False
    )
)

print("\n" + "=" * 90)
print("관류 관측 범위 후보 비교")
print("=" * 90)

print(
    관류요약.round(5).to_string(
        index=False
    )
)

print("\n" + "=" * 90)
print("우선 검토 환자")
print("=" * 90)

print(
    우선표.loc[
        우선표["기존우선검토대상"],

        [
            "환자",
            "기존250후보부피_mL",
            "3D최대선택전부피_mL",
            "3D최대선택제거부피_mL",
            "전체합집합후보부피_mL",
            "최대Atlas누락단계",
        ]
    ].round(5).to_string(
        index=False
    )
)

print("\n" + "=" * 90)
print("27-90B 진행 조건")
print("=" * 90)

print(
    pd.DataFrame(
        진행조건
    ).to_string(
        index=False
    )
)

print("\n" + "=" * 90)
print("27-90A 최종 검증 요약")
print("=" * 90)

print(
    json.dumps(
        최종요약,
        ensure_ascii=False,
        indent=2
    )
)

print("\n저장 위치:", 저장폴더)

print(
    "\n주의 1: 코드 검색 결과는 "
    "실제 과거 모델의 실행 계보를 "
    "확정하지 않습니다."
)

print(
    "주의 2: Atlas 기반 누락량은 "
    "실제 뇌 조직 손실량과 동일하지 않습니다."
)

print(
    "주의 3: Atlas 합집합의 높은 포함률은 "
    "구조적으로 보장되는 결과이며 "
    "뇌 분할 정확도를 의미하지 않습니다."
)

print(
    "주의 4: Geometry와 Dynamic은 "
    "실제 CTP 촬영 범위의 후보입니다."
)

print(
    "주의 5: CBF 및 CBV 0값은 "
    "패딩 또는 실제 신호로 확정하지 않습니다."
)

print(
    "주의 6: 기존 의료영상과 "
    "기존 연구 결과는 수정하지 않았습니다."
)

print(
    "주의 7: 최종 DWI 병변 정답 및 "
    "보관군 영상은 사용하지 않았습니다."
)

print(
    "주의 8: 최종 뇌 추출 방법 및 "
    "관류 전처리 정책은 아직 확정되지 않았습니다."
)

if not 필수조건충족:

    raise RuntimeError(
        "STEP 27-90A 필수 진행 조건 미충족"
    )

