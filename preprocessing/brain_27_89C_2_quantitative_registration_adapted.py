# =============================================================================
# STEP 27-89C-2
# QUANTITATIVE AND VISUAL ANATOMICAL REGISTRATION AUDIT
# =============================================================================

from pathlib import Path
from datetime import datetime
from itertools import product
import hashlib
import json
import re
import traceback
import gc
import os

import numpy as np
import pandas as pd
import nibabel as nib

from scipy import ndimage
from scipy.stats import mannwhitneyu

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

if "Malgun Gothic" in font_manager.get_font_names():
    plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False})

try:
    import SimpleITK as sitk
except ImportError:
    sitk = None

try:
    import h5py
except ImportError:
    h5py = None


# =============================================================================
# 1. 기본 설정
# =============================================================================

데이터루트 = Path(r"D:\Brain(Dataset)\Brain")

기준폴더 = 데이터루트 / (
    r"ISLES24_outputs_v7\atlas_batch\20261105_231601"
)

기준폴더 = Path(os.environ.get("BRAIN_27_89C2_AUDIT_ROOT", str(기준폴더)))
C1기본폴더 = 기준폴더 / "27_89C_1_source_provenance_audit_20261130_135606_130805"

분할파일 = 기준폴더 / (
    r"27_25_exploratory_baseline_20261115_042915_671523"
    r"\27_25_patient_split.csv"
)

영상목록파일 = 기준폴더 / "27_89_ctp_audit_manifest.csv"

저장폴더 = 기준폴더 / (
    f"27_89C_2_quantitative_registration_audit_"
    f"{datetime.now():%Y%m%d_%H%M%S_%f}"
)

QC폴더 = 저장폴더 / "anatomical_QC"
CTP_QC폴더 = 저장폴더 / "CTP_QC"

SEED = 42
AFFINE_ATOL = 1e-4

# 정합 비교에 사용할 최대 표본 수
최대정합표본수 = 60000

# CTP 대표 프레임 비교 표본 수
최대CTP표본수 = 30000

# 인위적인 위치 이동 거리
이동거리_mm = [2.0, 5.0]

# MI 및 NMI 계산 시 histogram bin 수
HIST_BINS = 64

# 아래 기준은 임상적 합격 기준이 아닌
# 추가 시각검토 대상을 선정하는 탐색 기준입니다.
NMI개선경고 = 0.01

# 병변 주변 비교 영역의 거리
병변주변거리_mm = 5.0

# 모든 환자의 추가 QC 이미지 생성 여부
전체추가QC = False

# 원본-정합 CTP 대표 프레임 비교 여부
CTP대표프레임검증 = True

우선검토환자 = {
    "sub-stroke0001": "대표 비교 환자",
    "sub-stroke0004": "촬영 범위 후보 포함률 낮음",
    "sub-stroke0008": "촬영 범위 후보 포함률 매우 낮음",
    "sub-stroke0010": "Geometry-Dynamic 불일치",
    "sub-stroke0012": "촬영 범위 후보 포함률 낮음",
    "sub-stroke0036": "Geometry-Dynamic 불일치",
    "sub-stroke0037": "Geometry-Dynamic Dice 0.2563",
    "sub-stroke0074": "촬영 범위 후보 간 차이",
    "sub-stroke0094": "병변 후보 포함률 0%",
    "sub-stroke0113": "MTT Inf 집중",
    "sub-stroke0187": "MTT Inf 다수",
}

print("=" * 90)
print("STEP 27-89C-2. QUANTITATIVE REGISTRATION AUDIT")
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


def CSV저장(자료, 파일명):

    DF = (
        자료
        if isinstance(자료, pd.DataFrame)
        else pd.DataFrame(자료)
    )

    DF.to_csv(
        저장폴더 / 파일명,
        encoding="utf-8-sig",
        index=False
    )


def JSON저장(자료, 파일명):

    with (저장폴더 / 파일명).open(
        "w", encoding="utf-8"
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


def 유한숫자(값):

    try:

        값 = float(값)

        return 값 if np.isfinite(값) else None

    except (TypeError, ValueError):

        return None


def 안전비율(분자, 분모):

    return (
        float(분자 / 분모)
        if 분모 > 0
        else None
    )


def 환자ID검증(경로, 환자):

    발견ID = set(
        re.findall(
            r"sub-stroke\d+(?!\d)",
            str(Path(경로).resolve()).lower()
        )
    )

    if 환자 not in 개발군:

        raise ValueError("개발군 외 영상 접근 차단")

    if 발견ID != {환자}:

        raise ValueError(
            f"환자 ID 불일치: {환자} / {경로}"
        )


def 영상읽기(
    경로,
    환자,
    허용차원=(3,)
):

    환자ID검증(경로, 환자)

    경로 = Path(경로)

    if not 경로.is_file():

        raise FileNotFoundError(경로)

    영상 = nib.load(str(경로))

    if len(영상.shape) not in 허용차원:

        raise ValueError(
            f"영상 차원 오류: {영상.shape}"
        )

    if not np.isfinite(영상.affine).all():

        raise ValueError("Affine 비유한값")

    if abs(
        np.linalg.det(영상.affine[:3, :3])
    ) < 1e-8:

        raise ValueError("Affine 역행렬 계산 불가")

    return 영상


def 배열읽기(영상):

    return 영상.get_fdata(
        dtype=np.float32,
        caching="unchanged"
    )


def 동일격자(A, B):

    return bool(
        A.shape[:3] == B.shape[:3]
        and np.allclose(
            A.affine,
            B.affine,
            atol=AFFINE_ATOL,
            rtol=0
        )
    )


def 이진마스크검증(배열, 이름):

    if not np.isfinite(배열).all():

        raise ValueError(
            f"{이름}: 비유한값"
        )

    if not np.all(
        (배열 == 0) | (배열 == 1)
    ):

        raise ValueError(
            f"{이름}: 0/1 이외의 값"
        )

    return 배열.astype(bool)


def Atlas검증(배열, 이름):

    if not np.isfinite(배열).all():

        raise ValueError(
            f"{이름}: 비유한값"
        )

    if (
        (배열 < 0).any()
        or not np.allclose(
            배열,
            np.rint(배열),
            atol=1e-5,
            rtol=0
        )
    ):

        raise ValueError(
            f"{이름}: 비정상 라벨"
        )

    결과 = np.rint(배열).astype(np.int32)

    if not (결과 > 0).any():

        raise ValueError(f"{이름}: 빈 Atlas")

    return 결과


def 안전상관(A, B):

    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)

    선택 = np.isfinite(A) & np.isfinite(B)

    A = A[선택]
    B = B[선택]

    if (
        len(A) < 100
        or np.std(A) == 0
        or np.std(B) == 0
    ):

        return None

    return 유한숫자(
        np.corrcoef(A, B)[0, 1]
    )


# =============================================================================
# 3. 개발군 및 보관군 검증
# =============================================================================

for 경로 in (분할파일, 영상목록파일):
    if not 경로.is_file():
        raise FileNotFoundError(f"필수 입력표를 찾지 못했습니다. {경로}")

분할표 = CSV읽기(분할파일)
if not {"subject", "split"} <= set(분할표.columns):
    raise ValueError(f"환자 분할표의 필수 열을 확인하세요. {분할파일}")

if 분할표["subject"].duplicated().any():

    raise ValueError("환자 분할표 중복")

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

if len(개발군) != 71 or len(보관군) != 18:

    raise ValueError("환자 구성 불일치")

if 개발군 & 보관군:

    raise ValueError("개발군-보관군 중복")

영상목록 = CSV읽기(영상목록파일)
if "subject" not in 영상목록.columns:
    raise ValueError(f"영상 목록에 subject 열이 필요합니다. {영상목록파일}")

if (
    영상목록["subject"].duplicated().any()
    or set(영상목록["subject"]) != 개발군
):

    raise ValueError("영상 목록 환자 구성 불일치")

영상목록 = 영상목록.set_index("subject")

print(f"개발군: {len(개발군)}명")
print(f"보관군: {len(보관군)}명")
print("개발군-보관군 중복: 0명")


# =============================================================================
# 4. 이전 단계 결과 연결
# =============================================================================

def 이전결과폴더검색(
    패턴,
    요약파일명,
    필수파일명,
    검증함수
):

    # 실제 확인한 C-1 실행을 우선하고 환자 구성이 같은 완료 폴더만 연결합니다.
    후보 = dict.fromkeys([C1기본폴더, *sorted(기준폴더.glob(패턴), reverse=True)])
    오류목록 = []
    for 폴더 in 후보:
        요약경로 = 폴더 / 요약파일명
        try:
            for 파일 in (요약경로, *(폴더 / 이름 for 이름 in 필수파일명)):
                if not 파일.is_file():
                    raise FileNotFoundError(파일)
            with 요약경로.open(encoding="utf-8-sig") as f:
                요약 = json.load(f)
            if not (
                요약.get("개발군수") == len(개발군)
                and 요약.get("보관군수") == len(보관군)
                and 검증함수(요약)
            ):
                raise ValueError("이전 실행의 완료 상태 또는 환자 수가 다릅니다.")
            환자표 = CSV읽기(폴더 / "17_환자별_원본자료확보가능성.csv")
            if ("환자" not in 환자표.columns or 환자표["환자"].duplicated().any()
                    or set(환자표["환자"]) != 개발군):
                raise ValueError("이전 실행의 개발군 환자 ID가 다릅니다.")
        except (OSError, ValueError, pd.errors.ParserError) as 오류:
            오류목록.append(f"{폴더.name} | {오류}")
            continue
        return 폴더
    raise FileNotFoundError("연결 가능한 27-89C-1 결과가 없습니다.\n" + "\n".join(오류목록))


def 기록된결과폴더(요약, 열, 필수파일):
    # 기준 폴더가 이동된 경우 동일 실행 폴더명만 복구 대상으로 사용합니다.
    값 = 요약.get(열)
    if not isinstance(값, str) or not 값.strip():
        raise ValueError(f"상위 실행 요약에 {열} 값이 없습니다.")
    원경로 = Path(값)
    for 후보 in (원경로, 기준폴더 / 원경로.name):
        if all((후보 / 파일명).is_file() for 파일명 in 필수파일):
            return 후보
    raise FileNotFoundError(f"{열}를 연결하지 못했습니다. {원경로}")


이전C1폴더 = 이전결과폴더검색(
    "27_89C_1_source_provenance_audit_*",
    "23_최종검증요약.json",
    [
        "09_영상후보_NIfTI헤더검증.csv",
        "02_정합변환_파일후보.csv",
        "17_환자별_원본자료확보가능성.csv",
    ],
    lambda d: (
        d.get("처리오류건수") == 0
        and d.get("보관군영상헤더접근수") == 0
    )
)

# C-1에서 실제 사용한 C 결과를 그대로 연결합니다.

with (
    이전C1폴더 / "23_최종검증요약.json"
).open(encoding="utf-8") as f:

    C1요약 = json.load(f)

이전C폴더 = 기록된결과폴더(
    C1요약, "사용한27_89C결과폴더", ("01_환자별_영상경로검증.csv", "19_최종검증요약.json"),
)

이전C경로파일 = 이전C폴더 / (
    "01_환자별_영상경로검증.csv"
)

이전C경로표 = CSV읽기(이전C경로파일)
필수경로열 = ("CT", "CTA", "정합DWI", "정합병변", "동맥Atlas", "BrainnetomeAtlas")
누락열 = {"환자", *필수경로열, "원본CTP", "정합CTP"} - set(이전C경로표.columns)
if 누락열:
    raise ValueError(f"27-89C 영상표 필수 열 누락: {sorted(누락열)}")

if (
    이전C경로표["환자"].duplicated().any()
    or set(이전C경로표["환자"]) != 개발군
):

    raise ValueError("27-89C 환자 구성 불일치")

for 행 in 이전C경로표.to_dict("records"):
    for 역할 in 필수경로열:
        경로 = Path(행[역할])
        if not 경로.is_file():
            raise FileNotFoundError(f"{행['환자']} | {역할} | {경로}")
        환자ID검증(경로, 행["환자"])

이전C경로표 = 이전C경로표.set_index("환자")

with (
    이전C폴더 / "19_최종검증요약.json"
).open(encoding="utf-8") as f:

    C요약 = json.load(f)

이전B폴더 = 기록된결과폴더(
    C요약, "사용한27_89B결과폴더", ("09_후보마스크_저장경로.csv",),
)

후보마스크파일 = 이전B폴더 / (
    "09_후보마스크_저장경로.csv"
)

후보마스크표 = CSV읽기(후보마스크파일)
if not {"환자", "후보마스크", "경로"} <= set(후보마스크표.columns):
    raise ValueError(f"27-89B 경로표 필수 열 확인 필요 | {후보마스크파일}")

if 후보마스크표.duplicated(
    ["환자", "후보마스크"]
).any():

    raise ValueError("CTP 후보 마스크 중복")

if set(후보마스크표["환자"]) != 개발군:

    raise ValueError("27-89B 환자 구성 불일치")

후보마스크표 = 후보마스크표.set_index(
    ["환자", "후보마스크"]
)

헤더후보표 = CSV읽기(
    이전C1폴더 /
    "09_영상후보_NIfTI헤더검증.csv"
)

변환후보표 = CSV읽기(
    이전C1폴더 /
    "02_정합변환_파일후보.csv"
)

for 표, 열, 이름 in (
    (헤더후보표, {"환자", "영상종류", "헤더검사성공", "CT격자일치", "경로"}, "영상 헤더 후보표"),
    (변환후보표, {"환자", "경로"}, "정합변환 후보표"),
):
    if not 열 <= set(표.columns):
        raise ValueError(f"{이름} 필수 열 누락: {sorted(열 - set(표.columns))}")
    if set(표["환자"]) - (개발군 | {""}):
        raise ValueError(f"{이름}에 개발군 외 환자가 있습니다.")

저장폴더.mkdir(exist_ok=False)
QC폴더.mkdir()
CTP_QC폴더.mkdir()
print(f"결과 저장 위치: {저장폴더}", flush=True)
print("\n연결한 이전 연구 결과")
print("27-89B:", 이전B폴더)
print("27-89C:", 이전C폴더)
print("27-89C-1:", 이전C1폴더)


# =============================================================================
# 5. ADC 및 NCCT-MNI 변환 경로 연결
# =============================================================================

ADC경로 = {}
변환경로 = {}
경로검증결과 = []


def 참값(값):

    return str(값).strip().lower() in {
        "true", "1", "yes"
    }


for 환자 in sorted(개발군):

    row = 이전C경로표.loc[환자]

    환자헤더 = 헤더후보표.loc[
        헤더후보표["환자"] == 환자
    ]

    ADC후보 = 환자헤더.loc[
        (
            환자헤더["영상종류"] == "ADC후보"
        )
        &
        환자헤더["헤더검사성공"].map(참값)
        &
        환자헤더["CT격자일치"].map(참값)
    ]

    ADC후보목록 = sorted(
        set(ADC후보["경로"])
    )

    # 복수 후보가 발견되면 임의 선택하지 않습니다.

    if len(ADC후보목록) == 1:

        경로 = ADC후보목록[0]

        환자ID검증(경로, 환자)

        if Path(경로).is_file():

            ADC경로[환자] = 경로

    환자변환 = 변환후보표.loc[
        변환후보표["환자"] == 환자
    ]

    H5후보 = sorted(set(
        p for p in 환자변환["경로"]
        if Path(p).name.lower() ==
        "ncct_to_mni_affine.h5"
    ))

    if len(H5후보) == 1:

        경로 = H5후보[0]

        환자ID검증(경로, 환자)

        if Path(경로).is_file():

            변환경로[환자] = 경로

    경로검증결과.append({
        "환자": 환자,
        "CT": row["CT"],
        "CTA": row["CTA"],
        "DWI": row["정합DWI"],
        "DWI_MASK": row["정합병변"],
        "ADC": ADC경로.get(환자, ""),
        "동맥Atlas": row["동맥Atlas"],
        "BrainnetomeAtlas": row["BrainnetomeAtlas"],
        "원본CTP": row["원본CTP"],
        "정합CTP": row["정합CTP"],
        "NCCT_MNI_H5": 변환경로.get(환자, ""),
        "ADC후보수": len(ADC후보목록),
        "NCCT_MNI_Affine후보수": len(H5후보),
    })

경로표 = pd.DataFrame(
    경로검증결과
).set_index("환자")

CSV저장(
    경로검증결과,
    "01_공통영상_경로검증.csv"
)

print("\nADC 확보:", len(ADC경로), "/71명")
print("NCCT-MNI Affine 확보:", len(변환경로), "/71명")


# =============================================================================
# 6. 공간정보 및 표본 생성
# =============================================================================

def 공간정보검사(
    환자,
    역할,
    영상,
    CT영상
):

    qform, qcode = 영상.get_qform(coded=True)
    sform, scode = 영상.get_sform(coded=True)

    일치 = None

    if qcode > 0 and scode > 0:

        일치 = bool(
            np.allclose(
                qform,
                sform,
                atol=1e-3,
                rtol=0
            )
        )

    return {
        "환자": 환자,
        "영상역할": 역할,
        "shape": str(영상.shape),
        "orientation": "".join(
            nib.aff2axcodes(영상.affine)
        ),
        "spacing": str(
            영상.header.get_zooms()
        ),
        "공간단위": 영상.header.get_xyzt_units()[0],
        "qform_code": int(qcode),
        "sform_code": int(scode),
        "qform_sform일치": 일치,
        "CT격자일치": 동일격자(
            영상, CT영상
        ),
    }


def 마스크표본추출(
    마스크,
    최대수,
    seed
):

    rng = np.random.default_rng(seed)

    indices = np.flatnonzero(마스크)

    if len(indices) > 최대수:

        indices = rng.choice(
            indices,
            size=최대수,
            replace=False
        )

    return np.column_stack(
        np.unravel_index(
            indices,
            마스크.shape
        )
    ).astype(np.float64)


def 좌표값추출(
    배열,
    좌표,
    order=1
):

    return ndimage.map_coordinates(
        배열,
        좌표.T,
        order=order,
        mode="constant",
        cval=np.nan,
        prefilter=False
    )


# =============================================================================
# 7. Mutual Information / Normalized Mutual Information
# =============================================================================

def histogram범위(값):

    값 = 값[np.isfinite(값)]

    if 값.size < 100:

        return None

    lo, hi = np.percentile(
        값,
        [0.5, 99.5]
    )

    if hi <= lo:

        return None

    return float(lo), float(hi)


def Entropy(prob):

    prob = np.asarray(
        prob,
        dtype=np.float64
    )

    prob = prob[prob > 0]

    return float(
        -np.sum(prob * np.log(prob))
    )


def MI_NMI(
    A,
    B,
    범위A,
    범위B
):

    A = np.clip(A, *범위A)
    B = np.clip(B, *범위B)

    H, _, _ = np.histogram2d(
        A,
        B,
        bins=HIST_BINS,
        range=[범위A, 범위B]
    )

    if H.sum() == 0:

        return None, None

    Pxy = H / H.sum()

    Px = Pxy.sum(axis=1)
    Py = Pxy.sum(axis=0)

    Hx = Entropy(Px)
    Hy = Entropy(Py)
    Hxy = Entropy(Pxy)

    MI = Hx + Hy - Hxy

    # NMI = (H(A)+H(B)) / H(A,B)
    # 값의 범위는 일반적으로 1~2입니다.

    NMI = (
        (Hx + Hy) / Hxy
        if Hxy > 0
        else None
    )

    return 유한숫자(MI), 유한숫자(NMI)


# =============================================================================
# 8. 인위적 공간 이동 및 좌우 반전 비교
# =============================================================================

def 정합비교(
    환자,
    비교이름,
    기준배열,
    비교배열,
    기준좌표,
    분석영역,
    CT영상
):

    affine = CT영상.affine

    Ainv = np.linalg.inv(
        affine[:3, :3]
    )

    좌표집합 = {
        "baseline": 기준좌표
    }

    # 실제 mm 기준으로 X/Y/Z 방향 이동을 생성합니다.
    # 전체 영상을 리샘플링하지 않고 표본 위치만 이동합니다.

    for 거리 in 이동거리_mm:

        for world_axis in range(3):

            for 방향 in (-1, 1):

                이동벡터 = np.zeros(3)

                이동벡터[world_axis] = (
                    거리 * 방향
                )

                voxel이동 = (
                    Ainv @ 이동벡터
                )

                이름 = (
                    f"world_{'XYZ'[world_axis]}_"
                    f"{방향 * 거리:+.1f}mm"
                )

                좌표집합[이름] = (
                    기준좌표 + voxel이동
                )

    # Atlas 중심을 이용한 탐색적 좌우 반전 비교
    # 실제 환자의 정중면 또는 좌우 정확성의 확정이 아닙니다.

    orientation = nib.aff2axcodes(affine)

    좌우축 = [
        i for i, a in enumerate(orientation)
        if a in ("L", "R")
    ]

    if len(좌우축) == 1:

        축 = 좌우축[0]

        나머지축 = tuple(
            i for i in range(3)
            if i != 축
        )

        투영 = 분석영역.sum(axis=나머지축)

        유효 = np.flatnonzero(투영 > 0)

        if 유효.size:

            중심 = (
                유효.min() + 유효.max()
            ) / 2.0

            반전좌표 = 기준좌표.copy()

            반전좌표[:, 축] = (
                2 * 중심 -
                반전좌표[:, 축]
            )

            좌표집합[
                "exploratory_LR_flip"
            ] = 반전좌표

    A = 좌표값추출(
        기준배열,
        기준좌표
    )

    B집합 = {}

    # 모든 이동 비교에서 동일한 유효 좌표를 유지합니다.
    # 반전 비교는 별도로 동일 좌표쌍을 구성합니다.

    공통유효 = np.isfinite(A)

    for 이름, 좌표 in 좌표집합.items():

        B = 좌표값추출(
            비교배열,
            좌표
        )

        B집합[이름] = B

        if 이름 != "exploratory_LR_flip":

            공통유효 &= np.isfinite(B)

            영역내 = 좌표값추출(
                분석영역.astype(np.float32),
                좌표,
                order=0
            )

            공통유효 &= 영역내 == 1

    if 공통유효.sum() < 1000:

        raise ValueError(
            f"{비교이름}: 공통 정합 표본 부족"
        )

    범위A = histogram범위(
        A[공통유효]
    )

    범위B = histogram범위(
        B집합["baseline"][공통유효]
    )

    if 범위A is None or 범위B is None:

        raise ValueError(
            f"{비교이름}: 일정값 또는 유효 범위 부족"
        )

    기준MI, 기준NMI = MI_NMI(
        A[공통유효],
        B집합["baseline"][공통유효],
        범위A,
        범위B
    )

    상세 = []

    for 이름, B in B집합.items():

        if 이름 == "exploratory_LR_flip":
            continue

        MI, NMI = MI_NMI(
            A[공통유효],
            B[공통유효],
            범위A,
            범위B
        )

        상세.append({
            "환자": 환자,
            "비교영상": 비교이름,
            "비교조건": 이름,
            "표본수": int(공통유효.sum()),
            "MI": MI,
            "NMI": NMI,
            "기준NMI": 기준NMI,
            "NMI변화": (
                NMI - 기준NMI
                if NMI is not None
                and 기준NMI is not None
                else None
            ),
        })

    이동결과 = [
        r for r in 상세
        if r["비교조건"] != "baseline"
        and r["NMI"] is not None
    ]

    최적이동 = (
        max(
            이동결과,
            key=lambda r: r["NMI"]
        )
        if 이동결과
        else None
    )

    이동최대개선 = (
        최적이동["NMI변화"]
        if 최적이동 is not None
        else None
    )

    반전NMI개선 = None

    if "exploratory_LR_flip" in B집합:

        반전값 = B집합[
            "exploratory_LR_flip"
        ]

        반전좌표 = 좌표집합[
            "exploratory_LR_flip"
        ]

        반전영역 = 좌표값추출(
            분석영역.astype(np.float32),
            반전좌표,
            order=0
        )

        반전유효 = (
            공통유효
            & np.isfinite(반전값)
            & (반전영역 == 1)
        )

        if 반전유효.sum() >= 1000:

            _, 반전비교기준 = MI_NMI(
                A[반전유효],
                B집합["baseline"][반전유효],
                범위A,
                범위B
            )

            반전MI, 반전NMI = MI_NMI(
                A[반전유효],
                반전값[반전유효],
                범위A,
                범위B
            )

            if (
                반전NMI is not None
                and 반전비교기준 is not None
            ):

                반전NMI개선 = (
                    반전NMI - 반전비교기준
                )

            상세.append({
                "환자": 환자,
                "비교영상": 비교이름,
                "비교조건": "exploratory_LR_flip",
                "표본수": int(반전유효.sum()),
                "MI": 반전MI,
                "NMI": 반전NMI,
                "기준NMI": 반전비교기준,
                "NMI변화": 반전NMI개선,
            })

    요약 = {
        "환자": 환자,
        "비교영상": 비교이름,
        "기준MI": 기준MI,
        "기준NMI": 기준NMI,
        "공통표본수": int(공통유효.sum()),
        "최대NMI이동조건": (
            최적이동["비교조건"]
            if 최적이동 is not None
            else ""
        ),
        "이동최대NMI개선": 이동최대개선,
        "좌우반전NMI개선": 반전NMI개선,
        "이동의심": (
            이동최대개선 is not None
            and 이동최대개선 > NMI개선경고
        ),
        "좌우반전검토필요": (
            반전NMI개선 is not None
            and 반전NMI개선 > NMI개선경고
        ),
        "실제정합오류확정": False,
        "실제좌우반전확정": False,
    }

    return 요약, 상세


# =============================================================================
# 9. DWI / ADC 병변 신호 대응 검사
# =============================================================================

def 병변주변마스크(
    병변,
    분석영역,
    affine
):

    spacing = np.linalg.norm(
        affine[:3, :3],
        axis=0
    )

    반경 = np.ceil(
        병변주변거리_mm / spacing
    ).astype(int)

    격자 = np.meshgrid(
        *[
            np.arange(-r, r + 1)
            for r in 반경
        ],
        indexing="ij"
    )

    offsets = np.stack(
        격자,
        axis=-1
    )

    world_offsets = (
        offsets @ affine[:3, :3].T
    )

    거리 = np.linalg.norm(
        world_offsets,
        axis=-1
    )

    구조 = (
        거리 <= 병변주변거리_mm
    )

    주변 = ndimage.binary_dilation(
        병변,
        structure=구조
    )

    주변 &= ~병변
    주변 &= 분석영역

    return 주변


def 병변신호비교(
    환자,
    영상종류,
    배열,
    병변,
    주변,
    분석영역,
    seed
):

    # 영상이 알려진 추적 DWI/ADC이므로
    # 아래 비교는 정답의 품질검사용입니다.
    # 미래 경색 예측 모델의 특징으로 사용하지 않습니다.

    병변선택 = (
        병변
        & 분석영역
        & np.isfinite(배열)
    )

    주변선택 = (
        주변
        & np.isfinite(배열)
    )

    A = 배열[병변선택]
    B = 배열[주변선택]

    rng = np.random.default_rng(seed)

    if A.size > 30000:

        A = rng.choice(
            A,
            size=30000,
            replace=False
        )

    if B.size > 30000:

        B = rng.choice(
            B,
            size=30000,
            replace=False
        )

    if A.size < 5 or B.size < 5:

        return {
            "환자": 환자,
            "영상종류": 영상종류,
            "병변표본수": int(A.size),
            "주변표본수": int(B.size),
            "상태": "표본부족",
        }

    중앙A = float(np.median(A))
    중앙B = float(np.median(B))

    # DWI는 병변 신호가 높은 방향,
    # ADC는 병변 신호가 낮은 방향을 탐색합니다.
    # 추적 시점에 따라 ADC의 신호 방향이 달라질 수 있습니다.

    U = mannwhitneyu(
        A,
        B,
        alternative="two-sided"
    ).statistic

    분리도 = float(
        U / (A.size * B.size)
    )

    기대방향분리도 = (
        1.0 - 분리도
        if 영상종류 == "ADC"
        else 분리도
    )

    return {
        "환자": 환자,
        "영상종류": 영상종류,
        "병변표본수": int(A.size),
        "주변표본수": int(B.size),
        "병변중앙값": 중앙A,
        "주변중앙값": 중앙B,
        "중앙값차이": 중앙A - 중앙B,
        "병변대주변순위분리도": 분리도,
        "기대방향분리도": 기대방향분리도,
        "기대방향중앙값일치": (
            중앙A < 중앙B
            if 영상종류 == "ADC"
            else 중앙A > 중앙B
        ),
        "모델예측성능지표": False,
        "상태": "탐색적신호비교완료",
    }


# =============================================================================
# 10. NCCT-MNI H5 변환 검사
# =============================================================================

def H5변환검사(
    환자,
    경로
):

    결과 = {
        "환자": 환자,
        "변환경로": 경로,
        "파일명상변환": "NCCT-MNI affine",
        "H5읽기성공": False,
        "SimpleITK읽기성공": False,
        "실제사용변환확정": False,
        "실제변환방향확정": False,
    }

    if not 경로:

        결과["상태"] = "변환파일미확보"

        return 결과

    환자ID검증(경로, 환자)

    경로 = Path(경로)

    결과["SHA256"] = SHA256(경로)

    # HDF5 데이터 구조 검사
    if h5py is not None:

        try:

            항목 = []

            with h5py.File(경로, "r") as f:

                def 기록(name, obj):

                    if isinstance(
                        obj, h5py.Dataset
                    ):

                        항목.append({
                            "name": name,
                            "shape": list(obj.shape),
                            "dtype": str(obj.dtype),
                        })

                f.visititems(기록)

            결과["H5읽기성공"] = True

            결과["H5dataset목록"] = json.dumps(
                항목,
                ensure_ascii=False
            )

        except Exception as e:

            결과["H5오류"] = str(e)

    else:

        결과["H5오류"] = "h5py 미설치"

    # SimpleITK 형식의 변환 정보 검사
    if sitk is not None:

        try:

            T = sitk.ReadTransform(
                str(경로)
            )

            결과["SimpleITK읽기성공"] = True
            결과["변환종류"] = T.GetName()
            결과["변환차원"] = T.GetDimension()

            params = np.asarray(
                T.GetParameters(),
                dtype=np.float64
            )

            결과["파라미터수"] = len(params)

            결과["파라미터유한"] = bool(
                np.isfinite(params).all()
            )

            결과["parameters"] = json.dumps(
                params.tolist()
            )

            결과["fixed_parameters"] = json.dumps(
                list(T.GetFixedParameters())
            )

            try:

                T.GetInverse()

                결과["역변환생성가능"] = True

            except Exception:

                결과["역변환생성가능"] = False

            # CompositeTransform 등은 무조건
            # 단일 affine으로 가정하지 않습니다.

            if (
                T.GetName() == "AffineTransform"
                and T.GetDimension() == 3
                and len(params) == 12
            ):

                M = params[:9].reshape(3, 3)

                결과["Affine행렬식"] = 유한숫자(
                    np.linalg.det(M)
                )

                결과["Affine조건수"] = 유한숫자(
                    np.linalg.cond(M)
                )

        except Exception as e:

            결과["SimpleITK오류"] = str(e)

    else:

        결과["SimpleITK오류"] = "SimpleITK 미설치"

    결과["상태"] = "변환구조검사_방향미확정"

    return 결과


# =============================================================================
# 11. Atlas 구조 및 병변 포함 범위 검사
# =============================================================================

def Atlas통계(
    환자,
    역할,
    Atlas,
    병변,
    CT영상
):

    영역 = Atlas > 0

    labels = np.unique(
        Atlas[영역]
    )

    voxel_ml = (
        abs(
            np.linalg.det(
                CT영상.affine[:3, :3]
            )
        ) / 1000.0
    )

    return {
        "환자": 환자,
        "Atlas종류": 역할,
        "양성라벨수": len(labels),
        "전체Atlas부피_mL": float(
            영역.sum() * voxel_ml
        ),
        "병변전체부피_mL": float(
            병변.sum() * voxel_ml
        ),
        "Atlas내병변부피_mL": float(
            (병변 & 영역).sum() * voxel_ml
        ),
        "Atlas외부병변부피_mL": float(
            (병변 & ~영역).sum() * voxel_ml
        ),
        "병변포함률_pct": (
            100.0 * (병변 & 영역).sum()
            / 병변.sum()
            if 병변.any()
            else None
        ),
        "전체뇌마스크확정": False,
        "실제해부학적정합확정": False,
    }


# =============================================================================
# 12. CTP 후보 마스크 읽기
# =============================================================================

def 후보마스크읽기(
    환자,
    후보이름,
    CT영상
):

    경로 = 후보마스크표.loc[
        (환자, 후보이름),
        "경로"
    ]

    영상 = 영상읽기(
        경로,
        환자
    )

    if not 동일격자(
        영상, CT영상
    ):

        raise ValueError(
            f"{후보이름}: CT 격자 불일치"
        )

    return 이진마스크검증(
        배열읽기(영상),
        후보이름
    )


# =============================================================================
# 13. 원본·정합 CTP의 헤더 기반 공간 대응 검사
# =============================================================================

def CTP공간대응검사(
    환자,
    원본경로,
    정합경로,
    CT영상,
    분석영역,
    Geometry,
    Dynamic,
    seed
):

    원본 = 영상읽기(
        원본경로,
        환자,
        허용차원=(4,)
    )

    정합 = 영상읽기(
        정합경로,
        환자,
        허용차원=(4,)
    )

    if not 동일격자(
        정합, CT영상
    ):

        raise ValueError("정합 CTP CT 격자 불일치")

    if 원본.shape[3] != 정합.shape[3]:

        raise ValueError("CTP 프레임 수 불일치")

    # 원본 및 정합 affine이 동일한 물리 좌표계에
    # 있다는 가정하에 계산한 헤더 기반 대응입니다.
    #
    # 실제 NiftyReg 변환을 복원한 것이 아닙니다.
    # 원본 공간 단위도 미확정이므로 탐색 비교로만 해석합니다.

    M = (
        np.linalg.inv(원본.affine)
        @ 정합.affine
    )

    선택영역 = (
        분석영역
        & Geometry
        & Dynamic
    )

    좌표 = 마스크표본추출(
        선택영역,
        최대CTP표본수,
        seed
    )

    if len(좌표) < 100:

        raise ValueError(
            "CTP 공간 대응 표본 부족"
        )

    원본좌표 = nib.affines.apply_affine(
        M,
        좌표
    )

    원본격자내 = np.all(
        (
            원본좌표 >= 0
        )
        &
        (
            원본좌표 <=
            np.asarray(원본.shape[:3]) - 1
        ),
        axis=1
    )

    # 대용량 4D 영상 전체를 읽지 않습니다.
    # 처음과 중간 프레임만 개별적으로 읽습니다.

    프레임목록 = sorted(set([
        0,
        원본.shape[3] // 2
    ]))

    결과 = []

    for t in 프레임목록:

        원본프레임 = np.asarray(
            원본.dataobj[..., t],
            dtype=np.float32
        )

        정합프레임 = np.asarray(
            정합.dataobj[..., t],
            dtype=np.float32
        )

        A = 좌표값추출(
            원본프레임,
            원본좌표,
            order=1
        )

        B = 좌표값추출(
            정합프레임,
            좌표,
            order=1
        )

        유효 = (
            원본격자내
            & np.isfinite(A)
            & np.isfinite(B)
        )

        if 유효.sum() < 100:

            MAE = None
            Pearson = None
            중앙절대오차 = None
            상대MAE = None

        else:

            오차 = np.abs(
                A[유효].astype(np.float64)
                -
                B[유효].astype(np.float64)
            )

            MAE = float(오차.mean())

            중앙절대오차 = float(
                np.median(오차)
            )

            Pearson = 안전상관(
                A[유효],
                B[유효]
            )

            p5, p95 = np.percentile(
                A[유효],
                [5, 95]
            )

            상대MAE = (
                float(MAE / (p95 - p5))
                if p95 > p5
                else None
            )

        결과.append({
            "환자": 환자,
            "프레임번호": t,
            "전체프레임수": 원본.shape[3],
            "원본공간단위": 원본.header.get_xyzt_units()[0],
            "정합공간단위": 정합.header.get_xyzt_units()[0],
            "표본수": len(좌표),
            "원본격자내표본수": int(
                원본격자내.sum()
            ),
            "비교가능표본수": int(
                유효.sum()
            ),
            "MAE_저장신호단위": MAE,
            "중앙절대오차": 중앙절대오차,
            "Pearson": Pearson,
            "신호범위정규화MAE": 상대MAE,
            "헤더기반투영": True,
            "실제정합변환복원": False,
            "실제촬영범위확정": False,
        })

        del 원본프레임, 정합프레임

    return 결과


# =============================================================================
# 14. 추가 해부학적 QC 이미지 생성
# =============================================================================

def 단면표시(
    ax,
    배열,
    위치,
    축,
    제목,
    spacing,
    병변=None,
    Atlas=None,
    CT범위=False
):

    단면 = np.take(
        배열,
        위치,
        axis=축
    ).T

    유한 = 단면[np.isfinite(단면)]

    if CT범위:

        lo, hi = 0, 100

    elif 유한.size:

        lo, hi = np.percentile(
            유한, [1, 99]
        )

    else:

        lo, hi = 0, 1

    if hi <= lo:

        hi = lo + 1

    축목록 = [
        i for i in range(3)
        if i != 축
    ]

    aspect = (
        spacing[축목록[1]]
        /
        spacing[축목록[0]]
    )

    ax.imshow(
        단면,
        cmap="gray",
        origin="lower",
        vmin=lo,
        vmax=hi,
        aspect=aspect
    )

    if 병변 is not None:

        B = np.take(
            병변,
            위치,
            axis=축
        ).T

        if B.any() and not B.all():

            ax.contour(
                B,
                levels=[0.5],
                colors="red",
                linewidths=0.8
            )

    if Atlas is not None:

        A = np.take(
            Atlas,
            위치,
            axis=축
        ).T

        경계 = np.zeros(
            A.shape,
            dtype=bool
        )

        경계[1:, :] |= (
            A[1:, :] != A[:-1, :]
        )

        경계[:, 1:] |= (
            A[:, 1:] != A[:, :-1]
        )

        ax.imshow(
            np.ma.masked_where(
                ~경계,
                경계.astype(np.float32)
            ),
            cmap="winter",
            origin="lower",
            alpha=0.6,
            aspect=aspect
        )

    ax.set_title(
        제목,
        fontsize=9
    )

    ax.axis("off")


def 해부학QC(
    환자,
    영상배열,
    CT영상,
    병변,
    동맥Atlas,
    Brainnetome
):

    # 모든 영상은 검증된 CT 동일 격자입니다.
    # RAS+ 방향으로 재배열해 표시 방향을 통일합니다.

    시작방향 = nib.orientations.io_orientation(
        CT영상.affine
    )

    목표방향 = nib.orientations.axcodes2ornt(
        ("R", "A", "S")
    )

    방향변환 = nib.orientations.ornt_transform(
        시작방향,
        목표방향
    )

    def canonical(배열):

        return nib.orientations.apply_orientation(
            배열,
            방향변환
        )

    C = {
        이름: canonical(배열)
        for 이름, 배열 in 영상배열.items()
    }

    L = canonical(병변)
    A = canonical(동맥Atlas)
    B = canonical(Brainnetome)

    새Affine = (
        CT영상.affine
        @ nib.orientations.inv_ornt_aff(
            방향변환,
            CT영상.shape
        )
    )

    spacing = np.linalg.norm(
        새Affine[:3, :3],
        axis=0
    )

    표시목록 = [
        ("NCCT", C["CT"], None),
        ("CTA", C["CTA"], None),
        ("DWI", C["DWI"], None),
    ]

    if "ADC" in C:

        표시목록.append(
            ("ADC", C["ADC"], None)
        )

    표시목록.extend([
        ("Arterial Atlas", C["CT"], A),
        ("Brainnetome", C["CT"], B),
    ])

    축이름 = [
        "Sagittal",
        "Coronal",
        "Axial"
    ]

    for 축 in range(3):

        나머지축 = tuple(
            i for i in range(3)
            if i != 축
        )

        병변투영 = L.sum(axis=나머지축)

        Atlas투영 = (
            A > 0
        ).sum(axis=나머지축)

        유효단면 = np.flatnonzero(
            Atlas투영 > 0
        )

        위치목록 = [
            int(np.percentile(
                유효단면, p
            ))
            for p in (25, 50, 75)
        ]

        if L.any():

            위치목록.append(
                int(np.argmax(병변투영))
            )

        위치목록 = sorted(set(위치목록))

        fig, axes = plt.subplots(
            len(표시목록),
            len(위치목록),
            figsize=(
                3.2 * len(위치목록),
                3.0 * len(표시목록)
            ),
            squeeze=False
        )

        for i, (이름, 배열, Atlas) in enumerate(
            표시목록
        ):

            for j, 위치 in enumerate(
                위치목록
            ):

                단면표시(
                    axes[i, j],
                    배열,
                    위치,
                    축,
                    f"{이름} | slice {위치}",
                    spacing,
                    병변=L,
                    Atlas=Atlas,
                    CT범위=(
                        이름 == "NCCT"
                        or Atlas is not None
                    )
                )

        fig.suptitle(
            f"{환자} | {축이름[축]} QC\n"
            "RAS+ display | Red: reference lesion\n"
            "Anatomical registration requires manual review",
            fontsize=13
        )

        fig.tight_layout()

        fig.savefig(
            QC폴더 /
            f"{환자}_{축이름[축]}_QC.png",
            dpi=130,
            bbox_inches="tight"
        )

        plt.close(fig)


# =============================================================================
# 15. 환자별 실제 검증
# =============================================================================

환자결과 = []
공간결과 = []
정합결과 = []
정합상세결과 = []
병변신호결과 = []
변환결과 = []
Atlas결과 = []
CTP결과 = []
오류결과 = []
수동검토결과 = []

실행순서 = sorted(
    개발군,
    key=lambda p: (
        p not in 우선검토환자,
        p
    )
)

print("\n" + "=" * 90)
print("PATIENT-WISE QUANTITATIVE AUDIT")
print("=" * 90)

for 순번, 환자 in enumerate(
    실행순서,
    start=1
):

    print(
        f"\n[{순번:02d}/71] {환자}",
        flush=True
    )

    seed = (
        SEED + int(
            re.search(r"\d+$", 환자).group()
        )
    )

    경고 = []

    if 환자 in 우선검토환자:

        경고.append(
            우선검토환자[환자]
        )

    row = 경로표.loc[환자]

    영상객체 = {}
    영상배열 = {}

    환자정합결과 = []
    환자정합상세 = []

    try:

        # ---------------------------------------------------------------------
        # A. 필수 영상 검사
        # ---------------------------------------------------------------------

        필수역할 = [
            "CT",
            "CTA",
            "DWI",
            "DWI_MASK",
            "동맥Atlas",
            "BrainnetomeAtlas",
        ]

        CT영상 = 영상읽기(
            row["CT"],
            환자
        )

        if (
            CT영상.header.get_xyzt_units()[0]
            != "mm"
        ):

            raise ValueError(
                "CT 공간단위 mm 미확정"
            )

        for 역할 in 필수역할:

            if not row[역할]:

                raise ValueError(
                    f"{역할}: 경로 누락"
                )

            영상 = (
                CT영상
                if 역할 == "CT"
                else 영상읽기(
                    row[역할],
                    환자
                )
            )

            정보 = 공간정보검사(
                환자,
                역할,
                영상,
                CT영상
            )

            공간결과.append(정보)

            if not 정보["CT격자일치"]:

                raise ValueError(
                    f"{역할}: CT 격자 불일치"
                )

            if 정보["qform_sform일치"] is False:

                경고.append(
                    f"{역할}_qform_sform불일치"
                )

            영상객체[역할] = 영상

            영상배열[역할] = 배열읽기(
                영상
            )

        병변 = 이진마스크검증(
            영상배열.pop("DWI_MASK"),
            "DWI_MASK"
        )

        동맥Atlas = Atlas검증(
            영상배열.pop("동맥Atlas"),
            "동맥Atlas"
        )

        Brainnetome = Atlas검증(
            영상배열.pop("BrainnetomeAtlas"),
            "Brainnetome"
        )

        # ---------------------------------------------------------------------
        # B. ADC 선택 영상
        # ---------------------------------------------------------------------

        ADC성공 = False

        if row["ADC"]:

            try:

                ADC영상 = 영상읽기(
                    row["ADC"],
                    환자
                )

                공간결과.append(
                    공간정보검사(
                        환자,
                        "ADC",
                        ADC영상,
                        CT영상
                    )
                )

                if not 동일격자(
                    ADC영상,
                    CT영상
                ):

                    raise ValueError(
                        "ADC CT 격자 불일치"
                    )

                영상배열["ADC"] = 배열읽기(
                    ADC영상
                )

                ADC성공 = True

            except Exception as e:

                경고.append("ADC검증오류")

                오류결과.append({
                    "환자": 환자,
                    "검증영역": "ADC",
                    "치명적오류": False,
                    "오류내용": str(e),
                })

        else:

            경고.append("ADC미확보")

        # ---------------------------------------------------------------------
        # C. Atlas 구조 검사
        # ---------------------------------------------------------------------

        for 이름, Atlas in (
            ("동맥Atlas", 동맥Atlas),
            ("Brainnetome", Brainnetome),
        ):

            Atlas결과.append(
                Atlas통계(
                    환자,
                    이름,
                    Atlas,
                    병변,
                    CT영상
                )
            )

        # 독립 Brain Mask가 확보되지 않았으므로
        # 두 Atlas의 합집합을 정합 지표의 표본 영역으로 사용합니다.
        # 전체 뇌 영역으로 해석하지 않습니다.

        분석영역 = (
            (동맥Atlas > 0)
            |
            (Brainnetome > 0)
        )

        좌표 = 마스크표본추출(
            분석영역,
            최대정합표본수,
            seed
        )

        # ---------------------------------------------------------------------
        # D. 영상 간 정량적 정합 검사
        # ---------------------------------------------------------------------

        비교쌍 = [
            ("CT_CTA", "CT", "CTA"),
            ("CT_DWI", "CT", "DWI"),
        ]

        if ADC성공:

            비교쌍.extend([
                ("DWI_ADC", "DWI", "ADC"),
                ("CT_ADC", "CT", "ADC"),
            ])

        for 비교이름, A, B in 비교쌍:

            try:

                요약, 상세 = 정합비교(
                    환자,
                    비교이름,
                    영상배열[A],
                    영상배열[B],
                    좌표,
                    분석영역,
                    CT영상
                )

                환자정합결과.append(요약)
                환자정합상세.extend(상세)

                if 요약["이동의심"]:

                    경고.append(
                        f"{비교이름}_이동시NMI개선"
                    )

                if 요약["좌우반전검토필요"]:

                    경고.append(
                        f"{비교이름}_반전시NMI개선"
                    )

            except Exception as e:

                경고.append(
                    f"{비교이름}_정량검사오류"
                )

                오류결과.append({
                    "환자": 환자,
                    "검증영역": 비교이름,
                    "치명적오류": False,
                    "오류내용": str(e),
                })

        정합결과.extend(
            환자정합결과
        )

        정합상세결과.extend(
            환자정합상세
        )

        # ---------------------------------------------------------------------
        # E. DWI / ADC 병변 신호 검사
        # ---------------------------------------------------------------------

        주변 = 병변주변마스크(
            병변,
            분석영역,
            CT영상.affine
        )

        for 역할 in ("DWI", "ADC"):

            if 역할 not in 영상배열:
                continue

            결과 = 병변신호비교(
                환자,
                역할,
                영상배열[역할],
                병변,
                주변,
                분석영역,
                seed
            )

            병변신호결과.append(결과)

            if 결과.get(
                "기대방향중앙값일치"
            ) is False:

                경고.append(
                    f"{역할}_병변신호방향검토"
                )

        del 주변

        # ---------------------------------------------------------------------
        # F. H5 변환 구조 검사
        # ---------------------------------------------------------------------

        H5결과 = H5변환검사(
            환자,
            row["NCCT_MNI_H5"]
        )

        변환결과.append(H5결과)

        if not H5결과[
            "SimpleITK읽기성공"
        ]:

            경고.append(
                "NCCT_MNI_변환읽기검토"
            )

        # ---------------------------------------------------------------------
        # G. CTP 헤더 기반 공간 대응
        # ---------------------------------------------------------------------

        CTP성공 = False

        if CTP대표프레임검증:

            try:

                Geometry = 후보마스크읽기(
                    환자,
                    "geometry_candidate",
                    CT영상
                )

                Dynamic = 후보마스크읽기(
                    환자,
                    "dynamic_candidate",
                    CT영상
                )

                결과 = CTP공간대응검사(
                    환자,
                    row["원본CTP"],
                    row["정합CTP"],
                    CT영상,
                    분석영역,
                    Geometry,
                    Dynamic,
                    seed
                )

                CTP결과.extend(결과)

                CTP성공 = (
                    len(결과) == 2
                    and all(
                        r["비교가능표본수"] >= 100
                        and r["MAE_저장신호단위"] is not None
                        for r in 결과
                    )
                )

                if not CTP성공:

                    경고.append(
                        "CTP대표프레임비교표본부족"
                    )

                del Geometry, Dynamic

            except Exception as e:

                경고.append("CTP공간대응검사오류")

                오류결과.append({
                    "환자": 환자,
                    "검증영역": "CTP공간대응",
                    "치명적오류": False,
                    "오류내용": str(e),
                    "traceback": traceback.format_exc(),
                })

        # ---------------------------------------------------------------------
        # H. 기존 QC 연결 및 추가 QC 생성
        # ---------------------------------------------------------------------

        기존QC = sorted(
            (
                이전C폴더 /
                "해부학적정합_QC"
            ).glob(
                f"{환자}_*.png"
            )
        )

        추가QC = (
            전체추가QC
            or 환자 in 우선검토환자
            or any(
                r["이동의심"]
                or r["좌우반전검토필요"]
                for r in 환자정합결과
            )
        )

        QC성공 = False

        if 추가QC:

            try:

                해부학QC(
                    환자,
                    영상배열,
                    CT영상,
                    병변,
                    동맥Atlas,
                    Brainnetome
                )

                QC성공 = True

            except Exception as e:

                경고.append("추가QC생성오류")

                오류결과.append({
                    "환자": 환자,
                    "검증영역": "추가QC",
                    "치명적오류": False,
                    "오류내용": str(e),
                })

        예상비교쌍수 = len(비교쌍)

        환자결과.append({
            "환자": 환자,
            "기본영상검사성공": True,
            "ADC검사성공": ADC성공,
            "예상정합비교쌍수": 예상비교쌍수,
            "정합비교성공수": len(
                환자정합결과
            ),
            "정합비교전체완료": (
                len(환자정합결과)
                == 예상비교쌍수
            ),
            "H5구조읽기성공": (
                H5결과["H5읽기성공"]
            ),
            "H5변환읽기성공": (
                H5결과["SimpleITK읽기성공"]
            ),
            "CTP대표프레임비교성공": CTP성공,
            "기존QC이미지수": len(기존QC),
            "추가QC생성성공": QC성공,
            "전체검토경고수": len(경고),
            "전체검토경고": ";".join(경고),
            "수동정합최종판정": "미검토",
            "실제병변보존확정": False,
            "실제CTP촬영범위확정": False,
            "상태": "REVIEW",
        })

        수동검토결과.append({
            "환자": 환자,
            "우선검토": 추가QC,
            "자동검토경고": ";".join(경고),
            "CT_CTA_정합": "",
            "CT_DWI_정합": "",
            "DWI_ADC_정합": "",
            "DWI_병변마스크": "",
            "ADC_병변마스크": "",
            "동맥Atlas_정합": "",
            "Brainnetome_정합": "",
            "좌우반구_정확성": "",
            "CTP_공간대응": "",
            "최종수동판정": "미검토",
            "검토자": "",
            "검토근거": "",
            "기존QC이미지": ";".join(
                str(p) for p in 기존QC
            ),
            "추가QC폴더": str(QC폴더),
        })

        print(
            f"  정합비교: "
            f"{len(환자정합결과)}/{예상비교쌍수} | "
            f"ADC: {ADC성공} | "
            f"CTP: {CTP성공} | "
            f"경고: {len(경고)}",
            flush=True
        )

    except Exception as e:

        환자결과.append({
            "환자": 환자,
            "기본영상검사성공": False,
            "상태": "ERROR",
            "오류내용": str(e),
        })

        오류결과.append({
            "환자": 환자,
            "검증영역": "기본영상검사",
            "치명적오류": True,
            "오류내용": str(e),
            "traceback": traceback.format_exc(),
        })

        print(
            f"  ERROR: {e}",
            flush=True
        )

    finally:

        영상객체.clear()
        영상배열.clear()

        gc.collect()

    # 장시간 실행 중 결과 유실 방지

    CSV저장(
        환자결과,
        "02_환자별_검증결과_진행중.csv"
    )

    CSV저장(
        정합결과,
        "04_영상간_정합지표_진행중.csv"
    )

    CSV저장(
        오류결과,
        "12_처리오류.csv"
    )


# =============================================================================
# 16. 전체 검사 결과 저장
# =============================================================================

CSV저장(
    환자결과,
    "02_환자별_검증결과.csv"
)

CSV저장(
    공간결과,
    "03_영상별_공간정보.csv"
)

CSV저장(
    정합결과,
    "04_영상간_정합지표.csv"
)

CSV저장(
    정합상세결과,
    "05_공간이동_좌우반전_비교상세.csv"
)

CSV저장(
    병변신호결과,
    "06_DWI_ADC_병변신호비교.csv"
)

CSV저장(
    변환결과,
    "07_NCCT_MNI_H5_변환검증.csv"
)

CSV저장(
    Atlas결과,
    "08_Atlas별_병변포함률.csv"
)

CSV저장(
    CTP결과,
    "09_원본정합CTP_헤더기반공간대응.csv"
)

CSV저장(
    수동검토결과,
    "10_해부학정합_수동QC기록표.csv"
)

CSV저장(
    오류결과,
    "12_처리오류.csv"
)


# =============================================================================
# 17. 정합 비교 요약
# =============================================================================

정합DF = pd.DataFrame(정합결과)

정합요약 = []

if not 정합DF.empty:

    for 이름, G in 정합DF.groupby(
        "비교영상"
    ):

        정합요약.append({
            "비교영상": 이름,
            "환자수": G["환자"].nunique(),
            "기준MI중앙값": 유한숫자(
                pd.to_numeric(
                    G["기준MI"],
                    errors="coerce"
                ).median()
            ),
            "기준NMI중앙값": 유한숫자(
                pd.to_numeric(
                    G["기준NMI"],
                    errors="coerce"
                ).median()
            ),
            "이동최대NMI개선중앙값": 유한숫자(
                pd.to_numeric(
                    G["이동최대NMI개선"],
                    errors="coerce"
                ).median()
            ),
            "이동검토환자수": int(
                G["이동의심"].sum()
            ),
            "반전검토환자수": int(
                G["좌우반전검토필요"].sum()
            ),
        })

CSV저장(
    정합요약,
    "11_정합지표_전체요약.csv"
)


# =============================================================================
# 18. DWI / ADC 병변 신호 요약
# =============================================================================

병변신호DF = pd.DataFrame(
    병변신호결과
)

병변신호요약 = []

if not 병변신호DF.empty:

    정상비교 = 병변신호DF.loc[
        병변신호DF["상태"] ==
        "탐색적신호비교완료"
    ]

    for 종류, G in 정상비교.groupby(
        "영상종류"
    ):

        병변신호요약.append({
            "영상종류": 종류,
            "비교가능환자수": G["환자"].nunique(),
            "기대방향중앙값일치환자수": int(
                G["기대방향중앙값일치"].sum()
            ),
            "기대방향분리도평균": 유한숫자(
                G["기대방향분리도"].mean()
            ),
            "기대방향분리도중앙값": 유한숫자(
                G["기대방향분리도"].median()
            ),
            "모델성능지표": False,
        })

CSV저장(
    병변신호요약,
    "13_DWI_ADC_병변신호요약.csv"
)


# =============================================================================
# 19. CTP 공간 대응 요약
# =============================================================================

CTPDF = pd.DataFrame(CTP결과)

CTP요약 = []

if not CTPDF.empty:

    for t, G in CTPDF.groupby(
        "프레임번호"
    ):

        CTP요약.append({
            "프레임번호": int(t),
            "환자수": G["환자"].nunique(),
            "MAE중앙값": 유한숫자(
                pd.to_numeric(
                    G["MAE_저장신호단위"],
                    errors="coerce"
                ).median()
            ),
            "Pearson중앙값": 유한숫자(
                pd.to_numeric(
                    G["Pearson"],
                    errors="coerce"
                ).median()
            ),
            "정규화MAE중앙값": 유한숫자(
                pd.to_numeric(
                    G["신호범위정규화MAE"],
                    errors="coerce"
                ).median()
            ),
            "실제정합변환확정": False,
        })

CSV저장(
    CTP요약,
    "14_CTP_공간대응요약.csv"
)


# =============================================================================
# 20. ROI / Voxel 공통 공간품질 관리표
# =============================================================================

공통품질결과 = []

성공환자결과 = [
    r for r in 환자결과
    if r["기본영상검사성공"]
]

성공환자집합 = {
    r["환자"]
    for r in 성공환자결과
}

for 환자 in sorted(개발군):

    행목록 = [
        r for r in 성공환자결과
        if r["환자"] == 환자
    ]

    행 = 행목록[0] if 행목록 else {}

    정합행 = [
        r for r in 정합결과
        if r["환자"] == 환자
    ]

    공통품질결과.append({
        "subject": 환자,
        "split": "개발자료",
        "basic_grid_check": (
            환자 in 성공환자집합
        ),
        "adc_available": 행.get(
            "ADC검사성공", False
        ),
        "quantitative_registration_complete": 행.get(
            "정합비교전체완료", False
        ),
        "translation_review": any(
            r["이동의심"]
            for r in 정합행
        ),
        "laterality_review": any(
            r["좌우반전검토필요"]
            for r in 정합행
        ),
        "ctp_header_mapping_checked": 행.get(
            "CTP대표프레임비교성공", False
        ),
        "native_lesion_preservation_confirmed": False,
        "actual_ctp_coverage_confirmed": False,
        "anatomical_registration_confirmed": False,
        "manual_qc_status": "미검토",
        "final_spatial_quality_status": "REVIEW",
        "auto_exclude": False,
        "use_as_model_feature": False,
        "review_notes": 행.get(
            "전체검토경고",
            "기본검사미완료"
        ),
    })

# 이 파일은 공통 품질 관리용입니다.
# DWI / ADC를 사용하여 만든 품질정보를
# 초기 시점 예측 모델의 특징으로 입력하지 않습니다.

CSV저장(
    공통품질결과,
    "15_팀공통_공간품질관리표.csv"
)


# =============================================================================
# 21. 우선 검토 환자 목록
# =============================================================================

우선검토결과 = []

for 행 in 성공환자결과:

    환자 = 행["환자"]

    정합행 = [
        r for r in 정합결과
        if r["환자"] == 환자
    ]

    이동경고 = any(
        r["이동의심"]
        for r in 정합행
    )

    반전경고 = any(
        r["좌우반전검토필요"]
        for r in 정합행
    )

    if (
        환자 in 우선검토환자
        or 이동경고
        or 반전경고
        or not 행["정합비교전체완료"]
    ):

        우선검토결과.append({
            "환자": 환자,
            "기존우선검토사유": 우선검토환자.get(
                환자, ""
            ),
            "이동시NMI개선": 이동경고,
            "반전시NMI개선": 반전경고,
            "정합검사전체완료": 행[
                "정합비교전체완료"
            ],
            "전체경고": 행[
                "전체검토경고"
            ],
        })

CSV저장(
    우선검토결과,
    "16_우선검토환자_목록.csv"
)


# =============================================================================
# 22. 입력자료 및 재현성 기록
# =============================================================================

입력기록 = []

for 경로 in (
    분할파일,
    영상목록파일,
    이전C경로파일,
    이전C폴더 / "19_최종검증요약.json",
    이전C1폴더 / "23_최종검증요약.json",
    이전C1폴더 / "09_영상후보_NIfTI헤더검증.csv",
    이전C1폴더 / "02_정합변환_파일후보.csv",
    후보마스크파일,
):

    if 경로.is_file():

        입력기록.append({
            "경로": str(경로),
            "SHA256": SHA256(경로),
            "파일크기_bytes": 경로.stat().st_size,
        })

CSV저장(
    입력기록,
    "17_입력자료_재현성기록.csv"
)

실험설정 = {
    "seed": SEED,
    "maximum_registration_samples": 최대정합표본수,
    "maximum_ctp_samples": 최대CTP표본수,
    "translation_mm": 이동거리_mm,
    "histogram_bins": HIST_BINS,
    "NMI_review_threshold": NMI개선경고,
    "lesion_surrounding_mm": 병변주변거리_mm,
    "sampling_region": "Arterial and Brainnetome Atlas union",
    "whole_brain_mask_confirmed": False,
    "ct_to_mri_actual_transform_available": False,
    "ctp_actual_transform_available": False,
    "native_lesion_available": False,
    "ct_paired_frames": [0, "middle"],
    "h5py_available": h5py is not None,
    "SimpleITK_available": sitk is not None,
    "model_training": False,
    "holdout_images_used": False,
}

JSON저장(
    실험설정,
    "18_실험설정.json"
)


# =============================================================================
# 23. 최종 검증 요약
# =============================================================================

치명적오류 = [
    r for r in 오류결과
    if r.get("치명적오류", False)
]

선택오류 = [
    r for r in 오류결과
    if not r.get("치명적오류", False)
]

요약 = {
    "개발군수": len(개발군),
    "보관군수": len(보관군),
    "기본검사성공환자수": len(
        성공환자결과
    ),
    "치명적오류환자수": len({
        r["환자"]
        for r in 치명적오류
    }),
    "선택검증오류건수": len(선택오류),
    "ADC검사성공환자수": sum(
        r["ADC검사성공"]
        for r in 성공환자결과
    ),
    "정합비교전체완료환자수": sum(
        r["정합비교전체완료"]
        for r in 성공환자결과
    ),
    "전체정합비교성공수": len(
        정합결과
    ),
    "전체정합이동비교수": len(
        정합상세결과
    ),
    "이동검토필요환자수": len({
        r["환자"]
        for r in 정합결과
        if r["이동의심"]
    }),
    "좌우반전검토필요환자수": len({
        r["환자"]
        for r in 정합결과
        if r["좌우반전검토필요"]
    }),
    "H5구조검사성공환자수": sum(
        r["H5구조읽기성공"]
        for r in 성공환자결과
    ),
    "H5변환읽기성공환자수": sum(
        r["H5변환읽기성공"]
        for r in 성공환자결과
    ),
    "CTP대표프레임비교성공환자수": sum(
        r["CTP대표프레임비교성공"]
        for r in 성공환자결과
    ),
    "DWI_ADC_병변신호비교수": len(
        병변신호결과
    ),
    "기존QC연결이미지수": sum(
        r["기존QC이미지수"]
        for r in 성공환자결과
    ),
    "추가QC이미지수": len(
        list(QC폴더.glob("*.png"))
    ),
    "우선검토환자수": len(
        우선검토결과
    ),
    "실제좌우반전확정환자수": 0,
    "실제해부학적정합확정환자수": 0,
    "실제원본병변보존확정환자수": 0,
    "실제CTP촬영범위확정환자수": 0,
    "NCCT_MNI실제변환방향확정환자수": 0,
    "의료영상수정": False,
    "환자자동제외": False,
    "보관군영상사용": False,
    "모델학습": False,
    "팀공통품질관리표생성": True,
    "최종판정": "REVIEW",
}

JSON저장(
    요약,
    "19_최종검증요약.json"
)

print("\n" + "=" * 90)
print("REGISTRATION METRIC SUMMARY")
print("=" * 90)

if 정합요약:

    print(
        pd.DataFrame(
            정합요약
        ).round(6).to_string(index=False)
    )

print("\n" + "=" * 90)
print("DWI / ADC LESION SIGNAL SUMMARY")
print("=" * 90)

if 병변신호요약:

    print(
        pd.DataFrame(
            병변신호요약
        ).round(6).to_string(index=False)
    )

print("\n" + "=" * 90)
print("PRIORITY QC SUBJECTS")
print("=" * 90)

if 우선검토결과:

    print(
        pd.DataFrame(
            우선검토결과
        ).to_string(index=False)
    )

print("\n" + "=" * 90)
print("STEP 27-89C-2. FINAL SUMMARY")
print("=" * 90)

print(
    json.dumps(
        요약,
        ensure_ascii=False,
        indent=2
    )
)

print("\n저장 위치:", 저장폴더)
print("추가 해부학 QC:", QC폴더)

print(
    "\n주의 1: MI/NMI는 해부학적 정합의 "
    "보조 지표이며 실제 정합을 확정하지 않습니다."
)

print(
    "주의 2: 인위적 이동 또는 반전 후 "
    "NMI가 증가해도 실제 정합 오류를 "
    "확정할 수 없습니다."
)

print(
    "주의 3: DWI/ADC 신호 비교는 "
    "추적영상 정답의 품질검사이며 "
    "초기 조직 운명 예측 성능이 아닙니다."
)

print(
    "주의 4: NCCT-MNI H5 파일을 읽을 수 있어도 "
    "실제 적용 방향과 변환의 적절성은 "
    "독립적으로 확인해야 합니다."
)

print(
    "주의 5: CTP 공간 대응은 헤더 기반 가정이며 "
    "실제 원본-정합 변환 복원이 아닙니다."
)

print(
    "주의 6: 원본 병변이 미확보된 상태이므로 "
    "정합 과정의 개별 병변 소실 여부는 "
    "확정할 수 없습니다."
)

print(
    "주의 7: 팀 공통 공간품질 관리표는 "
    "QC 전용으로 모델 입력 특징에 사용하지 않습니다."
)

if len(성공환자결과) != len(개발군):

    raise RuntimeError(
        "일부 개발 환자의 기본 영상 검사가 "
        "완료되지 않았습니다."
    )

