# =============================================================================
# STEP 27-89B. 4D CTP COVERAGE AND OBSERVABILITY AUDIT
# =============================================================================

from pathlib import Path
from datetime import datetime
from collections import Counter
from contextlib import contextmanager
import json
import gzip
import shutil
import tempfile
import traceback
import hashlib
import re
import os
from math import prod

import numpy as np
import pandas as pd
import nibabel as nib

from scipy import ndimage

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

if "Malgun Gothic" in font_manager.get_font_names():
    plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False})


# =============================================================================
# 1. 기본 설정
# =============================================================================

데이터루트 = Path(os.environ.get("BRAIN_27_89B_DATA_ROOT", r"D:\Brain(Dataset)\Brain"))

기준폴더 = 데이터루트 / (
    r"ISLES24_outputs_v7\atlas_batch\20261105_231601"
)

원본루트 = 데이터루트 / "train" / "raw_data"

정합루트 = 데이터루트 / "train" / "derivatives"

분할파일 = 기준폴더 / (
    r"27_25_exploratory_baseline_20261115_042915_671523"
    r"\27_25_patient_split.csv"
)

영상목록파일 = 기준폴더 / "27_89_ctp_audit_manifest.csv"

저장폴더 = 기준폴더 / (
    f"27_89B_4D_CTP_coverage_audit_"
    f"{datetime.now():%Y%m%d_%H%M%S_%f}"
)

AFFINE_ATOL = 1e-4

# 수치적 변화 확인을 위한 진단용 기준입니다.
# 실제 저관류 또는 정상 관류를 구분하는 임상 기준이 아닙니다.
변화량기준 = [0.0, 0.1, 1.0, 5.0, 10.0]

# 정합 변환이 없는 상태이므로 헤더 기반 투영을
# 실제 촬영 범위로 확정하지 않습니다.
헤더투영실제촬영범위확정 = False

마스크폴더 = 저장폴더 / "촬영범위_후보마스크"
그림폴더 = 저장폴더 / "촬영범위_QC"
임시폴더 = 저장폴더 / "_temporary"

print("=" * 85)
print("STEP 27-89B. 4D CTP COVERAGE AND OBSERVABILITY AUDIT")
print("=" * 85)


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

    pd.DataFrame(자료).to_csv(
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


def 안전비율(분자, 분모):

    if 분모 == 0:
        return None

    return float(100.0 * 분자 / 분모)


def 유한숫자(값):

    값 = float(값)

    return 값 if np.isfinite(값) else None


def SHA256(경로):

    h = hashlib.sha256()

    with Path(경로).open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest()


def 환자ID검증(경로, 환자):

    발견ID = set(
        re.findall(
            r"sub-stroke\d+(?!\d)",
            str(경로)
        )
    )

    if 발견ID != {환자}:

        raise ValueError(
            f"환자 ID 불일치: {환자} / {경로}"
        )


def Affine검증(영상):

    affine = 영상.affine

    if not np.isfinite(affine).all():

        raise ValueError("Affine 비유한값 존재")

    if abs(np.linalg.det(affine[:3, :3])) < 1e-8:

        raise ValueError("Affine 역행렬 계산 불가")


def 동일격자(영상1, 영상2):

    return (
        영상1.shape[:3] == 영상2.shape[:3]
        and np.allclose(
            영상1.affine,
            영상2.affine,
            atol=AFFINE_ATOL,
            rtol=0
        )
    )


def 이진마스크검증(배열, 이름):

    if not np.isfinite(배열).all():

        raise ValueError(f"{이름}: 비유한값 존재")

    if not np.isin(
        np.unique(배열),
        [0, 1]
    ).all():

        raise ValueError(
            f"{이름}: 0/1 이외의 값 존재"
        )

    return 배열.astype(bool)


def Dice(마스크1, 마스크2):

    분모 = int(
        마스크1.sum() + 마스크2.sum()
    )

    if 분모 == 0:

        return None

    return float(
        2.0 *
        (마스크1 & 마스크2).sum() /
        분모
    )


def Jaccard(마스크1, 마스크2):

    합집합 = int(
        (마스크1 | 마스크2).sum()
    )

    if 합집합 == 0:

        return None

    return float(
        (마스크1 & 마스크2).sum()
        / 합집합
    )


# =============================================================================
# 3. 개발군 및 보관군 검증
# =============================================================================

for 경로 in (분할파일, 영상목록파일):
    if not 경로.is_file():
        raise FileNotFoundError(f"필수 입력표를 찾지 못했습니다. {경로}")
for 경로 in (원본루트, 정합루트):
    if not 경로.is_dir():
        raise FileNotFoundError(f"CTP 입력 폴더를 찾지 못했습니다. {경로}")

분할표 = CSV읽기(분할파일)

if 분할표["subject"].duplicated().any():

    raise ValueError("분할표 환자 중복")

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

    raise ValueError("개발군 71명 불일치")

if len(보관군) != 18:

    raise ValueError("보관군 18명 불일치")

if 개발군 & 보관군:

    raise ValueError("개발군과 보관군 중복")

영상목록 = CSV읽기(영상목록파일)
누락열 = {"subject", "CT", "DWI_MASK", "ATLAS"} - set(영상목록.columns)
if 누락열:
    raise ValueError(f"영상 목록 필수 열 누락: {sorted(누락열)}")
if "BRAIN_MASK" not in 영상목록.columns:
    영상목록["BRAIN_MASK"] = ""

if 영상목록["subject"].duplicated().any():

    raise ValueError("영상목록 환자 중복")

if set(영상목록["subject"]) != 개발군:

    raise ValueError(
        "영상목록이 개발군과 정확히 일치하지 않습니다."
    )

영상목록 = 영상목록.set_index("subject")

print(f"개발군: {len(개발군)}명")
print(f"보관군: {len(보관군)}명")
print("개발군-보관군 중복: 0명")


# =============================================================================
# 4. 원본 및 정합 4D CTP 경로 연결
# =============================================================================

경로결과 = []

for 환자 in sorted(개발군):

    원본CTP = (
        원본루트 /
        환자 /
        "ses-01" /
        f"{환자}_ses-01_ctp.nii.gz"
    )

    정합CTP = (
        정합루트 /
        환자 /
        "ses-01" /
        f"{환자}_ses-01_space-ncct_ctp.nii.gz"
    )

    CT경로 = Path(
        영상목록.loc[환자, "CT"]
    )

    병변경로 = Path(
        영상목록.loc[환자, "DWI_MASK"]
    )

    Atlas경로 = Path(
        영상목록.loc[환자, "ATLAS"]
    )

    검사경로 = {
        "원본CTP": 원본CTP,
        "정합CTP": 정합CTP,
        "CT": CT경로,
        "DWI_MASK": 병변경로,
        "ATLAS": Atlas경로,
    }

    누락 = []

    for 종류, 경로 in 검사경로.items():

        환자ID검증(경로, 환자)

        if not 경로.is_file():

            누락.append(종류)

    경로결과.append({
        "환자": 환자,
        "원본CTP": str(원본CTP),
        "정합CTP": str(정합CTP),
        "CT": str(CT경로),
        "DWI_MASK": str(병변경로),
        "ATLAS": str(Atlas경로),
        "경로검증통과": len(누락) == 0,
        "누락영상": ",".join(누락),
    })

저장폴더.mkdir(exist_ok=False)
for 폴더 in (마스크폴더, 그림폴더, 임시폴더):
    폴더.mkdir()
print(f"결과 저장 위치: {저장폴더}", flush=True)

CSV저장(
    경로결과,
    "01_4D_CTP_환자별경로검증.csv"
)

경로표 = pd.DataFrame(
    경로결과
).set_index("환자")

경로통과수 = int(
    경로표["경로검증통과"].sum()
)

print(
    f"4D CTP 경로 검증: "
    f"{경로통과수}/{len(개발군)}명"
)

if 경로통과수 != len(개발군):

    raise RuntimeError(
        "4D CTP 영상 경로 누락을 확인하세요."
    )


# =============================================================================
# 5. 메모리 효율적인 4D 영상 로딩
# =============================================================================

@contextmanager
def 임시NIfTI영상(경로):

    # nii.gz 파일을 시간 프레임마다 반복 압축 해제하지 않도록
    # 환자별 임시 nii 파일을 생성한 후 메모리 매핑을 사용합니다.
    # 원본 파일은 수정하지 않습니다.

    경로 = Path(경로)

    if not 경로.name.lower().endswith(".nii.gz"):

        영상 = nib.load(
            str(경로),
            mmap="r",
            keep_file_open=False
        )

        yield 영상
        return

    with tempfile.TemporaryDirectory(
        dir=임시폴더
    ) as temp:

        임시경로 = Path(temp) / 경로.name[:-3]

        # 실제 비압축 복셀 배열 크기와 파일 오프셋을 헤더에서 구합니다.
        헤더영상 = nib.load(str(경로), keep_file_open=False)
        배열바이트 = prod(헤더영상.shape) * 헤더영상.get_data_dtype().itemsize
        시작바이트 = int(getattr(헤더영상.dataobj, "offset", 0))
        필요용량 = 배열바이트 + 시작바이트 + 64 * 1024**2

        여유용량 = shutil.disk_usage(
            임시폴더
        ).free

        if 여유용량 < 필요용량:

            raise RuntimeError(
                f"임시 압축 해제용 디스크 공간 부족 | "
                f"필요 {필요용량 / 1024**3:.2f} GiB, 여유 {여유용량 / 1024**3:.2f} GiB"
            )

        with gzip.open(경로, "rb") as src:

            with 임시경로.open("wb") as dst:

                shutil.copyfileobj(
                    src,
                    dst,
                    length=16 * 1024 * 1024
                )

        영상 = nib.load(
            str(임시경로),
            mmap="r",
            keep_file_open=False
        )

        try:

            yield 영상

        finally:

            영상.uncache()
            del 영상


# =============================================================================
# 6. 4D CTP 헤더 검사
# =============================================================================

def CTP헤더검사(환자, 역할, 영상):

    if len(영상.shape) != 4:

        raise ValueError(
            f"4D CTP 영상이 아닙니다: {영상.shape}"
        )

    if 영상.shape[3] < 2:

        raise ValueError("시간 프레임 2개 미만")

    Affine검증(영상)

    qform, qcode = 영상.get_qform(coded=True)
    sform, scode = 영상.get_sform(coded=True)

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

    zooms = 영상.header.get_zooms()

    return {
        "환자": 환자,
        "영상역할": 역할,
        "shape": str(영상.shape),
        "시간프레임수": int(영상.shape[3]),
        "저장자료형": str(
            영상.get_data_dtype()
        ),
        "orientation": "".join(
            nib.aff2axcodes(영상.affine)
        ),
        "공간단위": 영상.header.get_xyzt_units()[0],
        "시간단위": 영상.header.get_xyzt_units()[1],
        "공간spacing": str(
            [float(x) for x in zooms[:3]]
        ),
        "시간spacing_헤더값": 유한숫자(zooms[3]),
        "qform_code": int(qcode),
        "sform_code": int(scode),
        "qform_sform_일치": q_s일치,
        "affine": json.dumps(
            영상.affine.tolist()
        ),
    }


# =============================================================================
# 7. 시간 프레임 기반 관류 신호 분석
# =============================================================================

def 시간축신호분석(환자, 역할, 영상):

    shape = 영상.shape[:3]

    프레임수 = 영상.shape[3]

    # 4D 배열 전체를 불러오지 않습니다.
    # 3D 누적 배열만 유지합니다.

    유한프레임수 = np.zeros(
        shape,
        dtype=np.uint32
    )

    비영프레임수 = np.zeros(
        shape,
        dtype=np.uint32
    )

    최소값 = np.full(
        shape,
        np.inf,
        dtype=np.float32
    )

    최대값 = np.full(
        shape,
        -np.inf,
        dtype=np.float32
    )

    프레임통계 = []

    for t in range(프레임수):

        프레임 = np.asarray(
            영상.dataobj[..., t],
            dtype=np.float32
        )

        유한 = np.isfinite(프레임)

        비영 = 유한 & (프레임 != 0)

        유한프레임수 += 유한

        비영프레임수 += 비영

        np.minimum(
            최소값,
            프레임,
            out=최소값,
            where=유한
        )

        np.maximum(
            최대값,
            프레임,
            out=최대값,
            where=유한
        )

        값 = 프레임[유한]

        프레임통계.append({
            "환자": 환자,
            "영상역할": 역할,
            "프레임번호": t,
            "전체voxel수": int(프레임.size),
            "유한voxel수": int(유한.sum()),
            "비영voxel수": int(비영.sum()),
            "NaN수": int(
                np.isnan(프레임).sum()
            ),
            "Inf수": int(
                np.isinf(프레임).sum()
            ),
            "최소": (
                float(값.min())
                if 값.size else None
            ),
            "최대": (
                float(값.max())
                if 값.size else None
            ),
            "평균": (
                float(np.mean(
                    값,
                    dtype=np.float64
                ))
                if 값.size else None
            ),
        })

        del 프레임, 유한, 비영, 값

        if (
            (t + 1) % 10 == 0
            or t + 1 == 프레임수
        ):

            print(
                f"    {역할}: "
                f"{t + 1}/{프레임수} frames",
                flush=True
            )

    전체유한 = 유한프레임수 == 프레임수

    일부유한 = 유한프레임수 > 0

    전체0 = 전체유한 & (
        비영프레임수 == 0
    )

    비영존재 = 비영프레임수 > 0

    변화량 = np.full(
        shape,
        np.nan,
        dtype=np.float32
    )

    with np.errstate(
        invalid="ignore",
        over="ignore"
    ):

        np.subtract(
            최대값,
            최소값,
            out=변화량,
            where=일부유한
        )

    변화량유한 = np.isfinite(변화량)

    일정값 = (
        전체유한 &
        변화량유한 &
        (변화량 == 0)
    )

    변화신호 = (
        전체유한 &
        변화량유한 &
        (변화량 > 0)
    )

    통계 = {
        "환자": 환자,
        "영상역할": 역할,
        "시간프레임수": int(프레임수),
        "전체voxel수": int(전체유한.size),
        "전체유한voxel수": int(
            전체유한.sum()
        ),
        "일부유한voxel수": int(
            일부유한.sum()
        ),
        "전체0voxel수": int(
            전체0.sum()
        ),
        "비영존재voxel수": int(
            비영존재.sum()
        ),
        "일정값voxel수": int(
            일정값.sum()
        ),
        "시간변화voxel수": int(
            변화신호.sum()
        ),
    }

    for 기준 in 변화량기준:

        마스크 = (
            전체유한 &
            변화량유한 &
            (변화량 > 기준)
        )

        통계[
            f"변화량_{기준:g}_초과voxel수"
        ] = int(마스크.sum())

    결과 = {
        "전체유한": 전체유한,
        "전체0": 전체0,
        "비영존재": 비영존재,
        "일정값": 일정값,
        "시간변화": 변화신호,
        "시간변화량": 변화량,
    }

    return 결과, 통계, 프레임통계


# =============================================================================
# 8. 원본 촬영 격자의 헤더 기반 투영
# =============================================================================

def 헤더기반촬영격자투영(
    원본shape,
    원본affine,
    정합shape,
    정합affine
):

    # 원본 영상과 정합 영상이 같은 물리적 좌표계를 사용한다는
    # 가정 하에서 원본 영상 격자의 공간적 범위를 투영합니다.
    #
    # 실제 NiftyReg 정합 변환 기록이 없기 때문에
    # 이 마스크는 확정된 촬영 범위가 아닌 기하학적 후보입니다.

    변환 = (
        np.linalg.inv(원본affine)
        @ 정합affine
    )

    원본격자 = np.ones(
        원본shape,
        dtype=np.uint8
    )

    투영 = ndimage.affine_transform(
        원본격자,
        matrix=변환[:3, :3],
        offset=변환[:3, 3],
        output_shape=정합shape,
        order=0,
        mode="grid-constant",
        cval=0,
        prefilter=False,
        output=np.uint8
    )

    return 투영 > 0, 변환


# =============================================================================
# 9. 촬영 범위 후보 마스크 정의
# =============================================================================

def 촬영범위후보생성(
    헤더투영,
    정합신호
):

    전체유한 = 정합신호["전체유한"]

    비영존재 = 정합신호["비영존재"]

    변화량 = 정합신호["시간변화량"]

    유한변화량 = np.isfinite(변화량)

    후보 = {
        # 헤더 기반 공간적 촬영 격자 후보
        "geometry_candidate": 헤더투영,

        # 전체 프레임이 유한하며 0이 아닌 값이 존재
        "nonzero_candidate": (
            전체유한 & 비영존재
        ),

        # 시간축에서 수치적 변화가 존재
        "dynamic_candidate": (
            전체유한 &
            유한변화량 &
            (변화량 > 0)
        ),
    }

    for 기준 in 변화량기준[1:]:

        후보[f"dynamic_gt_{기준:g}"] = (
            전체유한 &
            유한변화량 &
            (변화량 > 기준)
        )

    # 서로 독립적인 두 가지 후보의 교집합
    # 실제 촬영 범위 또는 정상 조직의 정의가 아닙니다.

    후보["geometry_dynamic_intersection"] = (
        헤더투영 &
        후보["dynamic_candidate"]
    )

    후보["geometry_nonzero_intersection"] = (
        헤더투영 &
        후보["nonzero_candidate"]
    )

    return 후보


# =============================================================================
# 10. 후보 마스크별 공간적 포함률
# =============================================================================

def 후보포함률분석(
    환자,
    후보,
    병변,
    분석영역,
    분석영역기준,
    voxel_ml
):

    결과 = []

    병변수 = int(병변.sum())

    영역수 = int(분석영역.sum())

    for 이름, 마스크 in 후보.items():

        포함병변수 = int(
            (병변 & 마스크).sum()
        )

        포함영역수 = int(
            (분석영역 & 마스크).sum()
        )

        결과.append({
            "환자": 환자,
            "후보마스크": 이름,
            "분석영역기준": 분석영역기준,
            "후보voxel수": int(마스크.sum()),
            "후보부피_mL": float(
                마스크.sum() * voxel_ml
            ),
            "분석영역포함률_pct": 안전비율(
                포함영역수,
                영역수
            ),
            "실제병변voxel수": 병변수,
            "포함병변voxel수": 포함병변수,
            "실제병변포함률_pct": 안전비율(
                포함병변수,
                병변수
            ),
            "관측범위확정여부": False,
        })

    return 결과


# =============================================================================
# 11. 실제 병변 크기별 후보 포함률
# =============================================================================

def 병변별후보분석(
    환자,
    병변,
    후보,
    voxel_ml
):

    labels, 연결요소수 = ndimage.label(
        병변,
        structure=np.ones(
            (3, 3, 3),
            dtype=np.uint8
        )
    )

    결과 = []

    for 번호, bbox in enumerate(
        ndimage.find_objects(labels),
        start=1
    ):

        if bbox is None:
            continue

        component = labels[bbox] == 번호

        병변voxel수 = int(
            component.sum()
        )

        병변부피 = (
            병변voxel수 * voxel_ml
        )

        if 병변부피 <= 1:

            크기 = "1mL 이하"

        elif 병변부피 <= 5:

            크기 = "1~5mL"

        else:

            크기 = "5mL 초과"

        for 이름, 마스크 in 후보.items():

            포함수 = int(
                (
                    component &
                    마스크[bbox]
                ).sum()
            )

            결과.append({
                "환자": 환자,
                "병변번호": 번호,
                "병변크기구분": 크기,
                "병변voxel수": 병변voxel수,
                "병변부피_mL": 병변부피,
                "후보마스크": 이름,
                "포함voxel수": 포함수,
                "병변포함률_pct": 안전비율(
                    포함수,
                    병변voxel수
                ),
            })

    return 결과, 연결요소수


# =============================================================================
# 12. NIfTI 후보 마스크 저장
# =============================================================================

def 후보마스크저장(
    환자,
    CT영상,
    후보
):

    환자폴더 = 마스크폴더 / 환자

    환자폴더.mkdir(
        exist_ok=False
    )

    결과 = []

    # 주요 후보만 NIfTI로 저장합니다.
    # 임계값별 결과는 CSV로 모두 보존합니다.

    저장대상 = [
        "geometry_candidate",
        "nonzero_candidate",
        "dynamic_candidate",
        "dynamic_gt_1",
        "dynamic_gt_5",
        "geometry_dynamic_intersection",
        "geometry_nonzero_intersection",
    ]

    for 이름 in 저장대상:

        마스크 = 후보[이름]

        header = CT영상.header.copy()

        header.set_data_dtype(
            np.uint8
        )

        header.set_slope_inter(
            1.0,
            0.0
        )

        출력 = nib.Nifti1Image(
            마스크.astype(np.uint8),
            CT영상.affine,
            header
        )

        경로 = 환자폴더 / (
            f"{환자}_{이름}.nii.gz"
        )

        nib.save(
            출력,
            str(경로)
        )

        결과.append({
            "환자": 환자,
            "후보마스크": 이름,
            "경로": str(경로),
            "확정촬영범위": False,
            "사용상태": "후보_검토필요",
        })

    return 결과


# =============================================================================
# 13. 촬영 범위 QC 시각화
# =============================================================================

def QC그림저장(
    환자,
    CT,
    병변,
    분석영역,
    후보
):

    병변중심 = (
        np.asarray(
            ndimage.center_of_mass(병변)
        ).astype(int)
        if 병변.any()
        else np.asarray(CT.shape) // 2
    )

    CT값 = CT[
        분석영역 & np.isfinite(CT)
    ]

    if CT값.size:

        lo, hi = np.percentile(
            CT값,
            [1, 99]
        )

    else:

        lo, hi = 0, 1

    if hi <= lo:

        hi = lo + 1

    표시목록 = [
        (
            "Header geometry",
            후보["geometry_candidate"]
        ),
        (
            "Nonzero signal",
            후보["nonzero_candidate"]
        ),
        (
            "Dynamic signal",
            후보["dynamic_candidate"]
        ),
        (
            "Dynamic range > 5",
            후보["dynamic_gt_5"]
        ),
        (
            "Geometry + Dynamic",
            후보[
                "geometry_dynamic_intersection"
            ]
        ),
    ]

    fig, axes = plt.subplots(
        len(표시목록),
        3,
        figsize=(12, 15)
    )

    for 행, (이름, 마스크) in enumerate(
        표시목록
    ):

        for 축 in range(3):

            위치 = int(
                병변중심[축]
            )

            CT단면 = np.take(
                CT,
                위치,
                axis=축
            ).T

            범위단면 = np.take(
                마스크,
                위치,
                axis=축
            ).T

            병변단면 = np.take(
                병변,
                위치,
                axis=축
            ).T

            ax = axes[행, 축]

            ax.imshow(
                CT단면,
                cmap="gray",
                origin="lower",
                vmin=lo,
                vmax=hi
            )

            if 범위단면.any():

                ax.imshow(
                    np.ma.masked_where(
                        ~범위단면,
                        범위단면.astype(float)
                    ),
                    cmap="winter",
                    origin="lower",
                    alpha=0.3,
                    vmin=0,
                    vmax=1
                )

            if (
                병변단면.any()
                and not 병변단면.all()
            ):

                ax.contour(
                    병변단면,
                    levels=[0.5],
                    colors="red",
                    linewidths=0.8
                )

            ax.set_title(
                f"{이름}\n"
                f"axis {축}, slice {위치}"
            )

            ax.axis("off")

    fig.suptitle(
        f"{환자} | 4D CTP coverage candidates\n"
        "Red: reference lesion | "
        "Blue/green: candidate support\n"
        "Not confirmed acquisition coverage",
        fontsize=14
    )

    fig.tight_layout()

    fig.savefig(
        그림폴더 / f"{환자}_coverage_QC.png",
        dpi=120,
        bbox_inches="tight"
    )

    plt.close(fig)


# =============================================================================
# 14. 환자별 실제 검증 실행
# =============================================================================

헤더결과 = []
프레임결과 = []
신호결과 = []
환자결과 = []
후보결과 = []
병변결과 = []
마스크경로결과 = []
일치도결과 = []
오류결과 = []

for 순번, 환자 in enumerate(
    sorted(개발군),
    start=1
):

    print(
        f"\n[{순번:02d}/{len(개발군)}] {환자}",
        flush=True
    )

    try:

        row = 경로표.loc[환자]

        CT영상 = nib.load(
            row["CT"]
        )

        병변영상 = nib.load(
            row["DWI_MASK"]
        )

        Atlas영상 = nib.load(
            row["ATLAS"]
        )

        for 영상 in (
            CT영상,
            병변영상,
            Atlas영상
        ):

            Affine검증(영상)

            if len(영상.shape) != 3:

                raise ValueError(
                    "CT, 병변 또는 Atlas가 3D 영상이 아닙니다."
                )

        if not 동일격자(
            CT영상,
            병변영상
        ):

            raise ValueError(
                "CT-DWI 병변 격자 불일치"
            )

        if not 동일격자(
            CT영상,
            Atlas영상
        ):

            raise ValueError(
                "CT-Atlas 격자 불일치"
            )

        if CT영상.header.get_xyzt_units()[0] != "mm":

            raise ValueError(
                "CT 공간 단위 mm 확인 불가"
            )

        voxel_ml = (
            abs(
                np.linalg.det(
                    CT영상.affine[:3, :3]
                )
            ) / 1000.0
        )

        CT = CT영상.get_fdata(
            dtype=np.float32,
            caching="unchanged"
        )

        병변 = 이진마스크검증(
            병변영상.get_fdata(
                dtype=np.float32,
                caching="unchanged"
            ),
            "DWI_MASK"
        )

        Atlas = Atlas영상.get_fdata(
            dtype=np.float32,
            caching="unchanged"
        )

        if not np.isfinite(Atlas).all():

            raise ValueError(
                "Atlas 비유한값 존재"
            )

        분석영역 = Atlas > 0

        분석영역기준 = "동맥Atlas양성영역"

        # 독립 Brain Mask가 있다면 검증 후 사용합니다.

        BrainMask경로 = 영상목록.loc[
            환자,
            "BRAIN_MASK"
        ]

        if BrainMask경로.strip():

            환자ID검증(
                BrainMask경로,
                환자
            )

            BrainMask영상 = nib.load(
                BrainMask경로
            )

            if not 동일격자(
                CT영상,
                BrainMask영상
            ):

                raise ValueError(
                    "Brain Mask 격자 불일치"
                )

            분석영역 = 이진마스크검증(
                BrainMask영상.get_fdata(
                    dtype=np.float32,
                    caching="unchanged"
                ),
                "BRAIN_MASK"
            )

            분석영역기준 = "독립BrainMask"

        if not 분석영역.any():

            raise ValueError(
                "빈 분석 영역"
            )

        # ---------------------------------------------------------------------
        # 원본 4D CTP 검사
        # ---------------------------------------------------------------------

        with 임시NIfTI영상(
            row["원본CTP"]
        ) as 원본CTP:

            원본헤더 = CTP헤더검사(
                환자,
                "원본",
                원본CTP
            )

            헤더결과.append(
                원본헤더
            )

            원본shape = 원본CTP.shape[:3]

            원본affine = (
                원본CTP.affine.copy()
            )

            원본프레임수 = (
                원본CTP.shape[3]
            )

            원본신호, 원본통계, 원본프레임 = (
                시간축신호분석(
                    환자,
                    "원본",
                    원본CTP
                )
            )

            신호결과.append(
                원본통계
            )

            프레임결과.extend(
                원본프레임
            )

            del 원본신호

        # ---------------------------------------------------------------------
        # 정합 4D CTP 검사
        # ---------------------------------------------------------------------

        with 임시NIfTI영상(
            row["정합CTP"]
        ) as 정합CTP:

            정합헤더 = CTP헤더검사(
                환자,
                "정합",
                정합CTP
            )

            헤더결과.append(
                정합헤더
            )

            정합프레임수 = (
                정합CTP.shape[3]
            )

            if 원본프레임수 != 정합프레임수:

                raise ValueError(
                    "원본-정합 시간 프레임 수 불일치"
                )

            if not 동일격자(
                CT영상,
                정합CTP
            ):

                raise ValueError(
                    "CT-정합 4D CTP 격자 불일치"
                )

            정합신호, 정합통계, 정합프레임 = (
                시간축신호분석(
                    환자,
                    "정합",
                    정합CTP
                )
            )

            신호결과.append(
                정합통계
            )

            프레임결과.extend(
                정합프레임
            )

        # ---------------------------------------------------------------------
        # 원본 촬영 격자의 기하학적 후보
        # ---------------------------------------------------------------------

        헤더투영, 변환 = (
            헤더기반촬영격자투영(
                원본shape,
                원본affine,
                CT영상.shape,
                CT영상.affine
            )
        )

        후보 = 촬영범위후보생성(
            헤더투영,
            정합신호
        )

        # ---------------------------------------------------------------------
        # 촬영 범위 후보 간 일치도
        # ---------------------------------------------------------------------

        비교목록 = [
            (
                "geometry_candidate",
                "nonzero_candidate"
            ),
            (
                "geometry_candidate",
                "dynamic_candidate"
            ),
            (
                "nonzero_candidate",
                "dynamic_candidate"
            ),
            (
                "dynamic_candidate",
                "dynamic_gt_5"
            ),
        ]

        for 이름1, 이름2 in 비교목록:

            A = 후보[이름1]
            B = 후보[이름2]

            일치도결과.append({
                "환자": 환자,
                "후보1": 이름1,
                "후보2": 이름2,
                "Dice": Dice(A, B),
                "Jaccard": Jaccard(A, B),
                "후보1에만존재voxel수": int(
                    (A & ~B).sum()
                ),
                "후보2에만존재voxel수": int(
                    (B & ~A).sum()
                ),
                "분석영역내Dice": Dice(
                    A & 분석영역,
                    B & 분석영역
                ),
                "분석영역내Jaccard": Jaccard(
                    A & 분석영역,
                    B & 분석영역
                ),
            })

        # ---------------------------------------------------------------------
        # 실제 최종 병변의 후보 포함률
        # ---------------------------------------------------------------------

        환자후보결과 = 후보포함률분석(
            환자,
            후보,
            병변,
            분석영역,
            분석영역기준,
            voxel_ml
        )

        후보결과.extend(
            환자후보결과
        )

        개별병변, 연결요소수 = (
            병변별후보분석(
                환자,
                병변,
                후보,
                voxel_ml
            )
        )

        병변결과.extend(
            개별병변
        )

        # ---------------------------------------------------------------------
        # 후속 분석용 후보 마스크 및 QC 이미지
        # ---------------------------------------------------------------------

        마스크경로결과.extend(
            후보마스크저장(
                환자,
                CT영상,
                후보
            )
        )

        QC그림저장(
            환자,
            CT,
            병변,
            분석영역,
            후보
        )

        병변수 = int(
            병변.sum()
        )

        기하포함률 = 안전비율(
            (
                병변 &
                후보["geometry_candidate"]
            ).sum(),
            병변수
        )

        변화포함률 = 안전비율(
            (
                병변 &
                후보["dynamic_candidate"]
            ).sum(),
            병변수
        )

        교집합포함률 = 안전비율(
            (
                병변 &
                후보[
                    "geometry_dynamic_intersection"
                ]
            ).sum(),
            병변수
        )

        환자결과.append({
            "환자": 환자,
            "상태": "REVIEW",
            "분석성공": True,
            "원본CTP_shape": str(
                (*원본shape, 원본프레임수)
            ),
            "정합CTP_shape": str(
                (*CT영상.shape, 정합프레임수)
            ),
            "시간프레임수일치": True,
            "CT정합격자일치": True,
            "원본공간단위": 원본헤더["공간단위"],
            "정합공간단위": 정합헤더["공간단위"],
            "원본시간단위": 원본헤더["시간단위"],
            "정합시간단위": 정합헤더["시간단위"],
            "원본시간spacing": (
                원본헤더["시간spacing_헤더값"]
            ),
            "정합시간spacing": (
                정합헤더["시간spacing_헤더값"]
            ),
            "분석영역기준": 분석영역기준,
            "실제병변부피_mL": float(
                병변수 * voxel_ml
            ),
            "연결요소병변수": int(
                연결요소수
            ),
            "헤더투영_병변포함률_pct": 기하포함률,
            "시간변화_병변포함률_pct": 변화포함률,
            "교집합_병변포함률_pct": 교집합포함률,
            "헤더투영_시간변화_Dice": Dice(
                후보["geometry_candidate"],
                후보["dynamic_candidate"]
            ),
            "헤더투영변환": json.dumps(
                변환.tolist()
            ),
            "정합변환기록검증": "미확보",
            "실제촬영범위": "미확정",
            "실제촬영범위포함률_pct": None,
        })

        def 출력값(값):

            return (
                f"{값:.2f}%"
                if 값 is not None
                else "NA"
            )

        print(
            f"  시간 프레임: {원본프레임수}개 | "
            f"CT 격자 일치",
            flush=True
        )

        print(
            f"  병변: "
            f"{병변수 * voxel_ml:.3f} mL | "
            f"연결요소: {연결요소수}개",
            flush=True
        )

        print(
            "  후보별 병변 포함률 | "
            f"Geometry: {출력값(기하포함률)} | "
            f"Dynamic: {출력값(변화포함률)} | "
            f"Intersection: {출력값(교집합포함률)}",
            flush=True
        )

        del CT, Atlas, 병변
        del 정합신호, 후보, 헤더투영

    except Exception as e:

        오류결과.append({
            "환자": 환자,
            "오류종류": type(e).__name__,
            "오류내용": str(e),
            "traceback": traceback.format_exc(),
        })

        환자결과.append({
            "환자": 환자,
            "상태": "ERROR",
            "분석성공": False,
            "오류내용": str(e),
        })

        print(
            f"  ERROR: {e}",
            flush=True
        )

    # 환자별 진행 결과를 보존합니다.

    CSV저장(
        환자결과,
        "02_환자별_촬영범위검증_진행중.csv"
    )

    CSV저장(
        오류결과,
        "10_처리오류.csv"
    )


# =============================================================================
# 15. 전체 분석 결과 저장
# =============================================================================

CSV저장(
    환자결과,
    "02_환자별_촬영범위검증.csv"
)

CSV저장(
    헤더결과,
    "03_원본정합_4D_CTP_공간시간정보.csv"
)

CSV저장(
    신호결과,
    "04_4D_CTP_시간축신호통계.csv"
)

CSV저장(
    프레임결과,
    "05_프레임별_신호품질검증.csv"
)

CSV저장(
    후보결과,
    "06_후보마스크별_병변포함률.csv"
)

CSV저장(
    병변결과,
    "07_병변크기별_후보포함률_상세.csv"
)

CSV저장(
    일치도결과,
    "08_후보마스크간_일치도.csv"
)

CSV저장(
    마스크경로결과,
    "09_후보마스크_저장경로.csv"
)

CSV저장(
    오류결과,
    "10_처리오류.csv"
)


# =============================================================================
# 16. 병변 크기별 포함률 요약
# =============================================================================

병변DF = pd.DataFrame(
    병변결과
)

환자DF = pd.DataFrame(
    환자결과
)

후보DF = pd.DataFrame(
    후보결과
)

성공환자 = set(
    환자DF.loc[
        환자DF["분석성공"] == True,
        "환자"
    ]
)

병변요약 = []
후보요약 = []

if not 병변DF.empty:

    # 환자 분석 전체가 성공한 경우만 최종 요약에 포함합니다.

    병변DF = 병변DF.loc[
        병변DF["환자"].isin(성공환자)
    ].copy()

    for (후보이름, 크기), 그룹 in 병변DF.groupby(
        [
            "후보마스크",
            "병변크기구분"
        ]
    ):

        포함률 = 그룹["병변포함률_pct"]

        가중포함률 = 안전비율(
            그룹["포함voxel수"].sum(),
            그룹["병변voxel수"].sum()
        )

        # 병변별 평균과 부피 가중 평균을 구분합니다.

        총부피 = 그룹[
            "병변부피_mL"
        ].sum()

        포함부피 = (
            그룹["병변부피_mL"]
            * 포함률 / 100
        ).sum()

        병변요약.append({
            "후보마스크": 후보이름,
            "병변크기구분": 크기,
            "병변수": int(len(그룹)),
            "환자수": int(
                그룹["환자"].nunique()
            ),
            "포함률평균_pct": 유한숫자(
                포함률.mean()
            ),
            "포함률중앙값_pct": 유한숫자(
                포함률.median()
            ),
            "완전포함_병변수": int(
                np.isclose(
                    포함률,
                    100
                ).sum()
            ),
            "90pct이상_병변수": int(
                (포함률 >= 90).sum()
            ),
            "50pct미만_병변수": int(
                (포함률 < 50).sum()
            ),
            "0pct_병변수": int(
                (포함률 == 0).sum()
            ),
            "voxel수_가중포함률_pct": 가중포함률,
            "물리적부피_가중포함률_pct": 안전비율(
                포함부피,
                총부피
            ),
        })

if not 후보DF.empty:

    후보DF = 후보DF.loc[
        후보DF["환자"].isin(성공환자)
    ].copy()

    for 이름, 그룹 in 후보DF.groupby(
        "후보마스크"
    ):

        값 = pd.to_numeric(
            그룹["실제병변포함률_pct"],
            errors="coerce"
        )

        후보요약.append({
            "후보마스크": 이름,
            "환자수": int(
                그룹["환자"].nunique()
            ),
            "포함률평가가능환자수": int(
                값.notna().sum()
            ),
            "환자별병변포함률_평균": 유한숫자(
                값.mean()
            ),
            "환자별병변포함률_중앙값": 유한숫자(
                값.median()
            ),
            "환자별병변포함률_최소": 유한숫자(
                값.min()
            ),
            "90pct이상환자수": int(
                (값 >= 90).sum()
            ),
            "50pct미만환자수": int(
                (값 < 50).sum()
            ),
            "분석영역포함률_중앙값": 유한숫자(
                pd.to_numeric(
                    그룹["분석영역포함률_pct"],
                    errors="coerce"
                ).median()
            ),
        })

CSV저장(
    병변요약,
    "11_병변크기별_포함률요약.csv"
)

CSV저장(
    후보요약,
    "12_후보마스크별_환자요약.csv"
)


# =============================================================================
# 17. 이전 STEP 27-89 병변 수 및 부피 재현성
# =============================================================================

이전결과경로 = 기준폴더 / (
    r"27_89_ctp_spatial_audit_20261129_194909_461686"
    r"\01_환자별_CTP_공간검증.csv"
)

재현성결과 = []

if 이전결과경로.is_file():

    이전DF = CSV읽기(
        이전결과경로
    ).set_index("환자")

    for 행 in 환자결과:

        if not 행["분석성공"]:

            continue

        환자 = 행["환자"]

        if 환자 not in 이전DF.index:

            continue

        이전 = 이전DF.loc[환자]

        기존부피 = float(
            이전["실제병변부피_mL"]
        )

        기존병변수 = int(
            float(
                이전["연결요소병변수"]
            )
        )

        재현성결과.append({
            "환자": 환자,
            "기존병변부피_mL": 기존부피,
            "현재병변부피_mL": (
                행["실제병변부피_mL"]
            ),
            "병변부피일치": bool(
                np.isclose(
                    기존부피,
                    행["실제병변부피_mL"],
                    atol=1e-5,
                    rtol=1e-6
                )
            ),
            "기존연결요소수": 기존병변수,
            "현재연결요소수": (
                행["연결요소병변수"]
            ),
            "연결요소수일치": (
                기존병변수
                == 행["연결요소병변수"]
            ),
        })

CSV저장(
    재현성결과,
    "13_이전27_89_병변재현성대조.csv"
)


# =============================================================================
# 18. 재현성 기록
# =============================================================================

입력파일기록 = []

for 경로 in (
    분할파일,
    영상목록파일,
    이전결과경로
):

    if 경로.is_file():

        입력파일기록.append({
            "경로": str(경로),
            "SHA256": SHA256(경로),
            "파일크기_bytes": (
                경로.stat().st_size
            ),
        })

CSV저장(
    입력파일기록,
    "14_입력목록_재현성기록.csv"
)


# =============================================================================
# 19. 최종 검증 요약
# =============================================================================

성공결과 = [
    r for r in 환자결과
    if r["분석성공"]
]

요약 = {
    "개발군수": len(개발군),
    "보관군수": len(보관군),
    "전체처리시도환자수": len(환자결과),
    "원본정합4D경로검증통과수": 경로통과수,
    "전체분석성공환자수": len(성공결과),
    "분석오류환자수": len(오류결과),
    "시간프레임수일치환자수": sum(
        r["시간프레임수일치"]
        for r in 성공결과
    ),
    "CT정합격자일치환자수": sum(
        r["CT정합격자일치"]
        for r in 성공결과
    ),
    "독립BrainMask사용환자수": sum(
        r["분석영역기준"] == "독립BrainMask"
        for r in 성공결과
    ),
    "동맥Atlas사용환자수": sum(
        r["분석영역기준"] == "동맥Atlas양성영역"
        for r in 성공결과
    ),
    "전체병변연결요소수": sum(
        r["연결요소병변수"]
        for r in 성공결과
    ),
    "촬영범위후보마스크저장수": len(
        마스크경로결과
    ),
    "실제촬영범위확정환자수": 0,
    "정합변환기록확정환자수": 0,
    "이전병변재현대조수": len(
        재현성결과
    ),
    "병변부피불일치환자수": sum(
        not r["병변부피일치"]
        for r in 재현성결과
    ),
    "연결요소수불일치환자수": sum(
        not r["연결요소수일치"]
        for r in 재현성결과
    ),
    "환자자동제외": False,
    "관류영상수정": False,
    "실제촬영범위최종판정": (
        "정합변환기록및독립적근거확인필요"
    ),
    "시간프레임간격최종판정": (
        "헤더및공식메타데이터추가확인필요"
    ),
    "최종판정": "REVIEW",
}

JSON저장(
    요약,
    "15_최종검증요약.json"
)

print("\n" + "=" * 85)
print("COVERAGE CANDIDATE SUMMARY")
print("=" * 85)

if 후보요약:

    print(
        pd.DataFrame(후보요약)
        .round(4)
        .to_string(index=False)
    )

print("\n" + "=" * 85)
print("LESION SIZE SUMMARY")
print("=" * 85)

if 병변요약:

    주요후보 = [
        "geometry_candidate",
        "dynamic_candidate",
        "geometry_dynamic_intersection",
    ]

    요약표 = pd.DataFrame(
        병변요약
    )

    print(
        요약표.loc[
            요약표["후보마스크"].isin(
                주요후보
            )
        ]
        .round(4)
        .to_string(index=False)
    )

print("\n" + "=" * 85)
print("STEP 27-89B. FINAL AUDIT SUMMARY")
print("=" * 85)

print(
    json.dumps(
        요약,
        ensure_ascii=False,
        indent=2
    )
)

print("\n저장 위치:", 저장폴더)
print("후보 마스크:", 마스크폴더)
print("QC 이미지:", 그림폴더)

print(
    "\n주의 1: 헤더 투영은 실제 정합 변환을 "
    "복원한 결과가 아닙니다."
)

print(
    "주의 2: 시간 변화 신호는 "
    "실제 촬영 범위 또는 저관류의 확정 기준이 아닙니다."
)

print(
    "주의 3: 전체 0 또는 일정한 신호를 가진 조직도 "
    "실제 촬영 범위 안에 존재할 수 있습니다."
)

print(
    "주의 4: 이번 결과는 후보 분석이며 "
    "확정 촬영 범위 마스크로 등록하지 않았습니다."
)

print(
    "주의 5: 실제 DWI 병변은 포함률 평가에만 "
    "사용했으며 후보 마스크 생성에는 사용하지 않았습니다."
)

# 임시 영상 파일은 환자별로 자동 삭제됩니다.
# 비어 있는 임시 폴더만 제거합니다.

try:

    임시폴더.rmdir()

except OSError:

    print(
        "임시 폴더에 남은 파일 확인 필요:",
        임시폴더
    )

if len(성공결과) != 71:

    raise SystemExit(
        "일부 환자의 검증이 완료되지 않았습니다. "
        "오류 결과를 확인하세요."
    )

