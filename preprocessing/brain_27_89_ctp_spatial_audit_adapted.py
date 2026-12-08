# =============================================================================
# STEP 27-89. CTP COVERAGE AND SPATIAL REGISTRATION AUDIT
# =============================================================================

from pathlib import Path
from datetime import datetime
from collections import Counter
import json
import os
import traceback

import numpy as np
import pandas as pd
import nibabel as nib

from scipy import ndimage

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# =============================================================================
# 1. 기본 경로 및 설정
# =============================================================================

기준폴더 = Path(
    r"D:\Brain(Dataset)\Brain\ISLES24_outputs_v7"
    r"\atlas_batch\20261105_231601"
)

기준폴더 = Path(os.environ.get("BRAIN_27_89_AUDIT_ROOT", str(기준폴더)))
원본영상목록 = 기준폴더 / "27_79_roi_alignment_readiness_20261129_025359_709708" / "영상별격자검사.csv"

분할폴더 = (
    기준폴더 /
    "27_25_exploratory_baseline_20261115_042915_671523"
)

분할파일 = 분할폴더 / "27_25_patient_split.csv"

# 기존 전처리 결과를 기반으로 작성한 환자별 영상 경로표
영상목록파일 = 기준폴더 / "27_89_ctp_audit_manifest.csv"

저장폴더 = 기준폴더 / (
    f"27_89_ctp_spatial_audit_{datetime.now():%Y%m%d_%H%M%S_%f}"
)

AFFINE_ATOL = 1e-4

관류종류 = ["CBF", "CBV", "MTT", "Tmax"]

필수영상 = [
    "CT",
    "CTA",
    "CBF",
    "CBV",
    "MTT",
    "Tmax",
    "DWI_MASK",
    "ATLAS",
]

# 임의의 관류 임계값은 아직 적용하지 않습니다.
# 특수값은 데이터셋 공식 정의 또는 기존 검증 결과에 따라
# 확인된 경우에만 아래에 등록합니다.

관류특수값 = {
    "CBF": [],
    "CBV": [],
    "MTT": [],
    "Tmax": [],
}

print("=" * 80)
print("STEP 27-89. CTP COVERAGE AND SPATIAL REGISTRATION AUDIT")
print("=" * 80)


# =============================================================================
# 2. 개발군 및 보관군 검증
# =============================================================================

분할표 = pd.read_csv(
    분할파일,
    encoding="utf-8-sig",
    dtype=str
)

if 분할표["subject"].isna().any():
    raise ValueError("환자 ID 결측이 존재합니다.")

if 분할표["subject"].duplicated().any():
    raise ValueError("환자 ID 중복이 존재합니다.")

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
    raise ValueError(f"개발군 수 불일치: {len(개발군)}")

if len(보관군) != 18:
    raise ValueError(f"보관군 수 불일치: {len(보관군)}")

if 개발군 & 보관군:
    raise ValueError("개발군과 보관군 사이 중복 발생")

print(f"개발군: {len(개발군)}명")
print(f"보관군: {len(보관군)}명")
print("개발군-보관군 중복: 0명")


# =============================================================================
# 3. 환자별 영상 경로표 검증
# =============================================================================

경로열연결 = {
    "CT": "CT", "CTA": "CTA", "CBF": "cbf", "CBV": "cbv",
    "MTT": "mtt", "Tmax": "tmax", "DWI_MASK": "병변", "ATLAS": "동맥영역",
}
선택컬럼 = ["BRAIN_MASK", "CTP_COVERAGE_MASK", "CTP_COVERAGE_EVIDENCE", "REGISTRATION_EVIDENCE"]
필수컬럼 = ["subject", *필수영상, *선택컬럼]
원본표 = pd.read_csv(원본영상목록, encoding="utf-8-sig", dtype=str, keep_default_na=False)
원본표 = 원본표.loc[원본표["환자"].isin(개발군)]
필요행 = 원본표.loc[원본표["자료"].isin(경로열연결.values())]
if 필요행.duplicated(["환자", "자료"]).any():
    raise ValueError("27-79 목록에서 같은 환자의 영상 종류가 중복됩니다.")
넓은표 = 필요행.pivot(index="환자", columns="자료", values="경로")

# 이미 작성한 경로표가 있다면 기존 값을 보존하고 누락된 경로만 채웁니다.
if 영상목록파일.is_file():
    영상목록 = pd.read_csv(영상목록파일, encoding="utf-8-sig", dtype=str, keep_default_na=False)
else:
    영상목록 = pd.DataFrame({"subject": sorted(개발군)})
if 영상목록["subject"].duplicated().any() or set(영상목록["subject"]) != 개발군:
    raise ValueError("환자별 영상 목록은 개발 환자 71명의 ID와 정확히 같아야 합니다.")
수정필요 = not 영상목록파일.is_file()
for 이름 in 필수컬럼[1:]:
    if 이름 not in 영상목록:
        영상목록[이름] = ""
        수정필요 = True
for 이름, 자료 in 경로열연결.items():
    빈칸 = 영상목록[이름].str.strip().eq("")
    if 빈칸.any():
        채울값 = 영상목록.loc[빈칸, "subject"].map(넓은표[자료])
        영상목록.loc[빈칸, 이름] = 채울값.fillna("")
        수정필요 = True
누락 = [
    f"{행['subject']} / {이름}"
    for 행 in 영상목록.to_dict("records") for 이름 in 필수영상
    if not 행[이름].strip() or not Path(행[이름]).is_file()
]
if 누락:
    raise FileNotFoundError("필수 영상 경로 확인 필요: " + ", ".join(누락))
if 수정필요:
    임시목록 = 영상목록파일.with_name(f".{영상목록파일.name}.{os.getpid()}.tmp")
    try:
        영상목록.to_csv(임시목록, index=False, encoding="utf-8-sig")
        os.replace(임시목록, 영상목록파일)
    finally:
        임시목록.unlink(missing_ok=True)
print(f"환자별 영상 경로표: {영상목록파일}", flush=True)

영상목록 = 영상목록.set_index("subject")

저장폴더.mkdir(parents=True, exist_ok=False)

오버레이폴더 = 저장폴더 / "공간정합_오버레이"
오버레이폴더.mkdir()

print("영상 경로표 및 개발군 검증 완료")


# =============================================================================
# 4. NIfTI 로딩 및 공간정보 검사 함수
# =============================================================================

def 영상로드(경로):

    if not str(경로).strip():
        raise ValueError("영상 경로가 비어 있습니다.")

    경로 = Path(경로)

    if not 경로.is_file():
        raise FileNotFoundError(경로)

    영상 = nib.load(str(경로))

    if len(영상.shape) != 3:
        raise ValueError(
            f"3차원 영상이 아닙니다: {경로}, {영상.shape}"
        )

    affine = 영상.affine

    if not np.isfinite(affine).all():
        raise ValueError(f"Affine 이상값: {경로}")

    if abs(np.linalg.det(affine[:3, :3])) < 1e-8:
        raise ValueError(f"Affine 역행렬 계산 불가: {경로}")

    배열 = 영상.get_fdata(dtype=np.float32)

    return 영상, 배열


def 동일격자(기준영상, 비교영상):

    return (
        기준영상.shape == 비교영상.shape
        and np.allclose(
            기준영상.affine,
            비교영상.affine,
            atol=AFFINE_ATOL,
            rtol=0
        )
    )


def 공간정보(환자, 종류, 영상, 기준영상):

    affine = 영상.affine

    qform, qcode = 영상.get_qform(coded=True)
    sform, scode = 영상.get_sform(coded=True)

    qform_sform_일치 = None

    if qcode > 0 and scode > 0:
        qform_sform_일치 = bool(
            np.allclose(
                qform,
                sform,
                atol=1e-3,
                rtol=0
            )
        )

    voxel_mm3 = abs(
        np.linalg.det(affine[:3, :3])
    )

    return {
        "환자": 환자,
        "영상종류": 종류,
        "shape": str(영상.shape),
        "spacing_mm": str(영상.header.get_zooms()[:3]),
        "orientation": "".join(nib.aff2axcodes(affine)),
        "공간단위": 영상.header.get_xyzt_units()[0],
        "qform_code": int(qcode),
        "sform_code": int(scode),
        "qform_sform_일치": qform_sform_일치,
        "voxel_mm3": float(voxel_mm3),
        "CT동일격자": 동일격자(기준영상, 영상),
        "affine": json.dumps(affine.tolist()),
    }


def 안전비율(분자, 분모):

    if 분모 == 0:
        return np.nan

    return 100.0 * 분자 / 분모


def 이진마스크검증(배열, 이름):

    if not np.isfinite(배열).all():
        raise ValueError(f"{이름}: 비유한값 존재")

    값 = np.unique(배열)

    if not np.isin(값, [0, 1]).all():
        raise ValueError(
            f"{이름}: 0/1 이외의 값이 존재합니다."
        )

    return 배열.astype(bool)


# =============================================================================
# 5. 관류값 품질 및 유효 후보 분석
# =============================================================================

def 관류품질검증(
    환자,
    종류,
    배열,
    뇌마스크,
    촬영범위=None
):

    finite = np.isfinite(배열)

    특수값마스크 = np.zeros(
        배열.shape,
        dtype=bool
    )

    for 값 in 관류특수값[종류]:

        특수값마스크 |= np.isclose(
            배열,
            값,
            atol=1e-6,
            rtol=0
        )

    유효후보 = (
        finite &
        ~특수값마스크 &
        뇌마스크
    )

    # 0을 촬영 범위 밖이라고 자동 판단하지 않습니다.

    분석범위 = (
        뇌마스크
        if 촬영범위 is None
        else 뇌마스크 & 촬영범위
    )

    분석가능후보 = 유효후보 & 분석범위

    값 = 배열[분석가능후보]

    통계 = {
        "환자": 환자,
        "관류종류": 종류,
        "기준영역voxel수": int(뇌마스크.sum()),
        "분석범위voxel수": int(분석범위.sum()),
        "NaN수": int(
            (np.isnan(배열) & 분석범위).sum()
        ),
        "Inf수": int(
            (np.isinf(배열) & 분석범위).sum()
        ),
        "특수값수": int(
            (특수값마스크 & 분석범위).sum()
        ),
        "0값수": int(
            ((배열 == 0) & 분석범위).sum()
        ),
        "음수값수": int(
            ((배열 < 0) & 분석범위).sum()
        ),
        "유효후보voxel수": int(분석가능후보.sum()),
        "유효후보비율_pct": 안전비율(
            분석가능후보.sum(),
            분석범위.sum()
        ),
        "독립촬영범위마스크존재": 촬영범위 is not None,
    }

    for 이름, q in [
        ("최소", 0),
        ("P01", 1),
        ("P25", 25),
        ("중앙값", 50),
        ("P75", 75),
        ("P99", 99),
        ("최대", 100),
    ]:

        통계[이름] = (
            float(np.percentile(값, q))
            if 값.size
            else np.nan
        )

    return 통계, 분석가능후보


# =============================================================================
# 6. 실제 병변 크기별 촬영 범위 포함률
# =============================================================================

def 병변별검증(
    환자,
    병변,
    촬영범위,
    공통관류유효후보,
    voxel_ml
):

    # 26-neighborhood 연결요소 정의
    구조 = np.ones((3, 3, 3), dtype=np.uint8)

    labels, 병변수 = ndimage.label(
        병변,
        structure=구조
    )

    결과 = []

    for 번호, bbox in enumerate(
        ndimage.find_objects(labels),
        start=1
    ):

        if bbox is None:
            continue

        component = labels[bbox] == 번호

        전체수 = int(component.sum())
        부피 = 전체수 * voxel_ml

        if 부피 <= 1:
            크기 = "1mL 이하"
        elif 부피 <= 5:
            크기 = "1~5mL"
        else:
            크기 = "5mL 초과"

        if 촬영범위 is not None:

            포함수 = int(
                (component & 촬영범위[bbox]).sum()
            )

            포함률 = 안전비율(포함수, 전체수)

        else:
            포함수 = None
            포함률 = np.nan

        공통유효수 = int(
            (
                component &
                공통관류유효후보[bbox]
            ).sum()
        )

        결과.append({
            "환자": 환자,
            "병변번호": 번호,
            "병변크기구분": 크기,
            "병변voxel수": 전체수,
            "병변부피_mL": 부피,
            "촬영범위내voxel수": 포함수,
            "촬영범위포함률_pct": 포함률,
            "공통관류유효후보비율_pct": 안전비율(
                공통유효수,
                전체수
            ),
        })

    return 결과


# =============================================================================
# 7. 공간 정합 시각 검토 이미지 생성
# =============================================================================

def 오버레이저장(
    환자,
    CT,
    CTA,
    관류,
    병변,
    Atlas,
    뇌마스크,
    촬영범위
):

    # 시각 검토를 위해 병변 중심과 전체 뇌의 대표 위치를 사용합니다.

    if 병변.any():
        중심 = np.asarray(
            ndimage.center_of_mass(병변)
        ).astype(int)
    else:
        중심 = np.asarray(CT.shape) // 2

    영상리스트 = [
        ("CT + DWI lesion", CT),
        ("CTA + DWI lesion", CTA),
        ("CT + Atlas boundaries", CT),
        ("CBF", 관류["CBF"]),
        ("CBV", 관류["CBV"]),
        ("MTT", 관류["MTT"]),
        ("Tmax", 관류["Tmax"]),
    ]

    if 촬영범위 is not None:
        영상리스트.append(
            ("CT + Coverage mask", CT)
        )

    fig, axes = plt.subplots(
        len(영상리스트),
        3,
        figsize=(12, 3 * len(영상리스트))
    )

    for 행, (이름, 배열) in enumerate(영상리스트):

        유효값 = 배열[
            np.isfinite(배열) & 뇌마스크
        ]

        if 유효값.size:
            vmin, vmax = np.percentile(
                유효값,
                [1, 99]
            )
        else:
            vmin, vmax = 0, 1

        if vmax <= vmin:
            vmax = vmin + 1

        cmap = (
            "turbo"
            if 이름 in 관류종류
            else "gray"
        )

        for 축 in range(3):

            위치 = int(중심[축])

            영상단면 = np.take(
                배열,
                위치,
                axis=축
            ).T

            ax = axes[행, 축]

            ax.imshow(
                영상단면,
                cmap=cmap,
                origin="lower",
                vmin=vmin,
                vmax=vmax
            )

            병변단면 = np.take(
                병변,
                위치,
                axis=축
            ).T

            if 병변단면.any():

                ax.contour(
                    병변단면,
                    levels=[0.5],
                    colors="red",
                    linewidths=0.8
                )

            if 이름 == "CT + Atlas boundaries":

                영역단면 = np.take(
                    Atlas,
                    위치,
                    axis=축
                ).T

                경계 = np.zeros_like(
                    영역단면,
                    dtype=bool
                )

                경계[1:, :] |= (
                    영역단면[1:, :] != 영역단면[:-1, :]
                )

                경계[:, 1:] |= (
                    영역단면[:, 1:] != 영역단면[:, :-1]
                )

                ax.imshow(
                    np.ma.masked_where(
                        ~경계,
                        경계
                    ),
                    cmap="winter",
                    alpha=0.55,
                    origin="lower"
                )

            if 이름 == "CT + Coverage mask":

                범위단면 = np.take(
                    촬영범위,
                    위치,
                    axis=축
                ).T

                if 범위단면.any():

                    ax.contour(
                        범위단면,
                        levels=[0.5],
                        colors="cyan",
                        linewidths=0.8
                    )

            ax.set_title(
                f"{이름} | axis {축} | slice {위치}"
            )

            ax.axis("off")

    fig.suptitle(
        f"{환자} - Spatial registration review\n"
        "Red: reference infarct mask",
        fontsize=14
    )

    fig.tight_layout()

    fig.savefig(
        오버레이폴더 / f"{환자}_QC.png",
        dpi=130,
        bbox_inches="tight"
    )

    plt.close(fig)


# =============================================================================
# 8. 개발 환자별 검증
# =============================================================================

공간결과 = []
관류결과 = []
환자결과 = []
병변결과 = []
오류결과 = []

for 순번, 환자 in enumerate(sorted(개발군), start=1):

    print(
        f"\n[{순번:02d}/{len(개발군)}] {환자}",
        flush=True
    )

    try:

        row = 영상목록.loc[환자]

        영상 = {}
        배열 = {}

        읽을영상 = [*필수영상]
        if row["BRAIN_MASK"].strip():
            읽을영상.append("BRAIN_MASK")
        for 종류 in 읽을영상:

            영상[종류], 배열[종류] = 영상로드(
                row[종류]
            )

        기준영상 = 영상["CT"]

        for 종류 in 읽을영상:

            공간결과.append(
                공간정보(
                    환자,
                    종류,
                    영상[종류],
                    기준영상
                )
            )

        불일치영상 = [
            종류 for 종류 in 읽을영상
            if not 동일격자(
                기준영상,
                영상[종류]
            )
        ]

        # 공간정보가 다르면 자동 리샘플링으로 문제를 숨기지 않습니다.

        if 불일치영상:

            환자결과.append({
                "환자": 환자,
                "상태": "GRID_MISMATCH",
                "격자불일치영상": ",".join(불일치영상),
                "해부학적정합": "미확정",
            })

            print(
                "  격자 불일치:",
                불일치영상,
                flush=True
            )

            continue

        # mL 계산 전 물리적 공간 단위 확인

        단위 = 기준영상.header.get_xyzt_units()[0]

        if 단위 != "mm":
            raise ValueError(
                f"공간 단위가 mm로 확인되지 않음: {단위}"
            )

        voxel_ml = (
            abs(
                np.linalg.det(
                    기준영상.affine[:3, :3]
                )
            ) / 1000.0
        )

        병변 = 이진마스크검증(
            배열["DWI_MASK"],
            "DWI_MASK"
        )

        Atlas = 배열["ATLAS"]

        if not np.isfinite(Atlas).all():
            raise ValueError("Atlas에 NaN 또는 Inf 존재")

        if not np.allclose(
            Atlas,
            np.rint(Atlas),
            atol=1e-5,
            rtol=0
        ):
            raise ValueError("Atlas에 비정수 라벨 존재")

        if (Atlas < 0).any():
            raise ValueError("Atlas에 음수 라벨 존재")

        독립뇌마스크 = "BRAIN_MASK" in 배열
        뇌마스크 = 이진마스크검증(배열["BRAIN_MASK"], "BRAIN_MASK") if 독립뇌마스크 else None
        분석마스크 = 뇌마스크 if 독립뇌마스크 else Atlas > 0
        분석영역기준 = "독립 뇌 마스크" if 독립뇌마스크 else "동맥 Atlas 양성 영역"
        if not 분석마스크.any():
            raise ValueError("분석 영역이 비어 있습니다.")

        # ---------------------------------------------------------------------
        # 독립적으로 확보한 CTP 촬영 범위
        # ---------------------------------------------------------------------

        촬영범위 = None

        촬영범위경로 = row["CTP_COVERAGE_MASK"]
        촬영근거 = row["CTP_COVERAGE_EVIDENCE"]

        if 촬영범위경로.strip():

            if not 촬영근거.strip():
                raise ValueError(
                    "CTP 촬영 범위 마스크의 생성 근거가 없습니다."
                )

            범위영상, 범위배열 = 영상로드(
                촬영범위경로
            )

            공간결과.append(
                공간정보(
                    환자,
                    "CTP_COVERAGE_MASK",
                    범위영상,
                    기준영상
                )
            )

            if not 동일격자(
                기준영상,
                범위영상
            ):
                raise ValueError(
                    "CTP 촬영 범위 마스크 격자 불일치"
                )

            촬영범위 = 이진마스크검증(
                범위배열,
                "CTP_COVERAGE_MASK"
            )

            if not (촬영범위 & 분석마스크).any():
                raise ValueError(
                    "분석 영역 내부의 유효 촬영 범위가 비어 있습니다."
                )

        # ---------------------------------------------------------------------
        # 관류지도별 품질 검사
        # ---------------------------------------------------------------------

        공통관류유효후보 = 분석마스크.copy()

        for 종류 in 관류종류:

            통계, 유효후보 = 관류품질검증(
                환자,
                종류,
                배열[종류],
                분석마스크,
                촬영범위
            )

            통계["분석영역기준"] = 분석영역기준
            관류결과.append(통계)

            공통관류유효후보 &= 유효후보

        # ---------------------------------------------------------------------
        # 실제 DWI 병변과 CTP 촬영 범위 비교
        # ---------------------------------------------------------------------

        병변수 = int(병변.sum())

        뇌외부병변수 = int((병변 & ~뇌마스크).sum()) if 독립뇌마스크 else np.nan

        Atlas내병변수 = int(
            (병변 & (Atlas > 0)).sum()
        )

        if 촬영범위 is not None:

            뇌촬영범위 = 안전비율(
                (촬영범위 & 뇌마스크).sum(),
                뇌마스크.sum()
            ) if 독립뇌마스크 else np.nan

            병변촬영포함률 = 안전비율(
                (병변 & 촬영범위).sum(),
                병변수
            )

            촬영범위상태 = "마스크확보_근거검토필요"

        else:

            뇌촬영범위 = np.nan
            병변촬영포함률 = np.nan

            촬영범위상태 = "확정불가"

        개별병변 = 병변별검증(
            환자,
            병변,
            촬영범위,
            공통관류유효후보,
            voxel_ml
        )

        for 결과 in 개별병변:
            결과["분석영역기준"] = 분석영역기준
        병변결과.extend(개별병변)

        # ---------------------------------------------------------------------
        # 환자별 시각적 QC 결과 생성
        # ---------------------------------------------------------------------

        오버레이저장(
            환자,
            배열["CT"],
            배열["CTA"],
            {
                종류: 배열[종류]
                for 종류 in 관류종류
            },
            병변,
            Atlas,
            분석마스크,
            촬영범위
        )

        # 자동 격자 검사를 통과해도 해부학적 정합 PASS는 아닙니다.

        환자결과.append({
            "환자": 환자,
            "상태": "REVIEW",
            "격자검증": "통과",
            "분석영역기준": 분석영역기준,
            "독립뇌마스크존재": 독립뇌마스크,
            "격자불일치영상": "",
            "해부학적정합": "시각검토필요",
            "정합근거": row["REGISTRATION_EVIDENCE"],
            "CTP촬영범위상태": 촬영범위상태,
            "CTP촬영범위근거": 촬영근거,
            "CTP뇌촬영비율_pct": 뇌촬영범위,
            "실제병변부피_mL": 병변수 * voxel_ml,
            "연결요소병변수": len(개별병변),
            "뇌외부병변비율_pct": 안전비율(뇌외부병변수, 병변수) if 독립뇌마스크 else np.nan,
            "Atlas내병변비율_pct": 안전비율(
                Atlas내병변수,
                병변수
            ),
            "실제병변_CTP촬영포함률_pct": 병변촬영포함률,
            "실제병변_공통관류유효후보비율_pct": 안전비율(
                (병변 & 공통관류유효후보).sum(),
                병변수
            ),
        })

        print(
            f"  격자: 통과 | "
            f"촬영범위: {촬영범위상태} | "
            f"병변: {병변수 * voxel_ml:.3f} mL | "
            f"연결요소: {len(개별병변)}개",
            flush=True
        )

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
            "오류내용": str(e),
        })

        print(
            f"  ERROR: {e}",
            flush=True
        )


# =============================================================================
# 9. 결과 저장
# =============================================================================

환자DF = pd.DataFrame(환자결과)
공간DF = pd.DataFrame(공간결과)
관류DF = pd.DataFrame(관류결과)
병변DF = pd.DataFrame(병변결과)
오류DF = pd.DataFrame(오류결과)

저장자료 = {
    "01_환자별_CTP_공간검증.csv": 환자DF,
    "02_영상별_공간정보.csv": 공간DF,
    "03_관류지도별_품질검증.csv": 관류DF,
    "04_병변별_CTP포함률.csv": 병변DF,
    "05_처리오류.csv": 오류DF,
}

for 파일명, 자료 in 저장자료.items():

    자료.to_csv(
        저장폴더 / 파일명,
        index=False,
        encoding="utf-8-sig"
    )


# =============================================================================
# 10. 크기별 병변 검증 요약
# =============================================================================

if not 병변DF.empty:

    병변크기요약 = (
        병변DF.groupby("병변크기구분")
        .agg(
            병변수=("병변번호", "count"),
            환자수=("환자", "nunique"),
            총병변부피_mL=("병변부피_mL", "sum"),
            촬영범위평가가능수=(
                "촬영범위포함률_pct",
                "count"
            ),
            촬영포함률_평균=(
                "촬영범위포함률_pct",
                "mean"
            ),
            촬영포함률_중앙값=(
                "촬영범위포함률_pct",
                "median"
            ),
            공통관류유효후보비율_평균=(
                "공통관류유효후보비율_pct",
                "mean"
            ),
        )
        .reset_index()
    )

    병변크기요약.to_csv(
        저장폴더 / "06_병변크기별_포함률요약.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n[병변 크기별 요약]")
    print(
        병변크기요약.round(3).to_string(
            index=False
        )
    )


# =============================================================================
# 11. 최종 검증 요약
# =============================================================================

상태별환자수 = {
    str(k): int(v)
    for k, v in Counter(
        환자DF["상태"]
    ).items()
}

요약 = {
    "개발군수": len(개발군),
    "보관군수": len(보관군),
    "분석환자수": len(환자DF),
    "보관군영상분석수": 0,
    "상태별환자수": 상태별환자수,
    "격자통과_시각검토대상수": 상태별환자수.get(
        "REVIEW", 0
    ),
    "격자불일치수": 상태별환자수.get(
        "GRID_MISMATCH", 0
    ),
    "오류환자수": len(오류결과),
    "전체병변연결요소수": len(병변DF),
    "촬영범위확정불가환자수": int(
        (
            환자DF.get(
                "CTP촬영범위상태",
                pd.Series(dtype=str)
            ) == "확정불가"
        ).sum()
    ),
    "촬영범위마스크확보환자수": int(
        (
            환자DF.get(
                "CTP촬영범위상태",
                pd.Series(dtype=str)
            ) == "마스크확보_근거검토필요"
        ).sum()
    ),
    "해부학적정합최종판정": "수동검토필요",
    "자동환자제외수": 0,
    "최종판정": "REVIEW",
}

with (
    저장폴더 / "07_검증요약.json"
).open("w", encoding="utf-8") as f:

    json.dump(
        요약,
        f,
        ensure_ascii=False,
        indent=2
    )

print("\n" + "=" * 80)
print("STEP 27-89. FINAL AUDIT SUMMARY")
print("=" * 80)

print(
    json.dumps(
        요약,
        ensure_ascii=False,
        indent=2
    )
)

print("\n결과 저장 위치:", 저장폴더)
print("오버레이 저장 위치:", 오버레이폴더)

print(
    "\n주의: 동일 격자 검증만으로 "
    "해부학적 정합이 보장되지는 않습니다."
)

print(
    "독립적인 촬영 범위 마스크가 없으면 "
    "실제 CTP 촬영 포함률은 확정할 수 없습니다."
)
