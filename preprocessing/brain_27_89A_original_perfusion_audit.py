# =============================================================================
# STEP 27-89A. ORIGINAL PERFUSION AND SPECIAL VALUE AUDIT
# =============================================================================

from pathlib import Path
from datetime import datetime
from collections import Counter
import hashlib
import json
import os
import re
import traceback

import numpy as np
import pandas as pd
import nibabel as nib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

if "Malgun Gothic" in font_manager.get_font_names():
    plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False})


# =============================================================================
# 1. 기본 설정
# =============================================================================

데이터루트 = Path(os.environ.get("BRAIN_27_89A_DATA_ROOT", r"D:\Brain(Dataset)\Brain"))

기준폴더 = 데이터루트 / (
    r"ISLES24_outputs_v7\atlas_batch\20261105_231601"
)

분할파일 = 기준폴더 / (
    r"27_25_exploratory_baseline_20261115_042915_671523"
    r"\27_25_patient_split.csv"
)

정합영상목록 = 기준폴더 / "27_89_ctp_audit_manifest.csv"

# 검토 후 원본 경로를 직접 지정할 수 있는 선택 파일입니다.
원본확정목록 = 기준폴더 / "27_89A_original_manifest.csv"

이전결과폴더 = 기준폴더 / (
    "27_89_ctp_spatial_audit_20261129_194909_461686"
)

저장폴더 = 기준폴더 / (
    f"27_89A_original_perfusion_audit_"
    f"{datetime.now():%Y%m%d_%H%M%S_%f}"
)

관류종류 = ["CBF", "CBV", "MTT", "Tmax"]

# 진단용 기준이며 값 제거 기준이 아닙니다.
FLOAT16_MAX = 65504.0
극단값후보기준 = 1000.0

# 원본 탐색에서 생성된 연구 결과 폴더 제외
제외폴더패턴 = (
    "outputs",
    "atlas_batch",
    ".venv",
    "__pycache__",
    ".git",
)

그림폴더 = 저장폴더 / "특수값_공간분포"

print("=" * 85)
print("STEP 27-89A. ORIGINAL PERFUSION AND SPECIAL VALUE AUDIT")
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
        index=False,
        encoding="utf-8-sig"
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

    except (ValueError, TypeError):

        return None


def NIfTI파일여부(이름):

    이름 = 이름.lower()

    return (
        이름.endswith(".nii")
        or 이름.endswith(".nii.gz")
    )


def 파일명기본값(경로):

    이름 = Path(경로).name

    if 이름.lower().endswith(".nii.gz"):
        return 이름[:-7]

    if 이름.lower().endswith(".nii"):
        return 이름[:-4]

    return 이름


def 환자ID탐색(경로):

    return set(
        re.findall(
            r"sub-stroke\d+(?!\d)",
            str(경로),
            flags=re.IGNORECASE
        )
    )


# =============================================================================
# 3. 환자 분할 및 기존 정합 영상 검증
# =============================================================================

for 필수경로 in (분할파일, 정합영상목록):
    if not 필수경로.is_file():
        raise FileNotFoundError(f"필수 입력표를 찾지 못했습니다. {필수경로}")
원본폴더 = 데이터루트 / "train" / "raw_data"
등록폴더 = 데이터루트 / "train" / "derivatives"
if not 원본폴더.is_dir():
    raise FileNotFoundError(f"원본 데이터 폴더를 찾지 못했습니다. {원본폴더}")

분할표 = CSV읽기(분할파일)

if 분할표["subject"].duplicated().any():

    raise ValueError("분할표에 중복 환자가 존재합니다.")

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

    raise ValueError("개발군과 보관군 중복 발생")

정합목록 = CSV읽기(정합영상목록)
누락열 = {"subject", "ATLAS", *관류종류} - set(정합목록.columns)
if 누락열:
    raise ValueError(f"정합 영상 목록의 필요 열 누락: {sorted(누락열)}")

if 정합목록["subject"].duplicated().any():

    raise ValueError("정합 영상 목록 환자 중복")

if set(정합목록["subject"]) != 개발군:

    raise ValueError("정합 영상 목록과 개발군 불일치")

정합목록 = 정합목록.set_index("subject")

정합경로집합 = set()

for 환자 in sorted(개발군):

    for 종류 in (*관류종류, "ATLAS"):

        경로 = Path(정합목록.loc[환자, 종류])

        if not 경로.is_file():

            raise FileNotFoundError(경로)

        발견ID = 환자ID탐색(경로)

        if 발견ID != {환자}:

            raise ValueError(
                f"정합 영상 환자 ID 확인 필요: "
                f"{환자} / {경로}"
            )

        정합경로집합.add(
            str(경로.resolve()).lower()
        )

저장폴더.mkdir(parents=False, exist_ok=False)
그림폴더.mkdir()
print(f"결과 저장 위치: {저장폴더}", flush=True)
print(f"이전 27-89 비교 폴더: {이전결과폴더}", flush=True)
print(f"개발군: {len(개발군)}명", flush=True)
print(f"보관군: {len(보관군)}명", flush=True)
print("개발군-보관군 중복: 0명", flush=True)


# =============================================================================
# 4. 원본 영상 후보 탐색
# =============================================================================

print("\n[원본 관류영상 및 CTP 자료 탐색]", flush=True)

원본후보 = {
    (환자, 종류): []
    for 환자 in 개발군
    for 종류 in 관류종류
}

CTP후보 = []
메타데이터후보 = []
변환기록후보 = []


def 관류종류판별(파일명):

    이름 = 파일명기본값(파일명).lower()

    tokens = re.split(
        r"[^a-z0-9]+",
        이름
    )

    발견 = [
        종류
        for 종류 in 관류종류
        if 종류.lower() in tokens
    ]

    return 발견[0] if len(발견) == 1 else None


# 개발 환자의 원본·등록 폴더만 탐색합니다.
def 개발영상폴더목록():
    for 환자 in sorted(개발군):
        for 루트 in (원본폴더, 등록폴더):
            시작 = 루트 / 환자
            if 시작.is_dir():
                yield from os.walk(시작)

for 현재폴더, 하위폴더, 파일목록 in 개발영상폴더목록():

    # 보관 평가 환자의 하위 폴더 진입 제한
    하위폴더[:] = [
        이름
        for 이름 in 하위폴더
        if not any(
            패턴 in 이름.lower()
            for 패턴 in 제외폴더패턴
        )
        and not (
            환자ID탐색(이름) & 보관군
        )
    ]

    현재폴더 = Path(현재폴더)

    폴더ID = 환자ID탐색(현재폴더)

    if 폴더ID and not 폴더ID <= 개발군:

        하위폴더[:] = []
        continue

    for 파일명 in 파일목록:

        경로 = 현재폴더 / 파일명

        발견ID = 환자ID탐색(경로)

        if len(발견ID) != 1:

            continue

        환자 = next(iter(발견ID))

        if 환자 not in 개발군:

            continue

        소문자 = 파일명.lower()

        if NIfTI파일여부(파일명):

            if (
                str(경로.resolve()).lower()
                in 정합경로집합
            ):
                continue

            종류 = 관류종류판별(파일명)

            if 종류 is not None and 현재폴더.is_relative_to(원본폴더):

                원본후보[(환자, 종류)].append(
                    str(경로)
                )

            # 원본 CTP 및 촬영범위 관련 파일 후보
            if any(
                단어 in 소문자
                for 단어 in (
                    "ctp",
                    "perfusion",
                    "coverage",
                    "validmask",
                    "brainmask",
                    "brain_mask",
                )
            ):

                CTP후보.append({
                    "환자": 환자,
                    "파일명": 파일명,
                    "경로": str(경로),
                    "상태": "후보_원본여부미확정",
                })

        elif 소문자.endswith(".json"):

            메타데이터후보.append({
                "환자": 환자,
                "경로": str(경로),
            })

        elif 소문자.endswith(
            (".tfm", ".mat", ".h5", ".lta")
        ):

            변환기록후보.append({
                "환자": 환자,
                "경로": str(경로),
            })


# =============================================================================
# 5. 원본 영상 경로 확정 목록 확인
# =============================================================================

확정경로 = {}

if 원본확정목록.is_file():

    확정표 = CSV읽기(원본확정목록)

    필요컬럼 = {
        "subject",
        "modality",
        "path",
        "source_evidence",
    }

    if not 필요컬럼 <= set(확정표.columns):

        raise ValueError("원본 확정 목록 컬럼 부족")

    if 확정표.duplicated(
        ["subject", "modality"]
    ).any():

        raise ValueError("원본 확정 목록 중복")

    if not set(확정표["subject"]) <= 개발군:

        raise ValueError("원본 목록에 개발군 외 환자 존재")

    for 행 in 확정표.to_dict("records"):

        환자 = 행["subject"]
        종류 = 행["modality"]
        경로 = Path(행["path"])

        if 종류 not in 관류종류:

            raise ValueError(f"잘못된 관류 종류: {종류}")

        if not 행["source_evidence"].strip():

            raise ValueError("원본 영상 확인 근거 누락")

        if not 경로.is_file():

            raise FileNotFoundError(경로)

        if 환자ID탐색(경로) != {환자}:

            raise ValueError(
                f"원본 환자 ID 불일치: {경로}"
            )

        if 관류종류판별(경로.name) != 종류:

            raise ValueError(
                f"원본 영상 종류 확인 필요: {경로}"
            )

        if (
            str(경로.resolve()).lower()
            in 정합경로집합
        ):

            raise ValueError(
                "정합 영상을 원본으로 지정할 수 없습니다."
            )

        확정경로[(환자, 종류)] = 행


원본경로결과 = []
원본후보상세 = []

for 환자 in sorted(개발군):

    for 종류 in 관류종류:

        후보 = sorted(
            set(원본후보[(환자, 종류)])
        )

        for 경로 in 후보:

            원본후보상세.append({
                "환자": 환자,
                "관류종류": 종류,
                "후보경로": 경로,
            })

        if (환자, 종류) in 확정경로:

            지정 = 확정경로[(환자, 종류)]

            선택경로 = 지정["path"]
            근거 = 지정["source_evidence"]
            상태 = "사용자근거확정"

        elif (표준원본경로 := 원본폴더 / 환자 / "ses-01" / "perfusion-maps" /
              f"{환자}_ses-01_{종류.lower()}.nii.gz").is_file():

            선택경로 = str(표준원본경로)
            근거 = "데이터셋 raw_data/ses-01/perfusion-maps 경로 및 환자·종류 일치"
            상태 = "표준폴더_원본후보"

        elif len(후보) == 1:

            선택경로 = 후보[0]
            근거 = "파일명과 환자 ID 기반 단일 후보"
            상태 = "단일후보_원본여부미확정"

        elif len(후보) == 0:

            선택경로 = ""
            근거 = ""
            상태 = "원본후보없음"

        else:

            선택경로 = ""
            근거 = ""
            상태 = "복수후보_수동검토필요"

        원본경로결과.append({
            "환자": 환자,
            "관류종류": 종류,
            "원본경로": 선택경로,
            "원본상태": 상태,
            "원본확인근거": 근거,
            "원본후보수": len(후보),
            "정합경로": 정합목록.loc[환자, 종류],
        })

CSV저장(
    원본경로결과,
    "01_원본정합_영상경로대조.csv"
)

CSV저장(
    원본후보상세,
    "02_원본영상_후보목록.csv"
)

CSV저장(
    CTP후보,
    "03_CTP촬영관련_파일후보.csv"
)

CSV저장(
    메타데이터후보,
    "04_메타데이터_후보목록.csv"
)

CSV저장(
    변환기록후보,
    "05_정합변환_파일후보.csv"
)

print(
    "\n원본 영상 후보 상태:",
    dict(
        Counter(
            행["원본상태"]
            for 행 in 원본경로결과
        )
    ),
    flush=True
)


# =============================================================================
# 6. NIfTI 메타데이터 검사
# =============================================================================

def 메타데이터검사(환자, 종류, 역할, 경로):

    영상 = nib.load(str(경로))

    if len(영상.shape) != 3:

        raise ValueError(
            f"3차원 관류지도가 아닙니다: {경로}"
        )

    if not np.isfinite(영상.affine).all():

        raise ValueError("Affine에 비유한값 존재")

    voxel_volume = abs(
        np.linalg.det(영상.affine[:3, :3])
    )

    if voxel_volume <= 0:

        raise ValueError("잘못된 voxel 부피")

    proxy = 영상.dataobj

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

    정보 = {
        "환자": 환자,
        "관류종류": 종류,
        "영상역할": 역할,
        "경로": str(경로),
        "저장자료형": str(영상.get_data_dtype()),
        "shape": str(영상.shape),
        "spacing": str(영상.header.get_zooms()[:3]),
        "orientation": "".join(
            nib.aff2axcodes(영상.affine)
        ),
        "공간단위": 영상.header.get_xyzt_units()[0],
        "시간단위": 영상.header.get_xyzt_units()[1],
        "proxy_slope": 유한숫자(
            getattr(proxy, "slope", None)
        ),
        "proxy_intercept": 유한숫자(
            getattr(proxy, "inter", None)
        ),
        "qform_code": int(qcode),
        "sform_code": int(scode),
        "qform_sform_일치": q_s일치,
        "voxel부피_공간단위세제곱": float(voxel_volume),
        "description": str(
            영상.header["descrip"].item()
        ),
        "intent": str(영상.header.get_intent()),
        "affine": json.dumps(
            영상.affine.tolist()
        ),
    }

    return 영상, 정보


# =============================================================================
# 7. 원본 및 정합 관류값 품질 검사
# =============================================================================

def 값품질검사(
    환자,
    종류,
    역할,
    값구분,
    배열,
    분석마스크=None
):

    if 분석마스크 is None:

        분석마스크 = np.ones(
            배열.shape,
            dtype=bool
        )

        범위명 = "전체영상격자"

    else:

        범위명 = "동맥Atlas양성영역"

    값 = 배열[분석마스크]

    finite = np.isfinite(값)
    유한값 = 값[finite]

    통계 = {
        "환자": 환자,
        "관류종류": 종류,
        "영상역할": 역할,
        "값구분": 값구분,
        "분석범위": 범위명,
        "전체voxel수": int(값.size),
        "유한값수": int(finite.sum()),
        "NaN수": int(np.isnan(값).sum()),
        "양의Inf수": int(np.isposinf(값).sum()),
        "음의Inf수": int(np.isneginf(값).sum()),
        "0값수": int((유한값 == 0).sum()),
        "음수값수": int((유한값 < 0).sum()),
        "양수값수": int((유한값 > 0).sum()),
        "양의65504수": int(
            (유한값 == FLOAT16_MAX).sum()
        ),
        "음의65504수": int(
            (유한값 == -FLOAT16_MAX).sum()
        ),
        "절대값1000초과수": int(
            (np.abs(유한값) > 극단값후보기준).sum()
        ),
        "0값비율_pct": 안전비율(
            (유한값 == 0).sum(),
            값.size
        ),
        "음수비율_pct": 안전비율(
            (유한값 < 0).sum(),
            값.size
        ),
    }

    for 이름, q in [
        ("최소", 0),
        ("P001", 0.1),
        ("P01", 1),
        ("P05", 5),
        ("P25", 25),
        ("중앙값", 50),
        ("P75", 75),
        ("P95", 95),
        ("P99", 99),
        ("P999", 99.9),
        ("최대", 100),
    ]:

        통계[이름] = (
            float(np.percentile(유한값, q))
            if 유한값.size
            else None
        )

    return 통계


def 이상값표본(환자, 종류, 역할, 배열):

    finite = np.isfinite(배열)

    # 극단값 빈도를 조사할 뿐 제거하지 않습니다.
    마스크 = (
        finite &
        (
            (배열 < 0)
            | (np.abs(배열) > 극단값후보기준)
        )
    )

    값 = 배열[마스크]

    if 값.size == 0:

        return []

    고유값, 개수 = np.unique(
        값,
        return_counts=True
    )

    상위순서 = np.argsort(개수)[-20:][::-1]

    return [
        {
            "환자": 환자,
            "관류종류": 종류,
            "영상역할": 역할,
            "관류값": float(고유값[i]),
            "발생수": int(개수[i]),
            "해석": "빈도조사_특수값확정아님",
        }
        for i in 상위순서
    ]


# =============================================================================
# 8. 관류값 이상 분포 시각화
# =============================================================================

def 이상값그림(
    환자,
    종류,
    역할,
    배열
):

    masks = {
        "Zero": 배열 == 0,
        "Negative": np.isfinite(배열) & (배열 < 0),
        "NaN or Inf": ~np.isfinite(배열),
        "Abs(value) = 65504": (
            np.abs(배열) == FLOAT16_MAX
        ),
    }

    fig, axes = plt.subplots(
        4,
        3,
        figsize=(10, 11)
    )

    for 행, (이름, mask) in enumerate(masks.items()):

        for 축 in range(3):

            다른축 = tuple(
                i for i in range(3)
                if i != 축
            )

            단면별수 = mask.sum(axis=다른축)

            위치 = (
                int(np.argmax(단면별수))
                if mask.any()
                else 배열.shape[축] // 2
            )

            단면 = np.take(
                배열,
                위치,
                axis=축
            ).T

            이상단면 = np.take(
                mask,
                위치,
                axis=축
            ).T

            유한값 = 단면[np.isfinite(단면)]

            if 유한값.size:

                lo, hi = np.percentile(
                    유한값,
                    [1, 99]
                )

            else:

                lo, hi = 0, 1

            if hi <= lo:

                hi = lo + 1

            ax = axes[행, 축]

            ax.imshow(
                np.ma.masked_invalid(단면),
                cmap="gray",
                vmin=lo,
                vmax=hi,
                origin="lower"
            )

            if 이상단면.any():

                ax.imshow(
                    np.ma.masked_where(
                        ~이상단면,
                        이상단면.astype(float)
                    ),
                    cmap="autumn",
                    alpha=0.65,
                    vmin=0,
                    vmax=1,
                    origin="lower"
                )

            ax.set_title(
                f"{이름}\naxis {축}, slice {위치}"
            )

            ax.axis("off")

    fig.suptitle(
        f"{환자} | {종류} | {역할}\n"
        "Highlighted values are audit candidates",
        fontsize=13
    )

    fig.tight_layout()

    fig.savefig(
        그림폴더 / f"{환자}_{종류}_{역할}.png",
        dpi=110,
        bbox_inches="tight"
    )

    plt.close(fig)


# =============================================================================
# 9. 관류 단위 관련 메타데이터 조사
# =============================================================================

def 단위메타데이터검사(환자, 종류, 역할, 경로):

    경로 = Path(경로)

    sidecar = 경로.with_name(
        파일명기본값(경로) + ".json"
    )

    결과 = {
        "환자": 환자,
        "관류종류": 종류,
        "영상역할": 역할,
        "영상경로": str(경로),
        "sidecar존재": sidecar.is_file(),
        "sidecar경로": str(sidecar),
        "단위후보정보": "",
        "관류단위최종판정": "미확정",
    }

    if sidecar.is_file():

        try:

            with sidecar.open(
                encoding="utf-8-sig"
            ) as f:

                내용 = json.load(f)

            단위후보 = {}

            def 재귀탐색(obj, prefix=""):

                if isinstance(obj, dict):

                    for k, v in obj.items():

                        key = (
                            f"{prefix}.{k}"
                            if prefix else str(k)
                        )

                        if any(
                            단어 in str(k).lower()
                            for 단어 in (
                                "unit",
                                "scale",
                                "algorithm",
                                "software",
                                "processing",
                                "description",
                            )
                        ):

                            단위후보[key] = v

                        if isinstance(v, (dict, list)):

                            재귀탐색(v, key)

                elif isinstance(obj, list):

                    for i, v in enumerate(obj):

                        재귀탐색(
                            v,
                            f"{prefix}[{i}]"
                        )

            재귀탐색(내용)

            결과["단위후보정보"] = json.dumps(
                단위후보,
                ensure_ascii=False
            )

        except Exception as e:

            결과["단위후보정보"] = (
                f"메타데이터 읽기 오류: {e}"
            )

    return 결과


# =============================================================================
# 10. 원본과 정합 영상 비교
# =============================================================================

공간정보결과 = []
값품질결과 = []
특수값빈도결과 = []
단위결과 = []
비교결과 = []
오류결과 = []

원본경로표 = pd.DataFrame(
    원본경로결과
).set_index(["환자", "관류종류"])

for 순번, 환자 in enumerate(
    sorted(개발군),
    start=1
):

    print(
        f"\n[{순번:02d}/{len(개발군)}] {환자}",
        flush=True
    )

    # Atlas는 이전 STEP과 동일한 분석 범위를 재현하기 위한 용도
    Atlas마스크 = None
    Atlas영상 = None

    try:

        Atlas경로 = Path(
            정합목록.loc[환자, "ATLAS"]
        )

        if 환자ID탐색(Atlas경로) != {환자}:

            raise ValueError("Atlas 환자 ID 불일치")

        Atlas영상 = nib.load(str(Atlas경로))

        Atlas배열 = Atlas영상.get_fdata(
            dtype=np.float32
        )

        if not np.isfinite(Atlas배열).all():

            raise ValueError("Atlas 비유한값 존재")

        Atlas마스크 = Atlas배열 > 0

        if not Atlas마스크.any():

            raise ValueError("빈 Atlas 마스크")

        del Atlas배열

    except Exception as e:

        오류결과.append({
            "환자": 환자,
            "관류종류": "ATLAS",
            "영상역할": "정합",
            "오류내용": str(e),
        })

    for 종류 in 관류종류:

        행 = 원본경로표.loc[(환자, 종류)]

        역할별경로 = {
            "정합": 행["정합경로"]
        }

        if 행["원본경로"]:

            역할별경로["원본후보"] = 행["원본경로"]

        역할별통계 = {}
        역할별영상 = {}

        for 역할, 경로 in 역할별경로.items():

            try:

                영상, 메타 = 메타데이터검사(
                    환자,
                    종류,
                    역할,
                    경로
                )

                공간정보결과.append(메타)

                # 저장된 원시값: NIfTI scaling 적용 전
                if hasattr(
                    영상.dataobj,
                    "get_unscaled"
                ):

                    저장값 = np.asarray(
                        영상.dataobj.get_unscaled(),
                        dtype=np.float64
                    )

                    값품질결과.append(
                        값품질검사(
                            환자,
                            종류,
                            역할,
                            "scaling적용전",
                            저장값
                        )
                    )

                    del 저장값

                # 물리적 해석 후보값: scaling 적용 후
                배열 = 영상.get_fdata(
                    dtype=np.float64,
                    caching="unchanged"
                )

                전체통계 = 값품질검사(
                    환자,
                    종류,
                    역할,
                    "scaling적용후",
                    배열
                )

                값품질결과.append(전체통계)

                역할별통계[역할] = 전체통계

                역할별영상[역할] = {
                    "shape": 영상.shape,
                    "affine": 영상.affine.copy(),
                    "dtype": str(영상.get_data_dtype()),
                }

                # 이전 STEP 27-89와 동일한 Atlas 범위 재검사
                if (
                    역할 == "정합"
                    and Atlas마스크 is not None
                    and Atlas영상.shape == 영상.shape
                    and np.allclose(
                        Atlas영상.affine,
                        영상.affine,
                        atol=1e-4,
                        rtol=0
                    )
                ):

                    값품질결과.append(
                        값품질검사(
                            환자,
                            종류,
                            역할,
                            "scaling적용후",
                            배열,
                            Atlas마스크
                        )
                    )

                특수값빈도결과.extend(
                    이상값표본(
                        환자,
                        종류,
                        역할,
                        배열
                    )
                )

                단위결과.append(
                    단위메타데이터검사(
                        환자,
                        종류,
                        역할,
                        경로
                    )
                )

                Inf수 = (
                    전체통계["양의Inf수"]
                    + 전체통계["음의Inf수"]
                )

                포화값수 = (
                    전체통계["양의65504수"]
                    + 전체통계["음의65504수"]
                )

                # 중요한 특수값 사례에 한해 그림 생성
                if (
                    Inf수 > 0
                    or 포화값수 > 0
                    or 환자 in {
                        "sub-stroke0001",
                        "sub-stroke0113",
                        "sub-stroke0187",
                    }
                ):

                    이상값그림(
                        환자,
                        종류,
                        역할,
                        배열
                    )

                print(
                    f"  {종류:4s} | {역할:4s} | "
                    f"dtype={메타['저장자료형']} | "
                    f"Inf={Inf수:,} | "
                    f"-65504={전체통계['음의65504수']:,} | "
                    f"negative={전체통계['음수비율_pct']:.3f}%",
                    flush=True
                )

                del 배열
                del 영상

            except Exception as e:

                오류결과.append({
                    "환자": 환자,
                    "관류종류": 종류,
                    "영상역할": 역할,
                    "경로": 경로,
                    "오류내용": str(e),
                    "traceback": traceback.format_exc(),
                })

                print(
                    f"  ERROR: {종류} / {역할}: {e}",
                    flush=True
                )

        # ---------------------------------------------------------------------
        # 원본 후보 및 정합 영상의 이상값 발생 비교
        # ---------------------------------------------------------------------

        비교 = {
            "환자": 환자,
            "관류종류": 종류,
            "원본상태": 행["원본상태"],
            "원본검사성공": "원본후보" in 역할별통계,
            "정합검사성공": "정합" in 역할별통계,
            "비교가능": False,
            "동일격자": None,
            "원본65504수": None,
            "정합65504수": None,
            "원본Inf수": None,
            "정합Inf수": None,
            "65504발생비교": "비교불가",
            "Inf발생비교": "비교불가",
            "발생원인최종판정": "미확정",
        }

        if (
            "원본후보" in 역할별통계
            and "정합" in 역할별통계
        ):

            원본 = 역할별통계["원본후보"]
            정합 = 역할별통계["정합"]

            원본영상 = 역할별영상["원본후보"]
            정합영상 = 역할별영상["정합"]

            동일격자 = (
                원본영상["shape"] == 정합영상["shape"]
                and np.allclose(
                    원본영상["affine"],
                    정합영상["affine"],
                    atol=1e-4,
                    rtol=0
                )
            )

            원본포화 = (
                원본["양의65504수"]
                + 원본["음의65504수"]
            )

            정합포화 = (
                정합["양의65504수"]
                + 정합["음의65504수"]
            )

            원본Inf = (
                원본["양의Inf수"]
                + 원본["음의Inf수"]
            )

            정합Inf = (
                정합["양의Inf수"]
                + 정합["음의Inf수"]
            )

            def 발생상태(a, b):

                if a > 0 and b > 0:

                    return "양쪽에서관측"

                if a == 0 and b > 0:

                    return "정합영상에서만관측"

                if a > 0 and b == 0:

                    return "원본후보에서만관측"

                return "양쪽에서미관측"

            비교.update({
                "비교가능": True,
                "동일격자": 동일격자,
                "원본자료형": 원본영상["dtype"],
                "정합자료형": 정합영상["dtype"],
                "원본65504수": 원본포화,
                "정합65504수": 정합포화,
                "원본Inf수": 원본Inf,
                "정합Inf수": 정합Inf,
                "65504발생비교": 발생상태(
                    원본포화,
                    정합포화
                ),
                "Inf발생비교": 발생상태(
                    원본Inf,
                    정합Inf
                ),
                "원본음수비율_pct": 원본["음수비율_pct"],
                "정합음수비율_pct": 정합["음수비율_pct"],
                "원본최소": 원본["최소"],
                "정합최소": 정합["최소"],
                "원본최대": 원본["최대"],
                "정합최대": 정합["최대"],
                "발생원인최종판정": (
                    "전처리이력및원본출처확인필요"
                ),
            })

        비교결과.append(비교)

    # 장시간 실행 중 일부 결과가 유실되지 않도록 체크포인트 저장
    CSV저장(
        비교결과,
        "06_원본정합_특수값비교_진행중.csv"
    )


# =============================================================================
# 11. 원본 CTP 촬영 영상 후보의 헤더 검사
# =============================================================================

CTP헤더결과 = []

for 행 in CTP후보:

    try:

        경로 = Path(행["경로"])

        영상 = nib.load(str(경로))

        CTP헤더결과.append({
            **행,
            "shape": str(영상.shape),
            "차원수": len(영상.shape),
            "저장자료형": str(영상.get_data_dtype()),
            "spacing": str(영상.header.get_zooms()),
            "orientation": "".join(
                nib.aff2axcodes(영상.affine)
            ),
            "공간단위": 영상.header.get_xyzt_units()[0],
            "시간단위": 영상.header.get_xyzt_units()[1],
            "4D영상후보": len(영상.shape) == 4,
            "촬영범위판정": "미확정",
        })

    except Exception as e:

        CTP헤더결과.append({
            **행,
            "오류내용": str(e),
        })


# =============================================================================
# 12. 최종 결과 저장
# =============================================================================

CSV저장(
    비교결과,
    "06_원본정합_특수값비교.csv"
)

CSV저장(
    공간정보결과,
    "07_NIfTI_자료형_scaling_공간정보.csv"
)

CSV저장(
    값품질결과,
    "08_원본정합_관류값품질.csv"
)

CSV저장(
    특수값빈도결과,
    "09_이상값후보_빈도.csv"
)

CSV저장(
    단위결과,
    "10_관류단위_메타데이터검증.csv"
)

CSV저장(
    CTP헤더결과,
    "11_CTP촬영영상_헤더검사.csv"
)

CSV저장(
    오류결과,
    "12_처리오류.csv"
)

# 원본 경로를 검토하고 확정하기 위한 별도 템플릿
검토템플릿 = pd.DataFrame(
    원본경로결과
)[
    [
        "환자",
        "관류종류",
        "원본경로",
        "원본상태",
    ]
].rename(
    columns={
        "환자": "subject",
        "관류종류": "modality",
        "원본경로": "path",
    }
)

검토템플릿["source_evidence"] = ""

CSV저장(
    검토템플릿,
    "13_원본영상_수동확정용템플릿.csv"
)


# =============================================================================
# 13. 이전 STEP 27-89 결과 재현 여부
# =============================================================================

이전품질파일 = 이전결과폴더 / (
    "03_관류지도별_품질검증.csv"
)

이전대조결과 = []

if 이전품질파일.is_file():

    이전표 = CSV읽기(이전품질파일)

    이전조회 = {
        (r["환자"], r["관류종류"]): r
        for r in 이전표.to_dict("records")
    }

    for 행 in 값품질결과:

        if not (
            행["영상역할"] == "정합"
            and 행["값구분"] == "scaling적용후"
            and 행["분석범위"] == "동맥Atlas양성영역"
        ):

            continue

        key = (
            행["환자"],
            행["관류종류"]
        )

        이전 = 이전조회.get(key)

        if 이전 is None or 이전.get("분석영역기준") not in ("동맥 Atlas 양성 영역", "동맥Atlas양성영역"):
            continue
        if str(이전.get("독립촬영범위마스크존재", "")).strip().lower() in {"true", "1", "yes"}:
            continue

        현재Inf = (
            행["양의Inf수"]
            + 행["음의Inf수"]
        )

        이전대조결과.append({
            "환자": 행["환자"],
            "관류종류": 행["관류종류"],
            "기존Inf수": int(float(이전["Inf수"])),
            "현재Inf수": 현재Inf,
            "Inf수일치": (
                int(float(이전["Inf수"])) == 현재Inf
            ),
            "기존0값수": int(float(이전["0값수"])),
            "현재0값수": 행["0값수"],
            "0값수일치": (
                int(float(이전["0값수"]))
                == 행["0값수"]
            ),
            "기존음수값수": int(
                float(이전["음수값수"])
            ),
            "현재음수값수": 행["음수값수"],
            "음수값수일치": (
                int(float(이전["음수값수"]))
                == 행["음수값수"]
            ),
        })

CSV저장(
    이전대조결과,
    "14_이전27_89_품질검사재현대조.csv"
)


# =============================================================================
# 14. 관류지도별 최종 요약
# =============================================================================

품질DF = pd.DataFrame(값품질결과)

요약행 = []

if not 품질DF.empty:

    분석DF = 품질DF.loc[
        품질DF["값구분"] == "scaling적용후"
    ]

    for (역할, 종류, 범위), 그룹 in 분석DF.groupby(
        ["영상역할", "관류종류", "분석범위"]
    ):

        요약행.append({
            "영상역할": 역할,
            "관류종류": 종류,
            "분석범위": 범위,
            "환자수": int(그룹["환자"].nunique()),
            "NaN존재환자수": int(
                (그룹["NaN수"] > 0).sum()
            ),
            "Inf존재환자수": int(
                (
                    그룹["양의Inf수"]
                    + 그룹["음의Inf수"] > 0
                ).sum()
            ),
            "전체Inf수": int(
                그룹["양의Inf수"].sum()
                + 그룹["음의Inf수"].sum()
            ),
            "전체음의65504수": int(
                그룹["음의65504수"].sum()
            ),
            "음의65504존재환자수": int(
                (그룹["음의65504수"] > 0).sum()
            ),
            "전체양의65504수": int(
                그룹["양의65504수"].sum()
            ),
            "0값비율_중앙값": 유한숫자(
                그룹["0값비율_pct"].median()
            ),
            "음수비율_중앙값": 유한숫자(
                그룹["음수비율_pct"].median()
            ),
            "전체최소": 유한숫자(
                그룹["최소"].min()
            ),
            "전체최대": 유한숫자(
                그룹["최대"].max()
            ),
        })

CSV저장(
    요약행,
    "15_관류지도별_이상값요약.csv"
)


# =============================================================================
# 15. 재현성 및 최종 검증 요약
# =============================================================================

입력파일기록 = []

for 경로 in (
    분할파일,
    정합영상목록,
    원본확정목록,
):

    if 경로.is_file():

        입력파일기록.append({
            "경로": str(경로),
            "SHA256": SHA256(경로),
            "파일크기_bytes": 경로.stat().st_size,
        })

CSV저장(
    입력파일기록,
    "16_입력목록_재현성기록.csv"
)

요약 = {
    "개발군수": len(개발군),
    "보관군수": len(보관군),
    "기대관류지도수": len(개발군) * len(관류종류),
    "원본후보상태별수": dict(
        Counter(
            r["원본상태"]
            for r in 원본경로결과
        )
    ),
    "정합영상검사성공수": sum(
        r["정합검사성공"]
        for r in 비교결과
    ),
    "원본후보검사성공수": sum(
        r["원본검사성공"]
        for r in 비교결과
    ),
    "원본정합비교가능수": sum(
        r["비교가능"]
        for r in 비교결과
    ),
    "원본근거확정_비교성공수": sum(
        r["비교가능"]
        and r["원본상태"] == "사용자근거확정"
        for r in 비교결과
    ),
    "65504발생비교": dict(
        Counter(
            r["65504발생비교"]
            for r in 비교결과
        )
    ),
    "Inf발생비교": dict(
        Counter(
            r["Inf발생비교"]
            for r in 비교결과
        )
    ),
    "CTP관련파일후보수": len(CTP후보),
    "CTP_4D영상후보수": sum(
        r.get("4D영상후보", False)
        for r in CTP헤더결과
    ),
    "CTP_4D영상후보환자수": len({
        r["환자"]
        for r in CTP헤더결과
        if r.get("4D영상후보", False)
    }),
    "변환기록후보수": len(변환기록후보),
    "이전27_89재현대조수": len(이전대조결과),
    "이전27_89_Inf수불일치": sum(
        not r["Inf수일치"]
        for r in 이전대조결과
    ),
    "이전27_89_0값수불일치": sum(
        not r["0값수일치"]
        for r in 이전대조결과
    ),
    "이전27_89_음수값수불일치": sum(
        not r["음수값수일치"]
        for r in 이전대조결과
    ),
    "처리오류건수": len(오류결과),
    "실제CTP촬영범위": "미확정",
    "관류단위최종판정": "수동근거검토필요",
    "특수값최종판정": "수동근거검토필요",
    "관류값수정": False,
    "환자자동제외": False,
    "최종판정": "REVIEW",
}

JSON저장(
    요약,
    "17_최종검증요약.json"
)

print("\n" + "=" * 85)
print("관류지도별 이상값 요약")
print("=" * 85)

if 요약행:

    print(
        pd.DataFrame(요약행)
        .round(4)
        .to_string(index=False)
    )

print("\n" + "=" * 85)
print("STEP 27-89A. FINAL AUDIT SUMMARY")
print("=" * 85)

print(
    json.dumps(
        요약,
        ensure_ascii=False,
        indent=2
    )
)

print("\n저장 위치:", 저장폴더)
print("특수값 시각화:", 그림폴더)

print(
    "\n주의 1: -65504가 존재한다고 해서 "
    "float16 변환 오류가 확정되는 것은 아닙니다."
)

print(
    "주의 2: 원본 후보가 하나이더라도 "
    "실제 원본 영상임을 추가 검증해야 합니다."
)

print(
    "주의 3: 원본과 정합 영상의 이상값 개수 차이는 "
    "서로 다른 격자 및 분석 범위의 영향을 받을 수 있습니다."
)

print(
    "주의 4: 관류지도에 존재하는 음수와 0값을 "
    "임의로 제거하지 않았습니다."
)

print(
    "주의 5: 실제 촬영 범위는 "
    "STEP 27-89B에서 별도로 검증해야 합니다."
)

if 요약["정합영상검사성공수"] != 284:

    raise SystemExit(
        "정합 관류지도 검사 누락: 오류 기록을 확인하세요."
    )

