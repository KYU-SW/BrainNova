
# =============================================================================
# 27-89D. 관류 유효값 정책 최종 검증
# =============================================================================

from pathlib import Path
from datetime import datetime
import hashlib
import json
import re
import gc
import traceback
import os

import numpy as np
import pandas as pd
import nibabel as nib

from scipy import ndimage


# =============================================================================
# 1. 기본 설정
# =============================================================================

코드버전 = "27-89D-final-v2-환경맞춤"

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

영상목록파일 = 기준폴더 / (
    "27_89_ctp_audit_manifest.csv"
)

이전C3폴더 = 기준폴더 / (
    "27_89C_3_final_spatial_quality_audit_20261130_164042_746306"
)

기존D중간결과폴더 = 기준폴더 / (
    "27_89D_perfusion_policy_audit_"
    "20261130_134015_659348"
)

# 실행 셀에서 재개 경로를 전달합니다. 이 코드 파일은 변경 없이 유지합니다.
재개폴더 = os.environ.get("BRAINNOVA_27_89D_RESUME", "").strip()

관류종류목록 = [
    "CBF",
    "CBV",
    "MTT",
    "Tmax",
]

정책목록 = [
    "P0_FINITE",
    "P1_NO_65504",
    "P2_NONNEGATIVE",
    "P3_POSITIVE",
]

정책설명 = {
    "P0_FINITE": (
        "모든 관류지도에서 유한값만 유지"
    ),

    "P1_NO_65504": (
        "유한값 중 절댓값 65504 후보 제외"
    ),

    "P2_NONNEGATIVE": (
        "P1에서 CBF CBV MTT 음수 추가 제외. "
        "Tmax 음수는 유지"
    ),

    "P3_POSITIVE": (
        "P2에서 CBF CBV MTT 0 추가 제외. "
        "Tmax 0과 음수는 유지"
    ),
}

# 임상 기준이 아닌 저장값 분포 검사 기준입니다.

MTT극단값기준 = [
    100.0,
    1000.0,
    10000.0,
]

특수값65504 = 65504.0

AFFINE_ATOL = 1e-4

# 26-connectivity 연결요소 분석

연결구조 = np.ones(
    (3, 3, 3),
    dtype=np.uint8
)

# 임상적 합격 기준이 아니라
# 개발자료의 유효값 관측 가능성을 검토하기 위한 기준입니다.

포함률검토기준_pct = 80.0

print("=" * 90)
print("27-89D. 관류 유효값 정책 최종 검증")
print("=" * 90)


# =============================================================================
# 2. 공통 함수
# =============================================================================

def SHA256(경로):

    h = hashlib.sha256()

    with Path(경로).open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):

            h.update(block)

    return h.hexdigest()


def JSON읽기(경로):

    with Path(경로).open(
        encoding="utf-8"
    ) as f:

        return json.load(f)


def JSON저장(자료, 경로):

    경로 = Path(경로)

    임시경로 = 경로.with_suffix(
        경로.suffix + ".tmp"
    )

    with 임시경로.open(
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

    os.replace(
        임시경로,
        경로
    )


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

    경로 = 저장폴더 / 파일명

    임시경로 = 경로.with_suffix(
        경로.suffix + ".tmp"
    )

    DF.to_csv(
        임시경로,
        encoding="utf-8-sig",
        index=False
    )

    os.replace(
        임시경로,
        경로
    )


def 숫자(값):

    try:

        값 = float(값)

        return (
            값
            if np.isfinite(값)
            else None
        )

    except (TypeError, ValueError):

        return None


def 참값(값):

    return str(
        값
    ).strip().lower() in {
        "true", "1", "yes"
    }


def 비율_pct(분자, 분모):

    return (
        float(분자 / 분모 * 100.0)
        if 분모 > 0
        else None
    )


def 필수컬럼검증(
    DF,
    컬럼목록,
    이름
):

    누락 = set(컬럼목록) - set(
        DF.columns
    )

    if 누락:

        raise ValueError(
            f"{이름}: 필수 컬럼 누락 "
            f"{sorted(누락)}"
        )


def 파일정보(경로, 해시포함=False):

    경로 = Path(경로).resolve()

    if not 경로.is_file():

        raise FileNotFoundError(경로)

    stat = 경로.stat()

    결과 = {
        "경로": str(경로),
        "파일크기_bytes": int(stat.st_size),
        "수정시간_ns": int(stat.st_mtime_ns),
    }

    if 해시포함:

        결과["SHA256"] = SHA256(경로)

    return 결과


# =============================================================================
# 3. 환자 분할 검증
# =============================================================================

분할표 = CSV읽기(분할파일)

필수컬럼검증(
    분할표,
    ["subject", "split"],
    "환자 분할표"
)

if 분할표["subject"].duplicated().any():

    raise ValueError(
        "환자 분할표에 중복 환자 존재"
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

    raise ValueError(
        "개발군 71명 불일치"
    )

if len(보관군) != 18:

    raise ValueError(
        "보관군 18명 불일치"
    )

if 개발군 & 보관군:

    raise RuntimeError(
        "개발군과 보관군 중복"
    )


def 환자범위검증(
    DF,
    환자열,
    이름,
    전체필수=True,
    중복금지=False
):

    if DF[환자열].isna().any():

        raise ValueError(
            f"{이름}: 환자 ID 결측"
        )

    환자집합 = set(
        DF[환자열].astype(str)
    )

    if 환자집합 & 보관군:

        raise RuntimeError(
            f"{이름}: 보관군 포함"
        )

    if not 환자집합 <= 개발군:

        raise RuntimeError(
            f"{이름}: 개발군 외 환자 포함"
        )

    if 전체필수 and 환자집합 != 개발군:

        raise ValueError(
            f"{이름}: 개발군 구성 불일치"
        )

    if (
        중복금지
        and DF[환자열].duplicated().any()
    ):

        raise ValueError(
            f"{이름}: 환자 중복"
        )


def 환자경로검증(경로, 환자):

    if 환자 not in 개발군:

        raise RuntimeError(
            "개발군 외 영상 접근 차단"
        )

    if not isinstance(경로, (str, Path)) or not str(경로).strip():
        raise ValueError(f"{환자}: 입력표의 영상 경로가 비어 있습니다.")

    경로 = Path(경로).resolve()

    IDs = set(
        re.findall(
            r"sub-stroke\d+(?!\d)",
            str(경로).lower()
        )
    )

    if IDs != {환자}:

        raise RuntimeError(
            f"환자 ID와 영상 경로 불일치: "
            f"{환자} / {경로}"
        )

    if not 경로.is_file():

        raise FileNotFoundError(경로)

    return 경로


print(f"개발군: {len(개발군)}명")
print(f"보관군: {len(보관군)}명")
print("개발군-보관군 중복: 0명")


# =============================================================================
# 4. STEP 27-89C-3 최종 결과 확인
# =============================================================================

if not 이전C3폴더.is_dir():
    raise FileNotFoundError(f"27-89C-3의 완료 결과 폴더를 찾을 수 없습니다. {이전C3폴더}")

C3요약파일 = 이전C3폴더 / (
    "20_최종검증요약.json"
)

C3정책파일 = 이전C3폴더 / (
    "13_STEP27_89D_후속분석정책.json"
)

C3조건파일 = 이전C3폴더 / (
    "17_STEP27_89D_진행조건_검증.csv"
)

C3코호트파일 = 이전C3폴더 / (
    "11_코호트_유지및데이터접근관리표.csv"
)

C3설정파일 = 이전C3폴더 / (
    "19_실험설정.json"
)

C3요약 = JSON읽기(C3요약파일)
if (
    C3요약.get("개발군수") != len(개발군)
    or C3요약.get("보관군수") != len(보관군)
    or C3요약.get("STEP27_89D진행가능") is not True
    or C3요약.get("최종모델학습승인") is not False
    or C3요약.get("환자자동제외수") != 0
    or C3요약.get("보관군영상사용") is not False
    or C3요약.get("보관군정답사용") is not False
):
    raise RuntimeError(f"27-89C-3 요약이 진행 조건과 일치하지 않습니다. {C3요약파일}")

C3정책 = JSON읽기(C3정책파일)
C3설정 = JSON읽기(C3설정파일)

C3진행조건 = CSV읽기(
    C3조건파일
)

필수컬럼검증(
    C3진행조건,
    ["검증조건", "충족", "필수조건"],
    "27-89C-3 진행 조건"
)

필수조건표 = C3진행조건.loc[
    C3진행조건["필수조건"].map(참값)
]

if (
    len(필수조건표) != 9
    or not 필수조건표["충족"].map(
        참값
    ).all()
):

    raise RuntimeError(
        "27-89C-3 필수 진행 조건 미충족"
    )

# 이전 분석 정책과 이번 실험의 일치 여부

assert C3정책["team_model_integration"] is False

assert (
    C3정책["cohort"][
        "automatic_patient_exclusion"
    ] is False
)

assert (
    C3정책["analysis_domain"][
        "hard_exclusion_using_atlas"
    ] is False
)

assert (
    C3정책["analysis_domain"][
        "hard_exclusion_using_geometry_candidate"
    ] is False
)

assert (
    C3정책["analysis_domain"][
        "hard_exclusion_using_dynamic_candidate"
    ] is False
)

assert (
    C3정책["perfusion"][
        "replace_invalid_values_with_zero"
    ] is False
)

assert (
    C3정책["perfusion"][
        "clinical_perfusion_thresholds_approved"
    ] is False
)

assert (
    C3정책["model_training"][
        "use_QC_table_as_model_input"
    ] is False
)

C3코호트 = CSV읽기(C3코호트파일)

필수컬럼검증(
    C3코호트,
    [
        "subject",
        "split",
        "retain_in_cohort",
        "auto_exclude",
        "allow_final_holdout_evaluation_now",
    ],
    "27-89C-3 코호트 관리표"
)

if C3코호트["subject"].duplicated().any():

    raise RuntimeError(
        "코호트 관리표 중복"
    )

if set(
    C3코호트.loc[
        C3코호트["split"] == "개발자료",
        "subject"
    ].astype(str)
) != 개발군:

    raise RuntimeError(
        "C3 개발군 구성 불일치"
    )

if set(
    C3코호트.loc[
        C3코호트["split"] == "보관평가자료",
        "subject"
    ].astype(str)
) != 보관군:

    raise RuntimeError(
        "C3 보관군 구성 불일치"
    )

if not C3코호트[
    "retain_in_cohort"
].map(참값).all():

    raise RuntimeError(
        "코호트 유지 정책 불일치"
    )

if C3코호트[
    "auto_exclude"
].map(참값).any():

    raise RuntimeError(
        "환자 자동 제외 설정 존재"
    )

if C3코호트[
    "allow_final_holdout_evaluation_now"
].map(참값).any():

    raise RuntimeError(
        "보관군 평가 허용 설정 발견"
    )

print("\n27-89C-3 결과:", 이전C3폴더)
print("27-89C-3 필수 진행 조건: PASS")
print("후속 분석 정책 확인: PASS")


# =============================================================================
# 5. 이전 결과 연결 관계 확인
# =============================================================================

이전연결 = C3설정[
    "previous_result_directories"
]

# C-3에 실제로 연결된 이전 단계의 결과를 동일하게 사용합니다.
이전A폴더 = Path(이전연결["27-89A"]).resolve()
이전B폴더 = Path(이전연결["27-89B"]).resolve()
이전C2폴더 = Path(이전연결["27-89C-2"]).resolve()

이전A특수값파일 = 이전A폴더 / (
    "06_원본정합_특수값비교.csv"
)

이전A특수값 = CSV읽기(
    이전A특수값파일
)

필수컬럼검증(
    이전A특수값,
    [
        "환자",
        "관류종류",
        "정합Inf수",
        "정합65504수",
    ],
    "27-89A 관류 특수값"
)

환자범위검증(
    이전A특수값,
    "환자",
    "27-89A 관류 특수값"
)

이전A특수값["관류종류"] = (
    이전A특수값["관류종류"]
    .astype(str)
    .str.upper()
)

if 이전A특수값.duplicated(
    ["환자", "관류종류"]
).any():

    raise RuntimeError(
        "27-89A 관류 기록 중복"
    )

if len(이전A특수값) != 284:

    raise RuntimeError(
        "27-89A 관류 기록 수 불일치"
    )

for 환자, G in 이전A특수값.groupby("환자"):

    if set(G["관류종류"]) != {
        "CBF", "CBV", "MTT", "TMAX"
    }:

        raise RuntimeError(
            f"{환자}: 이전 관류지도 구성 불일치"
        )

이전A특수값 = 이전A특수값.set_index(
    ["환자", "관류종류"]
)


# =============================================================================
# 6. 의료영상 Manifest 및 후보 마스크 연결
# =============================================================================

영상목록 = CSV읽기(
    영상목록파일
)

필수컬럼검증(
    영상목록,
    [
        "subject",
        "CT",
        "CTA",
        "CBF",
        "CBV",
        "MTT",
        "Tmax",
        "DWI_MASK",
        "ATLAS",
    ],
    "영상 Manifest"
)

환자범위검증(
    영상목록,
    "subject",
    "영상 Manifest",
    중복금지=True
)

영상목록 = 영상목록.set_index(
    "subject"
)

후보마스크파일 = 이전B폴더 / (
    "09_후보마스크_저장경로.csv"
)

후보마스크표 = CSV읽기(
    후보마스크파일
)

필수컬럼검증(
    후보마스크표,
    [
        "환자",
        "후보마스크",
        "경로",
    ],
    "27-89B 후보 마스크"
)

환자범위검증(
    후보마스크표,
    "환자",
    "27-89B 후보 마스크"
)

if 후보마스크표.duplicated(
    ["환자", "후보마스크"]
).any():

    raise RuntimeError(
        "후보 마스크 중복"
    )

후보마스크표 = 후보마스크표.set_index(
    ["환자", "후보마스크"]
)

C2영상경로파일 = 이전C2폴더 / (
    "01_공통영상_경로검증.csv"
)

C2영상경로 = CSV읽기(
    C2영상경로파일
)

필수컬럼검증(
    C2영상경로,
    [
        "환자",
        "BrainnetomeAtlas",
    ],
    "27-89C-2 영상 경로"
)

환자범위검증(
    C2영상경로,
    "환자",
    "27-89C-2 영상 경로",
    중복금지=True
)

C2영상경로 = C2영상경로.set_index(
    "환자"
)


# =============================================================================
# 7. 실제 입력 경로 및 재현성 기록
# =============================================================================

입력경로 = {}
영상입력기록 = []

for 환자 in sorted(개발군):

    row = 영상목록.loc[환자]

    경로목록 = {}

    for 역할 in [
        "CT",
        "CBF",
        "CBV",
        "MTT",
        "Tmax",
        "DWI_MASK",
        "ATLAS",
    ]:

        경로목록[역할] = 환자경로검증(
            row[역할],
            환자
        )

    경로목록["Brainnetome"] = 환자경로검증(
        C2영상경로.loc[
            환자,
            "BrainnetomeAtlas"
        ],
        환자
    )

    for 역할, 후보 in (
        ("Geometry", "geometry_candidate"),
        ("Dynamic", "dynamic_candidate"),
    ):

        경로목록[역할] = 환자경로검증(
            후보마스크표.loc[
                (환자, 후보),
                "경로"
            ],
            환자
        )

    입력경로[환자] = 경로목록

    for 역할, 경로 in 경로목록.items():

        영상입력기록.append({
            "환자": 환자,
            "영상역할": 역할,
            **파일정보(경로),
        })

이전병변파일 = 이전C2폴더 / (
    "08_Atlas별_병변포함률.csv"
)

이전병변 = CSV읽기(이전병변파일)
필수컬럼검증(
    이전병변, ["환자", "Atlas종류", "병변전체부피_mL"], "기존 병변 부피"
)

이전병변 = 이전병변.loc[
    이전병변["Atlas종류"]
    == "동맥Atlas",
    [
        "환자",
        "병변전체부피_mL",
    ]
].copy()

환자범위검증(
    이전병변,
    "환자",
    "기존 병변 부피",
    중복금지=True
)

메타데이터파일목록 = [
    분할파일,
    영상목록파일,
    C3요약파일,
    C3정책파일,
    C3조건파일,
    C3코호트파일,
    C3설정파일,
    이전A특수값파일,
    후보마스크파일,
    C2영상경로파일,
    이전병변파일,
]

메타데이터입력기록 = [
    파일정보(
        p,
        해시포함=True
    )
    for p in 메타데이터파일목록
]

실험설정 = {
    "코드버전": 코드버전,
    "실행코드_SHA256": SHA256(
        Path(__file__)
    ),

    "개발군": sorted(개발군),
    "보관군": sorted(보관군),

    "사용한27_89C_3": str(
        이전C3폴더
    ),

    "사용한27_89A": str(
        이전A폴더
    ),

    "사용한27_89B": str(
        이전B폴더
    ),

    "사용한27_89C_2": str(
        이전C2폴더
    ),

    "정책목록": 정책목록,
    "정책설명": 정책설명,

    "MTT극단값기준": MTT극단값기준,
    "특수값65504": 특수값65504,

    "포함률검토기준_pct": (
        포함률검토기준_pct
    ),

    "연결요소방식": 26,
    "Affine_atol": AFFINE_ATOL,

    "임상기준확정": False,
    "독립전체뇌마스크확정": False,

    "원본영상수정": False,
    "환자자동제외": False,
    "모델학습": False,
    "팀원모델통합": False,

    "메타데이터입력": (
        메타데이터입력기록
    ),

    "영상입력": 영상입력기록,

    "영상재현성기준": (
        "경로 파일크기 수정시간 기준. "
        "전체 NIfTI 내용 SHA256은 미계산."
    ),
}

실험서명 = hashlib.sha256(
    json.dumps(
        실험설정,
        ensure_ascii=False,
        sort_keys=True
    ).encode("utf-8")
).hexdigest()


# =============================================================================
# 8. 새로운 실행 또는 중단 결과 재사용
# =============================================================================

if 재개폴더:

    저장폴더 = Path(
        재개폴더
    ).resolve()

    설정파일 = 저장폴더 / "00_실험설정.json"
    if not 설정파일.is_file():
        raise FileNotFoundError(f"이 수정본이 생성한 결과 폴더의 실험 설정을 찾을 수 없습니다. {설정파일}")
    이전설정 = JSON읽기(설정파일)

    if 이전설정.get(
        "실험서명"
    ) != 실험서명:

        raise RuntimeError(
            "기존 실행의 입력 또는 설정이 "
            "현재 실행과 다릅니다. "
            "자동 재사용을 중단합니다."
        )

    print("\n기존 수정본 실행 재개")

else:

    저장폴더 = 기준폴더 / (
        f"27_89D_final_perfusion_policy_audit_"
        f"{datetime.now():%Y%m%d_%H%M%S_%f}"
    )

    저장폴더.mkdir(
        parents=True,
        exist_ok=False
    )

    JSON저장(
        {
            "실험서명": 실험서명,
            **실험설정,
        },
        저장폴더 /
        "00_실험설정.json"
    )

체크포인트폴더 = 저장폴더 / (
    "patient_checkpoints"
)

체크포인트폴더.mkdir(
    exist_ok=True
)

print("\n저장 위치:", 저장폴더)
print("실험 서명:", 실험서명)


# =============================================================================
# 9. 기존 27-89D 중간 결과 보존 및 목록 확인
# =============================================================================

기존중간결과기록 = []

if 기존D중간결과폴더.is_dir():

    for 경로 in sorted(
        기존D중간결과폴더.iterdir()
    ):

        기존중간결과기록.append({
            "파일명": 경로.name,
            "경로": str(경로),
            "구분": (
                "파일"
                if 경로.is_file()
                else "폴더"
            ),
            "파일크기_bytes": (
                경로.stat().st_size
                if 경로.is_file()
                else None
            ),
            "기존결과자동재사용": False,
            "기존결과수정": False,
        })

    print(
        "\n기존 27-89D 중간 결과 보존:",
        기존D중간결과폴더
    )

CSV저장(
    기존중간결과기록,
    "01_기존27_89D_중간결과목록.csv"
)

CSV저장(
    영상입력기록,
    "02_입력영상_경로및재현성기록.csv"
)

CSV저장(
    메타데이터입력기록,
    "03_입력메타데이터_SHA256.csv"
)


# =============================================================================
# 10. NIfTI 영상 읽기 및 격자 검증
# =============================================================================

실제영상접근환자 = set()


def 영상객체읽기(
    경로,
    환자
):

    경로 = 환자경로검증(
        경로,
        환자
    )

    img = nib.load(
        str(경로),
        mmap=True
    )

    실제영상접근환자.add(
        환자
    )

    if len(img.shape) != 3:

        raise ValueError(
            f"3D 영상이 아닙니다: "
            f"{경로} / {img.shape}"
        )

    if not np.isfinite(
        img.affine
    ).all():

        raise ValueError(
            f"Affine 비유한값: {경로}"
        )

    if abs(
        np.linalg.det(
            img.affine[:3, :3]
        )
    ) < 1e-8:

        raise ValueError(
            f"Affine 특이행렬: {경로}"
        )

    return img


def 동일격자(A, B):

    return bool(
        A.shape == B.shape
        and np.allclose(
            A.affine,
            B.affine,
            atol=AFFINE_ATOL,
            rtol=0
        )
    )


def 격자일치영상읽기(
    경로,
    환자,
    기준영상,
    역할
):

    img = 영상객체읽기(
        경로,
        환자
    )

    if not 동일격자(
        img,
        기준영상
    ):

        raise RuntimeError(
            f"{환자} / {역할}: CT 격자 불일치"
        )

    arr = img.get_fdata(
        dtype=np.float32,
        caching="unchanged"
    )

    return arr, img


def 이진마스크읽기(
    경로,
    환자,
    기준영상,
    역할
):

    arr, img = 격자일치영상읽기(
        경로,
        환자,
        기준영상,
        역할
    )

    if not np.isfinite(arr).all():

        raise ValueError(
            f"{역할}: 비유한값 존재"
        )

    if not np.all(
        (arr == 0)
        |
        (arr == 1)
    ):

        raise ValueError(
            f"{역할}: 비이진 마스크"
        )

    결과 = arr.astype(bool)

    del arr

    return 결과


def Atlas양성영역읽기(
    경로,
    환자,
    기준영상,
    역할
):

    arr, img = 격자일치영상읽기(
        경로,
        환자,
        기준영상,
        역할
    )

    if not np.isfinite(arr).all():

        raise ValueError(
            f"{역할}: 비유한값"
        )

    if (
        (arr < 0).any()
        or not np.allclose(
            arr,
            np.rint(arr),
            atol=1e-5,
            rtol=0
        )
    ):

        raise ValueError(
            f"{역할}: 라벨값 오류"
        )

    결과 = arr > 0

    if not 결과.any():

        raise ValueError(
            f"{역할}: 빈 Atlas"
        )

    del arr

    return 결과


# =============================================================================
# 11. 관류지도별 유효값 정책
# =============================================================================

def 유효값마스크(
    배열,
    관류종류,
    정책
):

    # NaN 및 ±Inf는 모든 정책에서 제외합니다.

    유효 = np.isfinite(배열)

    if 정책 == "P0_FINITE":

        return 유효

    # 65504는 자료형 포화 또는 특수값 후보입니다.
    # 실제 발생 원인이 확정된 것은 아닙니다.

    유효 &= (
        np.abs(배열)
        != 특수값65504
    )

    if 정책 == "P1_NO_65504":

        return 유효

    # 물리적 비음수 조건은 탐색 정책입니다.
    # 실제 단위와 저장 정의를 검증한 것은 아닙니다.

    if 관류종류 in {
        "CBF", "CBV", "MTT"
    }:

        if 정책 == "P2_NONNEGATIVE":

            유효 &= 배열 >= 0

        elif 정책 == "P3_POSITIVE":

            유효 &= 배열 > 0

        else:

            raise ValueError(
                f"알 수 없는 정책: {정책}"
            )

    elif 관류종류 == "Tmax":

        if 정책 not in {
            "P2_NONNEGATIVE",
            "P3_POSITIVE"
        }:

            raise ValueError(
                f"알 수 없는 정책: {정책}"
            )

        # Tmax 음수와 0의 실제 의미가
        # 아직 확정되지 않았으므로 유지합니다.

    return 유효


# =============================================================================
# 12. 관류 저장값 분포 검사
# =============================================================================

def 관류값통계(
    환자,
    관류종류,
    배열,
    분석마스크,
    분석영역명
):

    값 = (
        배열.ravel()
        if 분석마스크 is None
        else 배열[분석마스크]
    )

    전체수 = int(값.size)

    유한 = np.isfinite(값)

    정상수치 = 값[유한]

    유한수 = int(유한.sum())

    NaN수 = int(
        np.isnan(값).sum()
    )

    양Inf수 = int(
        np.isposinf(값).sum()
    )

    음Inf수 = int(
        np.isneginf(값).sum()
    )

    음수수 = int(
        (정상수치 < 0).sum()
    )

    영값수 = int(
        (정상수치 == 0).sum()
    )

    양수수 = int(
        (정상수치 > 0).sum()
    )

    특수65504수 = int(
        (
            np.abs(정상수치)
            == 특수값65504
        ).sum()
    )

    if 전체수 != (
        유한수 + NaN수 +
        양Inf수 + 음Inf수
    ):

        raise RuntimeError(
            "전체 voxel 집계 불일치"
        )

    if 유한수 != (
        음수수 + 영값수 + 양수수
    ):

        raise RuntimeError(
            "유한값 부호 집계 불일치"
        )

    결과 = {
        "환자": 환자,
        "관류종류": 관류종류,
        "분석영역": 분석영역명,

        "전체voxel수": 전체수,
        "유한값수": 유한수,

        "NaN수": NaN수,
        "양Inf수": 양Inf수,
        "음Inf수": 음Inf수,

        "Inf수": (
            양Inf수 + 음Inf수
        ),

        "음수수": 음수수,
        "0값수": 영값수,
        "양수수": 양수수,
        "특수65504수": 특수65504수,

        "유한값비율_pct": 비율_pct(
            유한수,
            전체수
        ),

        "음수비율_pct": 비율_pct(
            음수수,
            전체수
        ),

        "0값비율_pct": 비율_pct(
            영값수,
            전체수
        ),

        "특수65504비율_pct": 비율_pct(
            특수65504수,
            전체수
        ),

        "실제물리단위확정": False,
    }

    if 유한수 > 0:

        백분위수 = np.percentile(
            정상수치,
            [0, 1, 5, 25, 50, 75, 95, 99, 100]
        )

        for 이름, 값 in zip(
            [
                "최소",
                "P01",
                "P05",
                "P25",
                "중앙값",
                "P75",
                "P95",
                "P99",
                "최대",
            ],
            백분위수
        ):

            결과[이름] = float(값)

    else:

        for 이름 in [
            "최소",
            "P01",
            "P05",
            "P25",
            "중앙값",
            "P75",
            "P95",
            "P99",
            "최대",
        ]:

            결과[이름] = None

    return 결과


# =============================================================================
# 13. 유효값 정책별 영역 포함률
# =============================================================================

def 정책영역통계(
    환자,
    관류종류,
    정책,
    유효마스크,
    분석영역,
    영역명,
    voxel_ml
):

    if 분석영역 is None:

        전체수 = int(
            유효마스크.size
        )

        유효수 = int(
            유효마스크.sum()
        )

    else:

        전체수 = int(
            분석영역.sum()
        )

        유효수 = int(
            (
                유효마스크
                &
                분석영역
            ).sum()
        )

    return {
        "환자": 환자,
        "관류종류": 관류종류,
        "정책": 정책,
        "분석영역": 영역명,

        "전체voxel수": 전체수,
        "유효voxel수": 유효수,

        "제외후보voxel수": (
            전체수 - 유효수
        ),

        "유효값비율_pct": 비율_pct(
            유효수,
            전체수
        ),

        "전체영역부피_mL": float(
            전체수 * voxel_ml
        ),

        "유효값부피_mL": float(
            유효수 * voxel_ml
        ),

        "제외후보부피_mL": float(
            (전체수 - 유효수) * voxel_ml
        ),

        "실제촬영범위확정": False,
        "학습영역강제제외": False,
    }


# =============================================================================
# 14. 병변 크기별 연결요소 유효값 포함률
# =============================================================================

def 병변크기그룹(부피):

    if 부피 <= 1.0:

        return "LE_1mL"

    if 부피 <= 5.0:

        return "GT_1_LE_5mL"

    return "GT_5mL"


def 병변연결요소통계(
    환자,
    관류종류,
    정책,
    병변라벨,
    병변마스크,
    연결요소수,
    병변별voxel수,
    유효마스크,
    voxel_ml
):

    if 연결요소수 == 0:

        return []

    선택 = (
        병변마스크
        &
        유효마스크
    )

    유효집계 = np.bincount(
        병변라벨[선택],
        minlength=연결요소수 + 1
    )

    결과 = []

    for label_id in range(
        1,
        연결요소수 + 1
    ):

        전체수 = int(
            병변별voxel수[label_id]
        )

        유효수 = int(
            유효집계[label_id]
        )

        부피 = float(
            전체수 * voxel_ml
        )

        포함률 = 비율_pct(
            유효수,
            전체수
        )

        결과.append({
            "환자": 환자,
            "병변연결요소ID": label_id,
            "관류종류": 관류종류,
            "정책": 정책,

            "병변크기그룹": (
                병변크기그룹(부피)
            ),

            "병변전체voxel수": 전체수,
            "병변부피_mL": 부피,

            "유효값voxel수": 유효수,

            "유효값병변부피_mL": float(
                유효수 * voxel_ml
            ),

            "병변유효값포함률_pct": 포함률,

            "포함률0": (
                유효수 == 0
            ),

            "포함률100": (
                유효수 == 전체수
            ),

            "포함률80미만": (
                포함률 is not None
                and 포함률 <
                포함률검토기준_pct
            ),

            "모델병변검출여부": None,
            "실제촬영범위확정": False,
            "정답기반QC전용": True,
        })

    return 결과


# =============================================================================
# 15. 환자별 관류 유효값 정책 검사
# =============================================================================

def 환자분석(환자):

    경로 = 입력경로[환자]

    CT영상 = 영상객체읽기(
        경로["CT"],
        환자
    )

    if (
        CT영상.header.get_xyzt_units()[0]
        != "mm"
    ):

        raise RuntimeError(
            f"{환자}: CT 공간단위 mm 미확정"
        )

    voxel_ml = float(
        abs(
            np.linalg.det(
                CT영상.affine[:3, :3]
            )
        ) / 1000.0
    )

    if voxel_ml <= 0:

        raise RuntimeError(
            "voxel 부피 오류"
        )

    병변 = 이진마스크읽기(
        경로["DWI_MASK"],
        환자,
        CT영상,
        "DWI_MASK"
    )

    동맥Atlas = Atlas양성영역읽기(
        경로["ATLAS"],
        환자,
        CT영상,
        "ArterialAtlas"
    )

    Brainnetome = Atlas양성영역읽기(
        경로["Brainnetome"],
        환자,
        CT영상,
        "Brainnetome"
    )

    Geometry = 이진마스크읽기(
        경로["Geometry"],
        환자,
        CT영상,
        "Geometry"
    )

    Dynamic = 이진마스크읽기(
        경로["Dynamic"],
        환자,
        CT영상,
        "Dynamic"
    )

    후보교집합 = (
        Geometry
        &
        Dynamic
    )

    # Atlas 영역 및 촬영 범위 후보는
    # 별도의 진단 영역으로만 사용합니다.
    #
    # 환자 또는 voxel의 최종 학습 범위를
    # 이 마스크로 제한하지 않습니다.

    분석영역 = {
        "WHOLE_GRID": None,
        "ARTERIAL_ATLAS": 동맥Atlas,
        "BRAINNETOME_ATLAS": Brainnetome,
        "GEOMETRY_CANDIDATE": Geometry,
        "DYNAMIC_CANDIDATE": Dynamic,
        "GEOMETRY_DYNAMIC_INTERSECTION": 후보교집합,
        "REFERENCE_LESION": 병변,
    }

    병변라벨, 연결요소수 = ndimage.label(
        병변,
        structure=연결구조
    )

    병변별voxel수 = np.bincount(
        병변라벨[병변],
        minlength=연결요소수 + 1
    )

    if int(
        병변별voxel수[1:].sum()
    ) != int(병변.sum()):

        raise RuntimeError(
            "연결요소 병변 voxel 집계 불일치"
        )

    지도통계 = []
    정책통계 = []
    병변통계 = []
    MTT통계 = []
    재현성통계 = []
    공간정보 = []
    공통유효성 = []

    # 각 정책에서 관류지도 4종 모두
    # 유효한 voxel의 위치를 기록합니다.
    #
    # 이 값도 실제 촬영 범위가 아닌
    # 수치적 유효성 후보입니다.

    공통유효마스크 = {
        정책: np.ones(
            CT영상.shape,
            dtype=bool
        )
        for 정책 in 정책목록
    }

    for 관류종류 in 관류종류목록:

        print(
            f"    {관류종류} 검사",
            flush=True
        )

        arr, img = 격자일치영상읽기(
            경로[관류종류],
            환자,
            CT영상,
            관류종류
        )

        qform, qcode = img.get_qform(
            coded=True
        )

        sform, scode = img.get_sform(
            coded=True
        )

        qs일치 = None

        if qcode > 0 and scode > 0:

            qs일치 = bool(
                np.allclose(
                    qform,
                    sform,
                    atol=1e-3,
                    rtol=0
                )
            )

        공간정보.append({
            "환자": 환자,
            "관류종류": 관류종류,
            "shape": str(img.shape),
            "저장자료형": str(
                img.get_data_dtype()
            ),
            "orientation": "".join(
                nib.aff2axcodes(
                    img.affine
                )
            ),
            "공간단위": (
                img.header.get_xyzt_units()[0]
            ),
            "qform_code": int(qcode),
            "sform_code": int(scode),
            "qform_sform일치": qs일치,
            "CT격자일치": True,

            "dataobj_slope": 숫자(
                getattr(
                    img.dataobj,
                    "slope",
                    None
                )
            ),

            "dataobj_intercept": 숫자(
                getattr(
                    img.dataobj,
                    "inter",
                    None
                )
            ),

            "관류물리단위확정": False,
        })

        # ---------------------------------------------------------------------
        # A. 관류지도 수치 분포 검사
        # ---------------------------------------------------------------------

        전체격자통계 = None

        for 영역명, 영역 in 분석영역.items():

            결과 = 관류값통계(
                환자,
                관류종류,
                arr,
                영역,
                영역명
            )

            지도통계.append(결과)

            if 영역명 == "WHOLE_GRID":

                전체격자통계 = 결과

        # ---------------------------------------------------------------------
        # B. 이전 27-89A 결과 재현성
        # ---------------------------------------------------------------------

        이전 = 이전A특수값.loc[
            (
                환자,
                관류종류.upper()
            )
        ]

        이전Inf = int(
            이전["정합Inf수"]
        )

        이전65504 = int(
            이전["정합65504수"]
        )

        현재Inf = int(
            전체격자통계["Inf수"]
        )

        현재65504 = int(
            전체격자통계["특수65504수"]
        )

        재현성통계.append({
            "환자": 환자,
            "관류종류": 관류종류,

            "이전Inf수": 이전Inf,
            "현재Inf수": 현재Inf,

            "Inf재현성일치": (
                이전Inf == 현재Inf
            ),

            "이전65504수": 이전65504,
            "현재65504수": 현재65504,

            "65504재현성일치": (
                이전65504 == 현재65504
            ),

            "비교범위": "전체 영상 격자",
        })

        # ---------------------------------------------------------------------
        # C. 정책별 유효값 분석
        # ---------------------------------------------------------------------

        이전유효 = None

        for 정책 in 정책목록:

            유효 = 유효값마스크(
                arr,
                관류종류,
                정책
            )

            if 이전유효 is not None:

                if np.any(
                    유효
                    &
                    ~이전유효
                ):

                    raise RuntimeError(
                        "정책별 유효값 포함 관계 오류"
                    )

            이전유효 = 유효

            공통유효마스크[
                정책
            ] &= 유효

            for 영역명, 영역 in (
                분석영역.items()
            ):

                정책통계.append(
                    정책영역통계(
                        환자,
                        관류종류,
                        정책,
                        유효,
                        영역,
                        영역명,
                        voxel_ml
                    )
                )

            병변통계.extend(
                병변연결요소통계(
                    환자,
                    관류종류,
                    정책,
                    병변라벨,
                    병변,
                    연결요소수,
                    병변별voxel수,
                    유효,
                    voxel_ml
                )
            )

        del 이전유효
        del 유효

        # ---------------------------------------------------------------------
        # D. MTT 극단값 민감도 검사
        # ---------------------------------------------------------------------

        if 관류종류 == "MTT":

            유한 = np.isfinite(arr)

            for 기준 in MTT극단값기준:

                극단값 = (
                    유한
                    &
                    (
                        np.abs(arr)
                        > 기준
                    )
                )

                for 영역명, 영역 in (
                    분석영역.items()
                ):

                    전체수 = (
                        int(arr.size)
                        if 영역 is None
                        else int(영역.sum())
                    )

                    극단값수 = (
                        int(극단값.sum())
                        if 영역 is None
                        else int(
                            (
                                극단값
                                &
                                영역
                            ).sum()
                        )
                    )

                    MTT통계.append({
                        "환자": 환자,
                        "분석영역": 영역명,

                        "절댓값탐색기준": float(
                            기준
                        ),

                        "전체voxel수": 전체수,

                        "극단값voxel수": (
                            극단값수
                        ),

                        "극단값비율_pct": 비율_pct(
                            극단값수,
                            전체수
                        ),

                        "임상적정상범위기준": False,
                        "자동제거수행": False,
                    })

                del 극단값

            del 유한

        del arr, img

        gc.collect()

    # -------------------------------------------------------------------------
    # E. 네 관류지도 공통 유효값 검사
    # -------------------------------------------------------------------------

    for 정책 in 정책목록:

        유효 = 공통유효마스크[
            정책
        ]

        for 영역명, 영역 in (
            분석영역.items()
        ):

            공통유효성.append(
                정책영역통계(
                    환자,
                    "ALL_FOUR_MAPS",
                    정책,
                    유효,
                    영역,
                    영역명,
                    voxel_ml
                )
            )

        병변통계.extend(
            병변연결요소통계(
                환자,
                "ALL_FOUR_MAPS",
                정책,
                병변라벨,
                병변,
                연결요소수,
                병변별voxel수,
                유효,
                voxel_ml
            )
        )

    # -------------------------------------------------------------------------
    # F. 후보 촬영 범위와 수치 유효성의 교차 분석
    # -------------------------------------------------------------------------

    # 실제 촬영 범위 확정이 아니라,
    # 서로 다른 후보 조건의 민감도를 평가합니다.

    후보조합통계 = []

    후보조건 = {
        "NO_COVERAGE_RESTRICTION": None,
        "GEOMETRY_DIAGNOSTIC": Geometry,
        "DYNAMIC_DIAGNOSTIC": Dynamic,
        "INTERSECTION_DIAGNOSTIC": 후보교집합,
    }

    전체병변voxel수 = int(
        병변.sum()
    )

    for 정책 in 정책목록:

        유효 = 공통유효마스크[
            정책
        ]

        for 후보이름, 후보 in (
            후보조건.items()
        ):

            if 후보 is None:

                선택 = 유효

            else:

                선택 = (
                    유효
                    &
                    후보
                )

            유효병변수 = int(
                (
                    병변
                    &
                    선택
                ).sum()
            )

            후보조합통계.append({
                "환자": 환자,
                "정책": 정책,
                "촬영범위후보조건": 후보이름,

                "전체병변voxel수": (
                    전체병변voxel수
                ),

                "유효병변voxel수": (
                    유효병변수
                ),

                "병변포함률_pct": 비율_pct(
                    유효병변수,
                    전체병변voxel수
                ),

                "전체병변부피_mL": float(
                    전체병변voxel수
                    * voxel_ml
                ),

                "유효병변부피_mL": float(
                    유효병변수
                    * voxel_ml
                ),

                "실제촬영범위확정": False,
                "최종학습마스크사용": False,
                "정답기반정책최적화": False,
            })

    # -------------------------------------------------------------------------
    # G. 환자별 요약
    # -------------------------------------------------------------------------

    요약 = {
        "환자": 환자,

        "검사성공": True,

        "영상격자일치": True,

        "전체격자voxel수": int(
            np.prod(CT영상.shape)
        ),

        "voxel부피_mL": voxel_ml,

        "병변전체voxel수": (
            전체병변voxel수
        ),

        "병변전체부피_mL": float(
            전체병변voxel수
            * voxel_ml
        ),

        "병변연결요소수": int(
            연결요소수
        ),

        "관류지도검사수": len(
            재현성통계
        ),

        "Inf재현성불일치수": sum(
            not r["Inf재현성일치"]
            for r in 재현성통계
        ),

        "65504재현성불일치수": sum(
            not r["65504재현성일치"]
            for r in 재현성통계
        ),

        "관류물리단위확정": False,
        "실제CTP촬영범위확정": False,

        "최종학습영역확정": False,
        "최종유효값정책확정": False,

        "환자자동제외": False,
        "원본영상수정": False,

        "상태": "AUDIT_COMPLETE",
    }

    결과 = {
        "실험서명": 실험서명,
        "환자": 환자,
        "완료": True,

        "환자요약": 요약,

        "지도통계": 지도통계,
        "정책통계": 정책통계,

        "병변통계": 병변통계,

        "MTT통계": MTT통계,
        "재현성통계": 재현성통계,
        "공간정보": 공간정보,

        "공통유효성": 공통유효성,

        "후보조합통계": 후보조합통계,
    }

    return 결과


# =============================================================================
# 16. 환자별 체크포인트 검증
# =============================================================================

def 체크포인트검증(
    결과,
    환자
):

    if (
        결과.get("실험서명")
        != 실험서명
    ):

        raise ValueError(
            "체크포인트 실험 서명 불일치"
        )

    if 결과.get("환자") != 환자:

        raise ValueError(
            "체크포인트 환자 ID 불일치"
        )

    if 결과.get("완료") is not True:

        raise ValueError(
            "체크포인트 미완료"
        )

    요약 = 결과["환자요약"]

    if 요약.get("환자") != 환자:

        raise ValueError(
            "환자 요약 ID 불일치"
        )

    if 요약.get("검사성공") is not True:

        raise ValueError(
            "환자 요약 검사 실패"
        )

    기대행수 = {
        "지도통계": 4 * 7,
        "정책통계": 4 * 4 * 7,
        "병변통계": (
            요약["병변연결요소수"]
            * 5 * 4
        ),
        "MTT통계": 3 * 7,
        "재현성통계": 4,
        "공간정보": 4,
        "공통유효성": 4 * 7,
        "후보조합통계": 4 * 4,
    }

    for 이름, 기대수 in 기대행수.items():

        행목록 = 결과[이름]

        if len(행목록) != 기대수:

            raise ValueError(
                f"{환자} / {이름}: "
                "체크포인트 행 수 불일치"
            )

        if not all(
            r["환자"] == 환자
            for r in 행목록
        ):

            raise ValueError(
                f"{환자} / {이름}: "
                "환자 ID 불일치"
            )

    return True


# =============================================================================
# 17. 개발 환자 71명 검사 실행
# =============================================================================

전체결과 = []
오류결과 = []
환자진행기록 = []

재사용환자수 = 0
신규검사환자수 = 0

print("\n" + "=" * 90)
print("환자별 관류 유효값 검증")
print("=" * 90)

for 순번, 환자 in enumerate(
    sorted(개발군),
    start=1
):

    print(
        f"\n[{순번:02d}/71] {환자}",
        flush=True
    )

    체크포인트파일 = (
        체크포인트폴더 /
        f"{환자}.json"
    )

    try:

        if 체크포인트파일.is_file():

            결과 = JSON읽기(
                체크포인트파일
            )

            체크포인트검증(
                결과,
                환자
            )

            재사용환자수 += 1

            실행구분 = (
                "CHECKPOINT_REUSED"
            )

            print(
                "  기존 완료 결과 재사용"
            )

        else:

            결과 = 환자분석(
                환자
            )

            체크포인트검증(
                결과,
                환자
            )

            JSON저장(
                결과,
                체크포인트파일
            )

            신규검사환자수 += 1

            실행구분 = (
                "NEW_AUDIT"
            )

        전체결과.append(
            결과
        )

        요약 = 결과["환자요약"]

        환자진행기록.append({
            **요약,
            "실행구분": 실행구분,
        })

        print(
            f"  PASS | "
            f"병변 {요약['병변전체부피_mL']:.4f}mL | "
            f"연결요소 "
            f"{요약['병변연결요소수']}개 | "
            f"Inf 재현성 불일치 "
            f"{요약['Inf재현성불일치수']}건",
            flush=True
        )

    except Exception as e:

        오류결과.append({
            "환자": 환자,
            "오류내용": str(e),
            "traceback": (
                traceback.format_exc()
            ),
        })

        환자진행기록.append({
            "환자": 환자,
            "검사성공": False,
            "실행구분": "ERROR",
            "오류내용": str(e),
        })

        print(
            f"  ERROR: {e}",
            flush=True
        )

    finally:

        gc.collect()

    CSV저장(
        환자진행기록,
        "04_환자별_검사결과_진행중.csv"
    )

    CSV저장(
        pd.DataFrame(
            오류결과,
            columns=[
                "환자",
                "오류내용",
                "traceback",
            ]
        ),
        "05_처리오류.csv"
    )

if 실제영상접근환자 & 보관군:

    raise RuntimeError(
        "보관군 영상 접근 감지"
    )


# =============================================================================
# 18. 완료된 환자별 결과 통합
# =============================================================================

성공환자집합 = {
    r["환자"]
    for r in 전체결과
}

if len(성공환자집합) != len(
    전체결과
):

    raise RuntimeError(
        "완료 환자 결과 중복"
    )

if not 성공환자집합 <= 개발군:

    raise RuntimeError(
        "개발군 외 환자 결과 포함"
    )

if not 전체결과:

    raise RuntimeError(
        "성공한 환자 검사 결과 없음"
    )


def 결과통합(키):

    return pd.DataFrame([
        row
        for 결과 in 전체결과
        for row in 결과[키]
    ])


환자DF = pd.DataFrame([
    r["환자요약"]
    for r in 전체결과
])

지도DF = 결과통합(
    "지도통계"
)

정책DF = 결과통합(
    "정책통계"
)

병변DF = 결과통합(
    "병변통계"
)

MTTDF = 결과통합(
    "MTT통계"
)

재현성DF = 결과통합(
    "재현성통계"
)

공간DF = 결과통합(
    "공간정보"
)

공통DF = 결과통합(
    "공통유효성"
)

후보조합DF = 결과통합(
    "후보조합통계"
)

CSV저장(
    환자DF,
    "04_환자별_검사결과.csv"
)

CSV저장(
    지도DF,
    "06_관류지도별_저장값분포.csv"
)

CSV저장(
    정책DF,
    "07_관류지도별_유효값정책_상세.csv"
)

CSV저장(
    병변DF,
    "08_병변연결요소별_유효값포함률_QC전용.csv"
)

CSV저장(
    MTTDF,
    "09_MTT_극단값민감도_상세.csv"
)

CSV저장(
    재현성DF,
    "10_이전27_89A_특수값재현성검증.csv"
)

CSV저장(
    공간DF,
    "11_관류지도_공간및자료형정보.csv"
)

CSV저장(
    공통DF,
    "12_4종관류지도_공통유효성.csv"
)

CSV저장(
    후보조합DF,
    "13_촬영범위후보_정책교차비교_QC전용.csv"
)


# =============================================================================
# 19. 이전 병변 연결요소 재현성 확인
# =============================================================================

병변재현성DF = 환자DF[
    [
        "환자",
        "병변전체부피_mL",
        "병변연결요소수",
    ]
].merge(
    이전병변,
    on="환자",
    how="left",
    suffixes=(
        "_현재",
        "_이전",
    ),
    validate="one_to_one"
)

병변재현성DF[
    "부피재현성일치"
] = np.isclose(
    병변재현성DF[
        "병변전체부피_mL_현재"
    ],
    병변재현성DF[
        "병변전체부피_mL_이전"
    ],
    atol=1e-5,
    rtol=0
)

현재병변연결요소수 = int(
    환자DF[
        "병변연결요소수"
    ].sum()
)

CSV저장(
    병변재현성DF,
    "14_기존병변_부피재현성검증.csv"
)

# 이전 결과는 총 960개 연결요소였습니다.
# 전체 71명이 완료되었을 때만 총수를 비교합니다.

병변연결요소재현 = (
    현재병변연결요소수 == 960
    if len(성공환자집합) == 71
    else None
)


# =============================================================================
# 20. 관류지도별 이상값 종합 요약
# =============================================================================

전체격자DF = 지도DF.loc[
    지도DF["분석영역"]
    == "WHOLE_GRID"
]

이상값요약 = []

for 종류, G in 전체격자DF.groupby(
    "관류종류"
):

    이상값요약.append({
        "관류종류": 종류,
        "환자수": G["환자"].nunique(),

        "전체voxel수": int(
            G["전체voxel수"].sum()
        ),

        "NaN발견환자수": int(
            (G["NaN수"] > 0).sum()
        ),

        "NaN전체수": int(
            G["NaN수"].sum()
        ),

        "Inf발견환자수": int(
            (G["Inf수"] > 0).sum()
        ),

        "Inf전체수": int(
            G["Inf수"].sum()
        ),

        "음수발견환자수": int(
            (G["음수수"] > 0).sum()
        ),

        "음수전체수": int(
            G["음수수"].sum()
        ),

        "0값발견환자수": int(
            (G["0값수"] > 0).sum()
        ),

        "0값전체수": int(
            G["0값수"].sum()
        ),

        "65504발견환자수": int(
            (
                G["특수65504수"] > 0
            ).sum()
        ),

        "65504전체수": int(
            G["특수65504수"].sum()
        ),

        "유한최소값": 숫자(
            G["최소"].min()
        ),

        "유한최대값": 숫자(
            G["최대"].max()
        ),

        "관류물리단위확정": False,
        "이상값발생원인확정": False,
    })

CSV저장(
    이상값요약,
    "15_관류지도별_이상값종합요약.csv"
)


# =============================================================================
# 21. 유효값 정책별 전체 요약
# =============================================================================

전체정책DF = pd.concat(
    [
        정책DF,
        공통DF,
    ],
    ignore_index=True
)

정책요약 = []

for (
    관류종류,
    정책,
    영역명
), G in 전체정책DF.groupby(
    [
        "관류종류",
        "정책",
        "분석영역",
    ]
):

    전체수 = int(
        G["전체voxel수"].sum()
    )

    유효수 = int(
        G["유효voxel수"].sum()
    )

    전체부피 = float(
        G["전체영역부피_mL"].sum()
    )

    유효부피 = float(
        G["유효값부피_mL"].sum()
    )

    환자포함률 = pd.to_numeric(
        G["유효값비율_pct"],
        errors="coerce"
    ).dropna()

    정책요약.append({
        "관류종류": 관류종류,
        "정책": 정책,
        "분석영역": 영역명,

        "환자수": G["환자"].nunique(),

        "포함률계산가능환자수": (
            len(환자포함률)
        ),

        "환자평균유효값비율_pct": 숫자(
            환자포함률.mean()
        ),

        "환자중앙유효값비율_pct": 숫자(
            환자포함률.median()
        ),

        "환자최소유효값비율_pct": 숫자(
            환자포함률.min()
        ),

        "voxel가중유효값비율_pct": 비율_pct(
            유효수,
            전체수
        ),

        "부피가중유효값비율_pct": 비율_pct(
            유효부피,
            전체부피
        ),

        "전체voxel수": 전체수,

        "유효voxel수": 유효수,

        "제외후보voxel수": (
            전체수 - 유효수
        ),

        "전체부피_mL": 전체부피,
        "유효부피_mL": 유효부피,

        "포함률80미만환자수": int(
            (
                환자포함률
                < 포함률검토기준_pct
            ).sum()
        ),

        "최종정책확정": False,
    })

정책요약DF = pd.DataFrame(
    정책요약
)

CSV저장(
    정책요약DF,
    "16_유효값정책별_전체요약.csv"
)


# =============================================================================
# 22. 정책 변경에 따른 정보 손실 비교
# =============================================================================

정책비교 = []

for (
    환자,
    관류종류,
    영역명
), G in 전체정책DF.groupby(
    [
        "환자",
        "관류종류",
        "분석영역",
    ]
):

    if set(G["정책"]) != set(
        정책목록
    ):

        raise RuntimeError(
            "정책 비교 조합 누락"
        )

    if G["정책"].duplicated().any():

        raise RuntimeError(
            "정책별 결과 중복"
        )

    G = G.set_index("정책")

    전체수 = int(
        G.loc[
            "P0_FINITE",
            "전체voxel수"
        ]
    )

    if G["전체voxel수"].nunique() != 1:

        raise RuntimeError(
            "정책별 비교 분모 불일치"
        )

    이전정책 = None

    for 정책 in 정책목록:

        if 이전정책 is not None:

            이전수 = int(
                G.loc[
                    이전정책,
                    "유효voxel수"
                ]
            )

            현재수 = int(
                G.loc[
                    정책,
                    "유효voxel수"
                ]
            )

            추가감소 = (
                이전수 - 현재수
            )

            if 추가감소 < 0:

                raise RuntimeError(
                    "정책 강화 후 유효값 증가"
                )

            정책비교.append({
                "환자": 환자,
                "관류종류": 관류종류,
                "분석영역": 영역명,

                "이전정책": 이전정책,
                "현재정책": 정책,

                "이전유효voxel수": 이전수,
                "현재유효voxel수": 현재수,

                "추가제외후보voxel수": (
                    추가감소
                ),

                "전체영역대비감소_pct": 비율_pct(
                    추가감소,
                    전체수
                ),

                "이전유효값대비감소_pct": 비율_pct(
                    추가감소,
                    이전수
                ),

                "원본데이터실제삭제": False,
            })

        이전정책 = 정책

정책비교DF = pd.DataFrame(
    정책비교
)

CSV저장(
    정책비교DF,
    "17_정책변경별_추가정보손실.csv"
)


# =============================================================================
# 23. 병변 크기별 유효값 포함률 요약
# =============================================================================

병변크기요약 = []

if not 병변DF.empty:

    for (
        관류종류,
        정책,
        크기그룹
    ), G in 병변DF.groupby(
        [
            "관류종류",
            "정책",
            "병변크기그룹",
        ]
    ):

        전체병변부피 = float(
            G["병변부피_mL"].sum()
        )

        유효병변부피 = float(
            G["유효값병변부피_mL"].sum()
        )

        병변크기요약.append({
            "관류종류": 관류종류,
            "정책": 정책,
            "병변크기그룹": 크기그룹,

            "환자수": G["환자"].nunique(),

            "병변연결요소수": len(G),

            "병변평균포함률_pct": 숫자(
                G[
                    "병변유효값포함률_pct"
                ].mean()
            ),

            "병변중앙포함률_pct": 숫자(
                G[
                    "병변유효값포함률_pct"
                ].median()
            ),

            "병변부피가중포함률_pct": 비율_pct(
                유효병변부피,
                전체병변부피
            ),

            "포함률0병변수": int(
                G["포함률0"].sum()
            ),

            "포함률100병변수": int(
                G["포함률100"].sum()
            ),

            "포함률80미만병변수": int(
                G["포함률80미만"].sum()
            ),

            "전체병변부피_mL": (
                전체병변부피
            ),

            "유효값병변부피_mL": (
                유효병변부피
            ),

            "모델검출성능지표": False,
            "연결요소독립환자간주": False,
        })

병변크기요약DF = pd.DataFrame(
    병변크기요약
)

CSV저장(
    병변크기요약DF,
    "18_병변크기별_유효관류값포함률요약_QC전용.csv"
)


# =============================================================================
# 24. MTT 극단값 민감도 분석 요약
# =============================================================================

MTT요약 = []

for (
    영역명,
    기준
), G in MTTDF.groupby(
    [
        "분석영역",
        "절댓값탐색기준",
    ]
):

    전체수 = int(
        G["전체voxel수"].sum()
    )

    극단값수 = int(
        G["극단값voxel수"].sum()
    )

    MTT요약.append({
        "분석영역": 영역명,

        "절댓값탐색기준": float(
            기준
        ),

        "환자수": G["환자"].nunique(),

        "극단값발견환자수": int(
            (
                G["극단값voxel수"] > 0
            ).sum()
        ),

        "극단값전체voxel수": (
            극단값수
        ),

        "전체voxel대비극단값_pct": 비율_pct(
            극단값수,
            전체수
        ),

        "환자평균극단값비율_pct": 숫자(
            G["극단값비율_pct"].mean()
        ),

        "임상기준": False,
        "자동제거": False,
    })

CSV저장(
    MTT요약,
    "19_MTT_극단값민감도요약.csv"
)


# =============================================================================
# 25. 촬영 범위 후보와 유효값 정책 교차 요약
# =============================================================================

후보요약 = []

for (
    정책,
    후보조건
), G in 후보조합DF.groupby(
    [
        "정책",
        "촬영범위후보조건",
    ]
):

    전체부피 = float(
        G["전체병변부피_mL"].sum()
    )

    유효부피 = float(
        G["유효병변부피_mL"].sum()
    )

    후보요약.append({
        "정책": 정책,

        "촬영범위후보조건": (
            후보조건
        ),

        "환자수": G["환자"].nunique(),

        "환자평균병변포함률_pct": 숫자(
            G["병변포함률_pct"].mean()
        ),

        "환자중앙병변포함률_pct": 숫자(
            G["병변포함률_pct"].median()
        ),

        "병변포함률0환자수": int(
            (
                G["병변포함률_pct"] == 0
            ).sum()
        ),

        "병변포함률80미만환자수": int(
            (
                G["병변포함률_pct"]
                < 포함률검토기준_pct
            ).sum()
        ),

        "병변부피가중포함률_pct": 비율_pct(
            유효부피,
            전체부피
        ),

        "전체병변부피_mL": 전체부피,
        "유효병변부피_mL": 유효부피,

        "실제촬영범위확정": False,
        "최종정책자동선택": False,
    })

후보요약DF = pd.DataFrame(
    후보요약
)

CSV저장(
    후보요약DF,
    "20_촬영범위후보_정책교차요약_QC전용.csv"
)


# =============================================================================
# 26. 후속 정책 후보 기록
# =============================================================================

# 이번 단계에서는 실제 모델 학습을 하지 않으므로
# 어느 정책이 예측 성능을 개선하는지 확정하지 않습니다.

후속정책 = {
    "연구단계": "27-89D",

    "기본원칙": {
        "원본영상보존": True,
        "NaN_Inf_유효특징사용": False,
        "결측값_0_일괄대체": False,
        "환자자동제외": False,
        "정답기반유효값정책자동선택": False,
        "팀원모델통합": False,
    },

    "정책후보": {
        정책: 정책설명[정책]
        for 정책 in 정책목록
    },

    "P0": (
        "유한값 비교 기준. "
        "유한한 모든 값이 물리적으로 "
        "정상이라는 의미는 아님."
    ),

    "P1": (
        "±65504 특수값 후보의 "
        "영향을 비교하는 정책."
    ),

    "P2": (
        "CBF CBV MTT 비음수 조건의 "
        "영향을 비교하는 정책. "
        "물리 단위와 저장 정의의 확정은 아님."
    ),

    "P3": (
        "0값 추가 제외에 따른 "
        "정보 손실을 평가하는 정책."
    ),

    "Tmax음수자동제외": False,

    "MTT극단값기준": (
        MTT극단값기준
    ),

    "MTT극단값기준임상검증": False,

    "실제관류단위확정": False,
    "실제CTP촬영범위확정": False,
    "독립전체뇌마스크확정": False,

    "Atlas강제학습제외": False,
    "Geometry강제학습제외": False,
    "Dynamic강제학습제외": False,

    "4종지도공통유효마스크강제제외": False,

    "관류결측처리": {
        "유효여부마스크사용검토": True,
        "지도별결측구분": True,
        "일괄0대체금지": True,
        "학습Fold내통계기반처리": True,
    },

    "후속학습정책": {
        "환자단위교차검증": True,
        "정규화학습Fold내적합": True,
        "결측처리학습Fold내적합": True,
        "정책비교동일환자Fold": True,
        "최종보관군정책선택사용금지": True,
        "DWI_ADC_모델입력금지": True,
        "QC파일모델입력금지": True,
    },

    "임상적관류임계값적용승인": False,
    "최종전처리정책선택": None,
    "최종모델학습승인": False,
}

JSON저장(
    후속정책,
    저장폴더 /
    "21_후속관류분석_정책후보.json"
)


# =============================================================================
# 27. 관류값 검사 경고 및 미확정 사항
# =============================================================================

검토대상 = []

for 환자 in sorted(
    성공환자집합
):

    G = 전체격자DF.loc[
        전체격자DF["환자"]
        == 환자
    ]

    if int(G["Inf수"].sum()) > 0:

        검토대상.append({
            "환자": 환자,
            "검토유형": "NONFINITE_INF",
            "근거": (
                f"Inf={int(G['Inf수'].sum())}"
            ),
            "정답사용": False,
            "환자자동제외": False,
        })

    if int(G["NaN수"].sum()) > 0:

        검토대상.append({
            "환자": 환자,
            "검토유형": "NONFINITE_NAN",
            "근거": (
                f"NaN={int(G['NaN수'].sum())}"
            ),
            "정답사용": False,
            "환자자동제외": False,
        })

    if int(
        G["특수65504수"].sum()
    ) > 0:

        검토대상.append({
            "환자": 환자,
            "검토유형": "SPECIAL_65504",
            "근거": (
                f"65504="
                f"{int(G['특수65504수'].sum())}"
            ),
            "정답사용": False,
            "환자자동제외": False,
        })

    공통G = 공통DF.loc[
        (
            공통DF["환자"] == 환자
        )
        &
        (
            공통DF["분석영역"]
            == "REFERENCE_LESION"
        )
    ]

    for _, row in 공통G.iterrows():

        비율 = 숫자(
            row["유효값비율_pct"]
        )

        if (
            비율 is not None
            and 비율 <
            포함률검토기준_pct
        ):

            검토대상.append({
                "환자": 환자,

                "검토유형": (
                    "REFERENCE_LESION_"
                    "LOW_VALIDITY"
                ),

                "근거": (
                    f"{row['정책']} / "
                    f"포함률={비율:.4f}%"
                ),

                "정답사용": True,
                "환자자동제외": False,
            })

CSV저장(
    검토대상,
    "22_관류품질_우선검토기록_QC전용.csv"
)


# =============================================================================
# 28. 최종 진행 조건 검증
# =============================================================================

# 입력 영상 및 메타데이터가 실행 중 변경되지
# 않았는지 다시 확인합니다.

입력변경 = []

for 행 in 영상입력기록:

    현재 = 파일정보(
        행["경로"]
    )

    if (
        현재["파일크기_bytes"]
        != 행["파일크기_bytes"]
        or
        현재["수정시간_ns"]
        != 행["수정시간_ns"]
    ):

        입력변경.append({
            "경로": 행["경로"],
            "구분": "영상",
        })

for 행 in 메타데이터입력기록:

    현재 = 파일정보(
        행["경로"],
        해시포함=True
    )

    if 현재 != 행:

        입력변경.append({
            "경로": 행["경로"],
            "구분": "메타데이터",
        })

진행조건 = [
    {
        "검증조건": "27-89C-3진행조건확인",
        "충족": True,
        "필수": True,
    },

    {
        "검증조건": "개발군71명검사완료",
        "충족": (
            성공환자집합 == 개발군
        ),
        "필수": True,
    },

    {
        "검증조건": "보관군접근없음",
        "충족": (
            not bool(
                실제영상접근환자
                &
                보관군
            )
        ),
        "필수": True,
    },

    {
        "검증조건": "관류지도284개검사",
        "충족": len(재현성DF) == 284,
        "필수": True,
    },

    {
        "검증조건": "Inf기존결과재현",
        "충족": bool(
            재현성DF[
                "Inf재현성일치"
            ].all()
        ),
        "필수": True,
    },

    {
        "검증조건": "65504기존결과재현",
        "충족": bool(
            재현성DF[
                "65504재현성일치"
            ].all()
        ),
        "필수": True,
    },

    {
        "검증조건": "기존병변부피재현",
        "충족": bool(
            병변재현성DF[
                "부피재현성일치"
            ].all()
        ),
        "필수": True,
    },

    {
        "검증조건": "기존병변연결요소960개재현",
        "충족": (
            병변연결요소재현 is True
        ),
        "필수": True,
    },

    {
        "검증조건": "실행오류없음",
        "충족": len(오류결과) == 0,
        "필수": True,
    },

    {
        "검증조건": "실행중입력변경없음",
        "충족": len(입력변경) == 0,
        "필수": True,
    },

    {
        "검증조건": "관류물리단위확정",
        "충족": False,
        "필수": False,
    },

    {
        "검증조건": "실제CTP촬영범위확정",
        "충족": False,
        "필수": False,
    },

    {
        "검증조건": "독립전체뇌마스크확정",
        "충족": False,
        "필수": False,
    },

    {
        "검증조건": "최종유효값정책확정",
        "충족": False,
        "필수": False,
    },
]

for 행 in 진행조건:

    행["판정"] = (
        "PASS"
        if 행["충족"]
        else (
            "FAIL"
            if 행["필수"]
            else "REVIEW"
        )
    )

필수조건충족 = all(
    r["충족"]
    for r in 진행조건
    if r["필수"]
)

CSV저장(
    진행조건,
    "23_후속분석_진행조건검증.csv"
)

CSV저장(
    입력변경,
    "24_실행중_입력자료변경검사.csv"
)


# =============================================================================
# 29. 최종 검증 요약
# =============================================================================

전체Inf수 = int(
    전체격자DF["Inf수"].sum()
)

전체65504수 = int(
    전체격자DF["특수65504수"].sum()
)

Inf환자수 = int(
    전체격자DF.loc[
        전체격자DF["Inf수"] > 0,
        "환자"
    ].nunique()
)

요약 = {
    "코드버전": 코드버전,

    "개발군수": len(개발군),
    "보관군수": len(보관군),

    "사용한27_89C_3": str(
        이전C3폴더
    ),

    "27_89C_3정책연결성공": True,

    "검사성공환자수": len(
        성공환자집합
    ),

    "신규검사환자수": (
        신규검사환자수
    ),

    "체크포인트재사용환자수": (
        재사용환자수
    ),

    "검사오류환자수": len(
        오류결과
    ),

    "관류지도검사수": len(
        재현성DF
    ),

    "관류값정책수": len(
        정책목록
    ),

    "전체격자NaN수": int(
        전체격자DF["NaN수"].sum()
    ),

    "전체격자Inf수": 전체Inf수,

    "Inf발견환자수": Inf환자수,

    "전체격자65504수": (
        전체65504수
    ),

    "Inf재현성불일치수": int(
        (
            ~재현성DF[
                "Inf재현성일치"
            ]
        ).sum()
    ),

    "65504재현성불일치수": int(
        (
            ~재현성DF[
                "65504재현성일치"
            ]
        ).sum()
    ),

    "병변부피재현성불일치수": int(
        (
            ~병변재현성DF[
                "부피재현성일치"
            ]
        ).sum()
    ),

    "병변연결요소수": (
        현재병변연결요소수
    ),

    "기존960개연결요소재현": (
        병변연결요소재현
    ),

    "전체정책비교행수": len(
        전체정책DF
    ),

    "병변별정책비교행수": len(
        병변DF
    ),

    "촬영범위후보교차비교행수": len(
        후보조합DF
    ),

    "실행중입력변경건수": len(
        입력변경
    ),

    "기존구버전중간결과존재": (
        기존D중간결과폴더.is_dir()
    ),

    "기존구버전중간결과재사용": False,

    "기존구버전중간결과수정": False,

    "실제관류물리단위확정": False,
    "실제CTP촬영범위확정": False,

    "독립전체뇌마스크확정": False,

    "임상관류임계값적용승인": False,

    "최종관류처리정책확정": False,

    "원본영상수정": False,
    "환자자동제외수": 0,

    "보관군영상접근수": len(
        실제영상접근환자
        &
        보관군
    ),

    "보관군정답분석": False,

    "모델학습": False,
    "팀원모델통합": False,

    "필수조건충족": 필수조건충족,

    "후속관류신호탐색가능": (
        필수조건충족
    ),

    "STEP27_90_임상임계값분석승인": False,

    "최종모델학습승인": False,

    "최종관류품질판정": "REVIEW",

    "종합판정": (
        "PASS_FOR_EXPLORATORY_ANALYSIS"
        if 필수조건충족
        else "HOLD"
    ),
}

JSON저장(
    요약,
    저장폴더 /
    "25_최종검증요약.json"
)


# =============================================================================
# 30. 주요 결과 출력
# =============================================================================

print("\n" + "=" * 90)
print("관류값 품질 요약")
print("=" * 90)

print(
    pd.DataFrame(
        이상값요약
    ).to_string(index=False)
)

print("\n" + "=" * 90)
print("관류지도 네 종류의 공통 유효값 정책 비교")
print("=" * 90)

공통표시 = 정책요약DF.loc[
    (
        정책요약DF["관류종류"]
        == "ALL_FOUR_MAPS"
    )
    &
    (
        정책요약DF["분석영역"].isin([
            "ARTERIAL_ATLAS",
            "REFERENCE_LESION",
        ])
    )
]

print(
    공통표시[
        [
            "정책",
            "분석영역",
            "환자평균유효값비율_pct",
            "부피가중유효값비율_pct",
            "포함률80미만환자수",
        ]
    ].round(6).to_string(
        index=False
    )
)

print("\n" + "=" * 90)
print("작은 병변의 유효 관류값 요약")
print("=" * 90)

if not 병변크기요약DF.empty:

    소병변표시 = 병변크기요약DF.loc[
        (
            병변크기요약DF["관류종류"]
            == "ALL_FOUR_MAPS"
        )
        &
        (
            병변크기요약DF[
                "병변크기그룹"
            ] == "LE_1mL"
        )
    ]

    print(
        소병변표시[
            [
                "정책",
                "병변연결요소수",
                "병변평균포함률_pct",
                "포함률0병변수",
                "포함률100병변수",
                "포함률80미만병변수",
            ]
        ].round(6).to_string(
            index=False
        )
    )

print("\n" + "=" * 90)
print("후속 분석 진행 조건")
print("=" * 90)

print(
    pd.DataFrame(
        진행조건
    ).to_string(index=False)
)

print("\n" + "=" * 90)
print("27-89D 최종 검증 요약")
print("=" * 90)

print(
    json.dumps(
        요약,
        ensure_ascii=False,
        indent=2
    )
)

print("\n저장 위치:", 저장폴더)

print(
    "\n주의 1: 유한값은 반드시 "
    "물리적으로 정상적인 관류값을 의미하지 않습니다."
)

print(
    "주의 2: P0~P3는 탐색적 유효값 정책이며 "
    "최종 임상 처리 기준이 아닙니다."
)

print(
    "주의 3: Tmax 음수와 0을 "
    "일괄적으로 제거하지 않았습니다."
)

print(
    "주의 4: Geometry와 Dynamic은 "
    "실제 촬영 범위가 확정된 마스크가 아닙니다."
)

print(
    "주의 5: 병변 포함률은 수치적 유효값 "
    "포함 가능성을 나타내며 "
    "모델의 병변 검출 성능이 아닙니다."
)

print(
    "주의 6: 정답 기반 분석 결과를 "
    "모델 입력이나 환자 자동 제외에 "
    "사용하지 않습니다."
)

print(
    "주의 7: 이번 단계에서는 실제 의료영상 "
    "값을 변경하거나 삭제하지 않았습니다."
)

print(
    "주의 8: 전체 뇌 분석 범위와 관류 물리 단위가 "
    "아직 확정되지 않았으므로 "
    "임상적 관류 임계값 적용을 승인하지 않습니다."
)

print(
    "주의 9: 팀원의 연구는 "
    "이번 단계에 통합하지 않았습니다."
)

if not 필수조건충족:

    raise RuntimeError(
        "STEP 27-89D 필수 검증 조건 미충족. "
        "결과를 확인하기 전 다음 단계 진행 금지."
    )

