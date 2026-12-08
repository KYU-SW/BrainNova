
# =============================================================================
# STEP 27-89C-3
# 공간 품질 검증 결과 종합 및 후속 분석 방침
# =============================================================================

from pathlib import Path
from datetime import datetime
from collections import Counter
import hashlib
import json
import numpy as np
import pandas as pd


# =============================================================================
# 1. 기본 설정
# =============================================================================

기준폴더 = Path(
    r"D:\Brain(Dataset)\Brain\ISLES24_outputs_v7"
    r"\atlas_batch\20261105_231601"
)

분할파일 = 기준폴더 / (
    r"27_25_exploratory_baseline_20261115_042915_671523"
    r"\27_25_patient_split.csv"
)

영상목록파일 = 기준폴더 / "27_89_ctp_audit_manifest.csv"

이전89폴더 = 기준폴더 / (
    "27_89_ctp_spatial_audit_20261129_194909_461686"
)

이전A폴더 = 기준폴더 / (
    "27_89A_original_perfusion_audit_20261129_202429_360536"
)

이전B폴더 = 기준폴더 / (
    "27_89B_4D_CTP_coverage_audit_20261129_212440_978559"
)

이전C폴더 = 기준폴더 / (
    "27_89C_anatomical_registration_audit_20261130_014116_501829"
)

이전C1폴더 = 기준폴더 / (
    "27_89C_1_source_provenance_audit_20261130_135606_130805"
)

이전C2폴더 = 기준폴더 / (
    "27_89C_2_quantitative_registration_audit_20261130_141622_834288"
)

저장폴더 = 기준폴더 / (
    f"27_89C_3_final_spatial_quality_audit_"
    f"{datetime.now():%Y%m%d_%H%M%S_%f}"
)

저장폴더.mkdir(
    parents=True,
    exist_ok=False
)

# 아래 수치는 임상적 합격 기준이 아닙니다.
# 추가 검토 및 민감도 분석을 위한 탐색적 기준입니다.

CTP상관검토기준 = 0.30
CTP후보Dice검토기준 = 0.90
병변후보포함률검토기준_pct = 80.0

# 환자 및 voxel을 자동 제외하지 않습니다.

환자자동제외 = False
영상자동수정 = False

print("=" * 90)
print("27-89C-3 공간 품질 종합 검증")
print("=" * 90)
print("결과 저장 위치:", 저장폴더)


# =============================================================================
# 2. 공통 함수
# =============================================================================

입력기록 = []


def SHA256(경로):

    h = hashlib.sha256()

    with Path(경로).open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):

            h.update(block)

    return h.hexdigest()


def 입력기록추가(경로):

    경로 = Path(경로)

    if not 경로.is_file():

        raise FileNotFoundError(경로)

    입력기록.append({
        "경로": str(경로.resolve()),
        "파일크기_bytes": 경로.stat().st_size,
        "SHA256": SHA256(경로),
    })


def CSV읽기(
    경로,
    필수컬럼=None,
    빈파일허용=False
):

    경로 = Path(경로)

    입력기록추가(경로)

    try:

        DF = pd.read_csv(
            경로,
            encoding="utf-8-sig"
        )

    except pd.errors.EmptyDataError:

        if not 빈파일허용:

            raise

        DF = pd.DataFrame()

    if 필수컬럼:

        누락 = set(필수컬럼) - set(DF.columns)

        if 누락:

            raise ValueError(
                f"{경로.name} 필수 컬럼 누락: "
                f"{sorted(누락)}"
            )

    return DF


def JSON읽기(경로):

    경로 = Path(경로)

    입력기록추가(경로)

    with 경로.open(
        encoding="utf-8"
    ) as f:

        return json.load(f)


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

    with (
        저장폴더 / 파일명
    ).open(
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


def 컬럼확인(DF, 후보, 설명):

    for 이름 in 후보:

        if 이름 in DF.columns:

            return 이름

    raise ValueError(
        f"{설명}: 필요한 컬럼을 찾지 못했습니다.\n"
        f"현재 컬럼: {list(DF.columns)}"
    )


def 환자범위검증(
    DF,
    환자열,
    이름,
    전체환자필수=True,
    환자중복금지=False
):

    환자집합 = set(
        DF[환자열].dropna().astype(str)
    )

    if 환자집합 & 보관군:

        raise RuntimeError(
            f"{이름}: 보관 평가군 포함"
        )

    if not 환자집합 <= 개발군:

        raise ValueError(
            f"{이름}: 개발군 외 환자 포함"
        )

    if (
        전체환자필수
        and 환자집합 != 개발군
    ):

        raise ValueError(
            f"{이름}: 개발군 누락 "
            f"{sorted(개발군 - 환자집합)}"
        )

    if (
        환자중복금지
        and DF[환자열].duplicated().any()
    ):

        raise ValueError(
            f"{이름}: 환자 ID 중복"
        )

    print(
        f"  PASS | {이름}: "
        f"{len(환자집합)}명 / {len(DF)}행"
    )


def 중앙값(값목록):

    유효 = [
        float(x)
        for x in 값목록
        if 숫자(x) is not None
    ]

    return (
        float(np.median(유효))
        if 유효
        else None
    )


# =============================================================================
# 3. 환자 분할 검증
# =============================================================================

분할표 = CSV읽기(
    분할파일,
    ["subject", "split"]
)

if 분할표["subject"].duplicated().any():

    raise ValueError(
        "환자 분할표에 중복 환자가 존재합니다."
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

    raise ValueError("개발군 71명 불일치")

if len(보관군) != 18:

    raise ValueError("보관군 18명 불일치")

if 개발군 & 보관군:

    raise RuntimeError(
        "개발군과 보관 평가군 중복"
    )

영상목록 = CSV읽기(
    영상목록파일,
    ["subject"]
)

환자범위검증(
    영상목록,
    "subject",
    "영상 Manifest",
    환자중복금지=True
)

print("\n개발군:", len(개발군))
print("보관군:", len(보관군))
print("개발군-보관군 중복:", len(개발군 & 보관군))


# =============================================================================
# 4. 이전 단계에서 완료한 결과 폴더 확인
# =============================================================================

이전폴더목록 = {
    "27-89": 이전89폴더,
    "27-89A": 이전A폴더,
    "27-89B": 이전B폴더,
    "27-89C": 이전C폴더,
    "27-89C-1": 이전C1폴더,
    "27-89C-2": 이전C2폴더,
}

for 단계, 폴더 in 이전폴더목록.items():

    if not 폴더.is_dir():

        raise FileNotFoundError(
            f"{단계}: {폴더}"
        )

print("\n[기존 연구 결과 연결]")

for 단계, 폴더 in 이전폴더목록.items():

    print(f"{단계}: {폴더}")


# =============================================================================
# 5. 이전 단계 최종 요약 및 연결 관계 검증
# =============================================================================

A요약 = JSON읽기(
    이전A폴더 / "17_최종검증요약.json"
)

B요약 = JSON읽기(
    이전B폴더 / "15_최종검증요약.json"
)

C요약 = JSON읽기(
    이전C폴더 / "19_최종검증요약.json"
)

C1요약 = JSON읽기(
    이전C1폴더 / "23_최종검증요약.json"
)

C2요약 = JSON읽기(
    이전C2폴더 / "19_최종검증요약.json"
)

if Path(
    C1요약["사용한27_89C결과폴더"]
).resolve() != 이전C폴더.resolve():

    raise ValueError(
        "27-89C-1과 27-89C 결과 연결 불일치"
    )

if Path(
    C요약["사용한27_89B결과폴더"]
).resolve() != 이전B폴더.resolve():

    raise ValueError(
        "27-89C와 27-89B 결과 연결 불일치"
    )

for 단계, 요약 in (
    ("27-89C", C요약),
    ("27-89C-1", C1요약),
    ("27-89C-2", C2요약),
):

    if (
        요약.get("개발군수") != 71
        or 요약.get("보관군수") != 18
    ):

        raise ValueError(
            f"{단계}: 환자 구성 불일치"
        )

if C2요약.get(
    "기본검사성공환자수"
) != 71:

    raise RuntimeError(
        "27-89C-2 기본 영상 검사 미완료"
    )

if C2요약.get(
    "정합비교전체완료환자수"
) != 71:

    raise RuntimeError(
        "27-89C-2 정량적 정합 검사 미완료"
    )

if C2요약.get(
    "치명적오류환자수"
) != 0:

    raise RuntimeError(
        "27-89C-2 치명적 오류 존재"
    )

if C2요약.get(
    "보관군영상사용"
) is not False:

    raise RuntimeError(
        "27-89C-2 보관군 영상 사용 여부 확인 필요"
    )

print("\n기존 단계 연결 검증: PASS")


# =============================================================================
# 6. STEP 27-89C-2 결과 불러오기
# =============================================================================

print("\n" + "=" * 90)
print("정량 정합 결과 불러오기")
print("=" * 90)

환자결과 = CSV읽기(
    이전C2폴더 /
    "02_환자별_검증결과.csv",
    [
        "환자",
        "기본영상검사성공",
        "정합비교전체완료",
        "ADC검사성공",
        "CTP대표프레임비교성공",
    ]
)

공간정보 = CSV읽기(
    이전C2폴더 /
    "03_영상별_공간정보.csv",
    [
        "환자",
        "영상역할",
        "CT격자일치",
        "orientation",
        "qform_code",
        "sform_code",
    ]
)

정합지표 = CSV읽기(
    이전C2폴더 /
    "04_영상간_정합지표.csv",
    [
        "환자",
        "비교영상",
        "기준NMI",
        "이동최대NMI개선",
        "이동의심",
        "좌우반전검토필요",
    ]
)

정합상세 = CSV읽기(
    이전C2폴더 /
    "05_공간이동_좌우반전_비교상세.csv",
    [
        "환자",
        "비교영상",
        "비교조건",
        "NMI",
    ]
)

병변신호 = CSV읽기(
    이전C2폴더 /
    "06_DWI_ADC_병변신호비교.csv",
    [
        "환자",
        "영상종류",
        "기대방향중앙값일치",
        "기대방향분리도",
    ]
)

H5변환 = CSV읽기(
    이전C2폴더 /
    "07_NCCT_MNI_H5_변환검증.csv",
    [
        "환자",
        "SimpleITK읽기성공",
        "역변환생성가능",
    ]
)

Atlas결과 = CSV읽기(
    이전C2폴더 /
    "08_Atlas별_병변포함률.csv",
    [
        "환자",
        "Atlas종류",
        "병변전체부피_mL",
        "병변포함률_pct",
    ]
)

CTP결과 = CSV읽기(
    이전C2폴더 /
    "09_원본정합CTP_헤더기반공간대응.csv",
    [
        "환자",
        "프레임번호",
        "전체프레임수",
        "Pearson",
        "신호범위정규화MAE",
        "비교가능표본수",
    ]
)

기존품질표 = CSV읽기(
    이전C2폴더 /
    "15_팀공통_공간품질관리표.csv",
    [
        "subject",
        "auto_exclude",
        "use_as_model_feature",
    ]
)

기존우선검토 = CSV읽기(
    이전C2폴더 /
    "16_우선검토환자_목록.csv",
    ["환자"]
)

C2오류 = CSV읽기(
    이전C2폴더 /
    "12_처리오류.csv",
    빈파일허용=True
)

for 이름, DF, 환자열, 중복금지 in (
    ("환자별 결과", 환자결과, "환자", True),
    ("영상 공간정보", 공간정보, "환자", False),
    ("정합지표", 정합지표, "환자", False),
    ("정합 상세", 정합상세, "환자", False),
    ("병변신호", 병변신호, "환자", False),
    ("H5 변환", H5변환, "환자", True),
    ("Atlas", Atlas결과, "환자", False),
    ("CTP 공간 대응", CTP결과, "환자", False),
    ("기존 품질표", 기존품질표, "subject", True),
):

    환자범위검증(
        DF,
        환자열,
        이름,
        환자중복금지=중복금지
    )

환자범위검증(
    기존우선검토,
    "환자",
    "기존 우선 검토 목록",
    전체환자필수=False,
    환자중복금지=True
)

if not C2오류.empty:

    raise RuntimeError(
        "27-89C-2 처리 오류 기록이 존재합니다."
    )

if 기존품질표["auto_exclude"].map(
    참값
).any():

    raise RuntimeError(
        "기존 품질표에 자동 제외 기록 존재"
    )

if 기존품질표["use_as_model_feature"].map(
    참값
).any():

    raise RuntimeError(
        "QC 정보의 모델 입력 설정 발견"
    )


# =============================================================================
# 7. 검사 조합 및 중복 검증
# =============================================================================

기대영상역할 = {
    "CT",
    "CTA",
    "DWI",
    "ADC",
    "DWI_MASK",
    "동맥Atlas",
    "BrainnetomeAtlas",
}

기대정합쌍 = {
    "CT_CTA",
    "CT_DWI",
    "CT_ADC",
    "DWI_ADC",
}

기대Atlas = {
    "동맥Atlas",
    "Brainnetome",
}

기대병변신호 = {
    "DWI",
    "ADC",
}

for DF, 열, 기대값, 이름 in (
    (
        공간정보,
        "영상역할",
        기대영상역할,
        "영상 공간정보"
    ),
    (
        정합지표,
        "비교영상",
        기대정합쌍,
        "정합지표"
    ),
    (
        Atlas결과,
        "Atlas종류",
        기대Atlas,
        "Atlas 검사"
    ),
    (
        병변신호,
        "영상종류",
        기대병변신호,
        "DWI ADC 검사"
    ),
):

    if DF.duplicated(
        ["환자", 열]
    ).any():

        raise ValueError(
            f"{이름}: 환자별 검사 중복"
        )

    for 환자, G in DF.groupby("환자"):

        if set(G[열]) != 기대값:

            raise ValueError(
                f"{이름}: {환자} 검사 조합 불일치"
            )

if 정합상세.duplicated(
    ["환자", "비교영상", "비교조건"]
).any():

    raise ValueError(
        "정합 상세 비교 중복"
    )

if CTP결과.duplicated(
    ["환자", "프레임번호"]
).any():

    raise ValueError(
        "CTP 대표 프레임 중복"
    )

for 환자, G in CTP결과.groupby("환자"):

    전체프레임 = set(
        G["전체프레임수"].astype(int)
    )

    if len(전체프레임) != 1:

        raise ValueError(
            f"{환자}: 전체 프레임 수 불일치"
        )

    n = next(iter(전체프레임))

    if set(
        G["프레임번호"].astype(int)
    ) != {0, n // 2}:

        raise ValueError(
            f"{환자}: 대표 프레임 구성 불일치"
        )

if not 공간정보["CT격자일치"].map(
    참값
).all():

    raise RuntimeError(
        "CT 격자 불일치 영상 발견"
    )

print("\n[검사 조합 및 중복 검증]")
print("공간정보:", len(공간정보))
print("정합 비교:", len(정합지표))
print("정합 상세 비교:", len(정합상세))
print("병변 신호:", len(병변신호))
print("Atlas 비교:", len(Atlas결과))
print("CTP 대표 프레임:", len(CTP결과))


# =============================================================================
# 8. STEP 27-89A 관류 특수값 검사 결과
# =============================================================================

관류특수값 = CSV읽기(
    이전A폴더 /
    "06_원본정합_특수값비교.csv",
    [
        "환자",
        "관류종류",
        "원본Inf수",
        "정합Inf수",
        "원본65504수",
        "정합65504수",
        "원본최소",
        "정합최소",
    ]
)

환자범위검증(
    관류특수값,
    "환자",
    "원본-정합 관류 특수값"
)

if 관류특수값.duplicated(
    ["환자", "관류종류"]
).any():

    raise ValueError(
        "관류 특수값 검사 중복"
    )

관류특수값["관류종류"] = (
    관류특수값["관류종류"]
    .astype(str)
    .str.upper()
)

for 환자, G in 관류특수값.groupby("환자"):

    if (
        len(G) != 4
        or set(G["관류종류"])
        != {"CBF", "CBV", "MTT", "TMAX"}
    ):

        raise ValueError(
            f"{환자}: 관류지도 검사 조합 불일치"
        )

관류수치열 = [
    "원본Inf수",
    "정합Inf수",
    "원본65504수",
    "정합65504수",
]

for 열 in 관류수치열:

    관류특수값[열] = pd.to_numeric(
        관류특수값[열],
        errors="coerce"
    )

    if (
        관류특수값[열].isna().any()
        or not np.isfinite(
            관류특수값[열]
        ).all()
        or (관류특수값[열] < 0).any()
    ):

        raise ValueError(
            f"관류 특수값 집계 오류: {열}"
        )


# =============================================================================
# 9. STEP 27-89B 촬영 범위 후보 검사 결과
# =============================================================================

후보포함률 = CSV읽기(
    이전B폴더 /
    "06_후보마스크별_병변포함률.csv"
)

후보마스크목록 = CSV읽기(
    이전B폴더 /
    "09_후보마스크_저장경로.csv",
    [
        "환자",
        "후보마스크",
        "경로",
    ]
)

포함환자열 = 컬럼확인(
    후보포함률,
    ["환자", "subject"],
    "후보 포함률 환자 ID"
)

포함후보열 = 컬럼확인(
    후보포함률,
    ["후보마스크", "후보종류", "후보"],
    "촬영 범위 후보 종류"
)

포함률열 = 컬럼확인(
    후보포함률,
    [
        "병변포함률_pct",
        "전체병변포함률_pct",
        "실제병변포함률_pct",
        "후보내병변비율_pct",
        "병변포함비율_pct",
    ],
    "후보 마스크 병변 포함률"
)

후보포함률 = 후보포함률.rename(
    columns={
        포함환자열: "환자",
        포함후보열: "후보",
        포함률열: "포함률_pct",
    }
)

환자범위검증(
    후보포함률,
    "환자",
    "CTP 후보 병변 포함률"
)

환자범위검증(
    후보마스크목록,
    "환자",
    "CTP 후보 마스크 목록"
)

if 후보포함률.duplicated(
    ["환자", "후보"]
).any():

    raise ValueError(
        "CTP 후보 병변 포함률 중복"
    )

for 환자, G in 후보포함률.groupby("환자"):

    if not {
        "geometry_candidate",
        "dynamic_candidate",
    } <= set(G["후보"]):

        raise ValueError(
            f"{환자}: 주요 CTP 후보 누락"
        )

유효포함률 = pd.to_numeric(
    후보포함률["포함률_pct"],
    errors="coerce"
).dropna()

if (
    (유효포함률 < 0)
    | (유효포함률 > 100)
).any():

    raise ValueError(
        "CTP 포함률 범위 오류"
    )


# =============================================================================
# 10. STEP 27-89C CTP 일정 신호 및 Atlas 결과
# =============================================================================

CTP일정신호 = CSV읽기(
    이전C폴더 /
    "10_CTP일정신호_패딩후보검증.csv",
    [
        "환자",
        "대표일정신호값",
        "Atlas내일정신호비율_pct",
        "병변내일정신호비율_pct",
        "Atlas내_Dice",
    ]
)

이전Atlas결과 = CSV읽기(
    이전C폴더 /
    "08_Atlas별_병변포함률.csv"
)

이전병변재현성 = CSV읽기(
    이전C폴더 /
    "15_이전27_89_병변재현성검증.csv"
)

환자범위검증(
    CTP일정신호,
    "환자",
    "CTP 일정 신호",
    환자중복금지=True
)

환자범위검증(
    이전Atlas결과,
    "환자",
    "이전 Atlas 결과"
)

환자범위검증(
    이전병변재현성,
    "환자",
    "이전 병변 재현성",
    환자중복금지=True
)

C_Atlas종류열 = 컬럼확인(
    이전Atlas결과,
    ["Atlas종류", "Atlas", "Atlas이름"],
    "이전 Atlas 종류"
)

C_포함률열 = 컬럼확인(
    이전Atlas결과,
    [
        "병변포함률_pct",
        "Atlas내병변비율_pct",
    ],
    "이전 Atlas 병변 포함률"
)

이전Atlas비교 = 이전Atlas결과[
    ["환자", C_Atlas종류열, C_포함률열]
].copy()

이전Atlas비교.columns = [
    "환자",
    "Atlas종류",
    "이전포함률_pct",
]

이전Atlas비교["Atlas종류"] = (
    이전Atlas비교["Atlas종류"]
    .astype(str)
    .replace({
        "BrainnetomeAtlas": "Brainnetome",
        "Brainnetome Atlas": "Brainnetome",
        "Arterial": "동맥Atlas",
        "ArterialAtlas": "동맥Atlas",
        "Arterial Atlas": "동맥Atlas",
    })
)

if 이전Atlas비교.duplicated(
    ["환자", "Atlas종류"]
).any():

    raise ValueError(
        "이전 Atlas 검사 중복"
    )

Atlas재현성 = Atlas결과.merge(
    이전Atlas비교,
    on=["환자", "Atlas종류"],
    how="outer",
    validate="one_to_one",
    indicator=True
)

if not (
    Atlas재현성["_merge"] == "both"
).all():

    raise ValueError(
        "이전 Atlas 검사와 현재 결과 조합 불일치"
    )

Atlas재현성["포함률차이_pctp"] = (
    Atlas재현성["병변포함률_pct"]
    -
    Atlas재현성["이전포함률_pct"]
)

Atlas재현성["재현성일치"] = np.isclose(
    Atlas재현성["병변포함률_pct"],
    Atlas재현성["이전포함률_pct"],
    atol=1e-5,
    rtol=0,
    equal_nan=True
)

CSV저장(
    Atlas재현성,
    "01_Atlas_이전결과_재현성검증.csv"
)

if not Atlas재현성[
    "재현성일치"
].all():

    raise RuntimeError(
        "Atlas 병변 포함률 재현성 불일치"
    )


# =============================================================================
# 11. STEP 27-89C-1 원본 자료 확보 결과
# =============================================================================

원본자료결과 = CSV읽기(
    이전C1폴더 /
    "17_환자별_원본자료확보가능성.csv",
    [
        "환자",
        "원본가능DWI후보수",
        "원본가능병변후보수",
        "원본DWI확정",
        "원본병변확정",
        "정합변환확정",
    ]
)

환자범위검증(
    원본자료결과,
    "환자",
    "원본 자료 확보 결과",
    환자중복금지=True
)


# =============================================================================
# 12. 대표 환자 9명의 시각적 QC 관찰 기록
# =============================================================================

# 이 결과는 앞선 대화에서 실제로 제시된
# Axial, Coronal, Sagittal PNG 이미지에 대한
# AI 보조 예비 관찰 내용을 기록한 것입니다.
#
# 영상의학 전문의의 임상적 검증 결과가 아니며,
# 원본 3D 의료영상 전체 검토 결과도 아닙니다.
#
# 이 관찰 결과를 환자 자동 제외 또는
# 초기 예측 모델의 입력에 사용하지 않습니다.

시각QC기록 = {
    "sub-stroke0001": {
        "CT_CTA": "대표단면_대체로대응",
        "CT_DWI": "대표단면_대체로대응",
        "DWI_병변": "주요고신호와대응",
        "ADC": "주요병변상대적저신호",
        "Atlas": "일부경계검토",
        "MRI배경이상": False,
        "CTA범위제한의심": False,
        "판정": "예비양호",
        "관찰내용": (
            "주요 병변과 DWI 고신호 대응. "
            "일부 병변은 Atlas 할당 경계에 위치."
        ),
    },

    "sub-stroke0008": {
        "CT_CTA": "대표단면_대체로대응",
        "CT_DWI": "대표단면_대체로대응",
        "DWI_병변": "주요고신호와대응",
        "ADC": "신호방향추가검토",
        "Atlas": "상부경계검토",
        "MRI배경이상": False,
        "CTA범위제한의심": False,
        "판정": "REVIEW",
        "관찰내용": (
            "뇌 상부 다발성 병변. "
            "DWI 대응은 관찰되나 ADC 저신호가 "
            "모든 병변에서 명확하지 않음. "
            "CTP 관측 범위는 현재 이미지로 판단 불가."
        ),
    },

    "sub-stroke0009": {
        "CT_CTA": "정량이동경고_추가검토",
        "CT_DWI": "대표단면_대체로대응",
        "DWI_병변": "주요고신호와대응",
        "ADC": "주요병변상대적저신호",
        "Atlas": "일부경계검토",
        "MRI배경이상": False,
        "CTA범위제한의심": False,
        "판정": "REVIEW",
        "관찰내용": (
            "정량적 CTA 이동 경고 존재. "
            "대표 단면에서 심각한 전체 위치 불일치는 "
            "뚜렷하지 않음."
        ),
    },

    "sub-stroke0037": {
        "CT_CTA": "대표단면_대체로대응",
        "CT_DWI": "대표단면_대체로대응",
        "DWI_병변": "주요고신호와대응",
        "ADC": "주요병변상대적저신호",
        "Atlas": "일부경계검토",
        "MRI배경이상": False,
        "CTA범위제한의심": False,
        "판정": "REVIEW",
        "관찰내용": (
            "주요 DWI 병변 대응 관찰. "
            "CTP 헤더 기반 공간 대응 및 "
            "촬영 범위 후보 불일치에 대한 "
            "직접적인 CTP 검토 필요."
        ),
    },

    "sub-stroke0045": {
        "CT_CTA": "정량이동경고_추가검토",
        "CT_DWI": "대표단면_대체로대응",
        "DWI_병변": "주요고신호와대응",
        "ADC": "주요병변상대적저신호",
        "Atlas": "경계불일치의심",
        "MRI배경이상": False,
        "CTA범위제한의심": False,
        "판정": "REVIEW",
        "관찰내용": (
            "DWI 주요 병변 대응 관찰. "
            "Atlas 상부 및 하부 경계가 "
            "뇌 조직 경계를 벗어나는 것처럼 보임."
        ),
    },

    "sub-stroke0074": {
        "CT_CTA": "대표단면_대체로대응",
        "CT_DWI": "대표단면_대체로대응",
        "DWI_병변": "다수소병변고신호대응",
        "ADC": "일부병변상대적저신호",
        "Atlas": "피질표면경계검토",
        "MRI배경이상": False,
        "CTA범위제한의심": False,
        "판정": "REVIEW",
        "관찰내용": (
            "서로 떨어진 작은 병변 다수 관찰. "
            "병변 연결요소별 검출 성능 분석에 활용. "
            "CTP 후보 차이는 미해결."
        ),
    },

    "sub-stroke0094": {
        "CT_CTA": "정량이동경고_추가검토",
        "CT_DWI": "비대칭구조및배경추가검토",
        "DWI_병변": "상부미세병변추가검토",
        "ADC": "배경및미세병변검토",
        "Atlas": "구조적대응불일치의심",
        "MRI배경이상": True,
        "CTA범위제한의심": False,
        "판정": "우선REVIEW",
        "관찰내용": (
            "비대칭적 뇌 구조와 광범위한 저음영 관찰. "
            "DWI ADC 외부에 띠 및 삼각형 신호 관찰. "
            "작은 상부 병변의 관류 관측 가능성 미확정."
        ),
    },

    "sub-stroke0113": {
        "CT_CTA": "범위제한및정량이동경고",
        "CT_DWI": "대표단면_대체로대응",
        "DWI_병변": "주요고신호와대응",
        "ADC": "주요병변대응관찰",
        "Atlas": "일부경계검토",
        "MRI배경이상": True,
        "CTA범위제한의심": True,
        "판정": "우선REVIEW",
        "관찰내용": (
            "CTA 하부 직선 및 경사 영상 경계 관찰. "
            "DWI ADC 외부 밝은 띠 관찰. "
            "MTT 이상값과의 직접적 인과관계는 미확정."
        ),
    },

    "sub-stroke0187": {
        "CT_CTA": "대표단면_대체로대응",
        "CT_DWI": "대표단면_대체로대응",
        "DWI_병변": "넓은병변고신호대응",
        "ADC": "주요병변상대적저신호",
        "Atlas": "피질외곽경계불일치의심",
        "MRI배경이상": True,
        "CTA범위제한의심": False,
        "판정": "우선REVIEW",
        "관찰내용": (
            "넓은 피질 인접 병변과 DWI 고신호 대응. "
            "일부 병변은 Atlas 외곽 경계와 인접. "
            "MRI 영상 가장자리 띠 신호 관찰. "
            "CTP 헤더 기반 공간 대응 검토 필요."
        ),
    },
}

if not set(시각QC기록) <= 개발군:

    raise RuntimeError(
        "시각 QC 기록에 개발군 외 환자 포함"
    )

시각QC결과 = []

for 환자 in sorted(개발군):

    기록 = 시각QC기록.get(환자)

    이미지목록 = [
        이전C2폴더 /
        "anatomical_QC" /
        f"{환자}_{방향}_QC.png"
        for 방향 in (
            "Axial",
            "Coronal",
            "Sagittal",
        )
    ]

    존재이미지 = [
        str(p)
        for p in 이미지목록
        if p.is_file()
    ]

    if 기록 is not None:

        if len(존재이미지) != 3:

            raise FileNotFoundError(
                f"{환자}: 검토된 QC 이미지 경로 누락"
            )

        for 경로 in 이미지목록:

            입력기록추가(경로)

        결과 = {
            "환자": 환자,
            "AI보조시각QC수행": True,
            "검토자": "AI-assisted preliminary review",
            "검토범위": "첨부 코드의 예비 관찰 기록과 대표단면 PNG 3방향",
            "영상의학전문의검증": False,
            "전체3D검토": False,
            "실제좌우확정": False,
            "CTP시각검증": False,
            "QC이미지수": len(존재이미지),
            "QC이미지경로": ";".join(존재이미지),
            **기록,
        }

    else:

        결과 = {
            "환자": 환자,
            "AI보조시각QC수행": False,
            "검토자": "",
            "검토범위": "",
            "영상의학전문의검증": False,
            "전체3D검토": False,
            "실제좌우확정": False,
            "CTP시각검증": False,
            "QC이미지수": len(존재이미지),
            "QC이미지경로": ";".join(존재이미지),
            "CT_CTA": "미검토",
            "CT_DWI": "미검토",
            "DWI_병변": "미검토",
            "ADC": "미검토",
            "Atlas": "미검토",
            "MRI배경이상": None,
            "CTA범위제한의심": None,
            "판정": "미검토",
            "관찰내용": "",
        }

    시각QC결과.append(결과)

CSV저장(
    시각QC결과,
    "02_대표환자_시각적QC검토기록.csv"
)


# =============================================================================
# 13. 환자별 공간 품질 정보 통합
# =============================================================================

print("\n" + "=" * 90)
print("환자별 공간 품질 결과 취합")
print("=" * 90)

환자결과 = 환자결과.set_index("환자")
CTP일정신호 = CTP일정신호.set_index("환자")
원본자료결과 = 원본자료결과.set_index("환자")
H5변환 = H5변환.set_index("환자")

기존우선집합 = set(
    기존우선검토["환자"]
)

통합품질결과 = []
경고상세결과 = []


def 경고등록(
    경고목록,
    환자,
    코드,
    구분,
    근거,
    출처,
    추적정답사용=False
):

    경고목록.append(코드)

    경고상세결과.append({
        "환자": 환자,
        "경고코드": 코드,
        "경고구분": 구분,
        "검토근거": 근거,
        "출처": 출처,
        "추적영상또는정답사용": 추적정답사용,
        "실제오류확정": False,
        "환자자동제외": False,
        "모델입력사용": False,
    })


for 환자 in sorted(개발군):

    경고 = []

    기본 = 환자결과.loc[환자]

    공간G = 공간정보.loc[
        공간정보["환자"] == 환자
    ]

    정합G = 정합지표.loc[
        정합지표["환자"] == 환자
    ]

    병변G = 병변신호.loc[
        병변신호["환자"] == 환자
    ]

    AtlasG = Atlas결과.loc[
        Atlas결과["환자"] == 환자
    ]

    관류G = 관류특수값.loc[
        관류특수값["환자"] == 환자
    ]

    CTPG = CTP결과.loc[
        CTP결과["환자"] == 환자
    ].sort_values("프레임번호")

    포함G = 후보포함률.loc[
        후보포함률["환자"] == 환자
    ]

    일정 = CTP일정신호.loc[환자]

    시각 = 시각QC기록.get(환자)

    # -------------------------------------------------------------------------
    # A. 정량적 공간 정합 경고
    # -------------------------------------------------------------------------

    이동경고쌍 = 정합G.loc[
        정합G["이동의심"].map(참값),
        "비교영상"
    ].tolist()

    반전경고쌍 = 정합G.loc[
        정합G["좌우반전검토필요"].map(참값),
        "비교영상"
    ].tolist()

    for 비교쌍 in 이동경고쌍:

        값 = 정합G.loc[
            정합G["비교영상"] == 비교쌍,
            "이동최대NMI개선"
        ].iloc[0]

        경고등록(
            경고,
            환자,
            f"{비교쌍}_TRANSLATION_REVIEW",
            "정합보조검사",
            f"NMI 개선량={값}",
            "27-89C-2",
            추적정답사용=(
                비교쌍 != "CT_CTA"
            )
        )

    for 비교쌍 in 반전경고쌍:

        경고등록(
            경고,
            환자,
            f"{비교쌍}_LATERALITY_REVIEW",
            "좌우반전보조검사",
            "반전 후 NMI 개선 경고",
            "27-89C-2",
            추적정답사용=(
                비교쌍 != "CT_CTA"
            )
        )

    # -------------------------------------------------------------------------
    # B. CTP 헤더 기반 공간 대응 경고
    # -------------------------------------------------------------------------

    첫프레임 = CTPG.iloc[0]
    중간프레임 = CTPG.iloc[1]

    첫Pearson = 숫자(
        첫프레임["Pearson"]
    )

    중간Pearson = 숫자(
        중간프레임["Pearson"]
    )

    Pearson목록 = [
        첫Pearson,
        중간Pearson,
    ]

    Pearson미확정 = any(
        x is None
        for x in Pearson목록
    )

    CTP낮은상관 = any(
        x is not None
        and x < CTP상관검토기준
        for x in Pearson목록
    )

    CTP두프레임낮은상관 = all(
        x is not None
        and x < CTP상관검토기준
        for x in Pearson목록
    )

    CTP두프레임음의상관 = all(
        x is not None
        and x < 0
        for x in Pearson목록
    )

    if CTP낮은상관:

        경고등록(
            경고,
            환자,
            "CTP_HEADER_MAPPING_LOW_CORRELATION",
            "CTP공간대응",
            f"첫={첫Pearson}, 중간={중간Pearson}",
            "27-89C-2"
        )

    if Pearson미확정:

        경고등록(
            경고,
            환자,
            "CTP_HEADER_MAPPING_UNDEFINED",
            "CTP공간대응",
            "대표 프레임 상관계수 계산 불가",
            "27-89C-2"
        )

    # -------------------------------------------------------------------------
    # C. CTP 촬영 범위 후보 차이
    # -------------------------------------------------------------------------

    후보Dice = 숫자(
        일정["Atlas내_Dice"]
    )

    후보Dice낮음 = (
        후보Dice is not None
        and 후보Dice < CTP후보Dice검토기준
    )

    if 후보Dice낮음:

        경고등록(
            경고,
            환자,
            "CTP_COVERAGE_CANDIDATE_DISAGREEMENT",
            "CTP촬영범위후보",
            f"Atlas 내부 Dice={후보Dice}",
            "27-89C"
        )

    if 후보Dice is None:

        경고등록(
            경고,
            환자,
            "CTP_COVERAGE_DICE_UNDEFINED",
            "CTP촬영범위후보",
            "후보 마스크 Dice 미확정",
            "27-89C"
        )

    def 포함률가져오기(후보):

        G = 포함G.loc[
            포함G["후보"] == 후보
        ]

        if len(G) != 1:

            return None

        return 숫자(
            G.iloc[0]["포함률_pct"]
        )

    Geometry포함률 = 포함률가져오기(
        "geometry_candidate"
    )

    Dynamic포함률 = 포함률가져오기(
        "dynamic_candidate"
    )

    교집합포함률 = 포함률가져오기(
        "geometry_dynamic_intersection"
    )

    낮은병변포함률 = any(
        x is not None
        and x < 병변후보포함률검토기준_pct
        for x in (
            Geometry포함률,
            Dynamic포함률,
        )
    )

    두후보병변포함률0 = (
        Geometry포함률 == 0
        and Dynamic포함률 == 0
    )

    if 낮은병변포함률:

        경고등록(
            경고,
            환자,
            "REFERENCE_LESION_LOW_CANDIDATE_OVERLAP",
            "정답기반촬영범위진단",
            (
                f"Geometry={Geometry포함률}%, "
                f"Dynamic={Dynamic포함률}%"
            ),
            "27-89B",
            추적정답사용=True
        )

    # -------------------------------------------------------------------------
    # D. 관류 특수값
    # -------------------------------------------------------------------------

    Inf수 = int(
        관류G["정합Inf수"].sum()
    )

    특수65504수 = int(
        관류G["정합65504수"].sum()
    )

    원본Inf수 = int(
        관류G["원본Inf수"].sum()
    )

    Inf관류지도 = 관류G.loc[
        관류G["정합Inf수"] > 0,
        "관류종류"
    ].tolist()

    특수65504지도 = 관류G.loc[
        관류G["정합65504수"] > 0,
        "관류종류"
    ].tolist()

    if Inf수 > 0:

        경고등록(
            경고,
            환자,
            "PERFUSION_NONFINITE_VALUES",
            "관류값품질",
            (
                f"정합 Inf={Inf수}, "
                f"지도={Inf관류지도}"
            ),
            "27-89A"
        )

    if 특수65504수 > 0:

        경고등록(
            경고,
            환자,
            "PERFUSION_65504_CANDIDATE",
            "관류값품질",
            (
                f"±65504 후보={특수65504수}, "
                f"지도={특수65504지도}"
            ),
            "27-89A"
        )

    # -------------------------------------------------------------------------
    # E. DWI ADC 신호 대응
    # -------------------------------------------------------------------------

    DWI행 = 병변G.loc[
        병변G["영상종류"] == "DWI"
    ].iloc[0]

    ADC행 = 병변G.loc[
        병변G["영상종류"] == "ADC"
    ].iloc[0]

    DWI분리도 = 숫자(
        DWI행["기대방향분리도"]
    )

    ADC분리도 = 숫자(
        ADC행["기대방향분리도"]
    )

    DWI방향 = (
        참값(
            DWI행["기대방향중앙값일치"]
        )
        if DWI분리도 is not None
        else None
    )

    ADC방향 = (
        참값(
            ADC행["기대방향중앙값일치"]
        )
        if ADC분리도 is not None
        else None
    )

    if DWI방향 is not True:

        경고등록(
            경고,
            환자,
            "DWI_REFERENCE_SIGNAL_REVIEW",
            "추적정답품질",
            f"기대방향 분리도={DWI분리도}",
            "27-89C-2",
            추적정답사용=True
        )

    if ADC방향 is not True:

        경고등록(
            경고,
            환자,
            "ADC_REFERENCE_SIGNAL_REVIEW",
            "추적정답품질",
            f"기대방향 분리도={ADC분리도}",
            "27-89C-2",
            추적정답사용=True
        )

    # -------------------------------------------------------------------------
    # F. Atlas 병변 포함 범위
    # -------------------------------------------------------------------------

    동맥행 = AtlasG.loc[
        AtlasG["Atlas종류"] == "동맥Atlas"
    ].iloc[0]

    BNA행 = AtlasG.loc[
        AtlasG["Atlas종류"] == "Brainnetome"
    ].iloc[0]

    동맥포함률 = 숫자(
        동맥행["병변포함률_pct"]
    )

    BNA포함률 = 숫자(
        BNA행["병변포함률_pct"]
    )

    전체병변부피 = 숫자(
        동맥행["병변전체부피_mL"]
    )

    if not np.isclose(
        동맥행["병변전체부피_mL"],
        BNA행["병변전체부피_mL"],
        atol=1e-6,
        rtol=0
    ):

        raise ValueError(
            f"{환자}: Atlas별 전체 병변 부피 불일치"
        )

    동맥외병변부피 = (
        전체병변부피
        * (1 - 동맥포함률 / 100)
        if 전체병변부피 is not None
        and 동맥포함률 is not None
        else None
    )

    BNA외병변부피 = (
        전체병변부피
        * (1 - BNA포함률 / 100)
        if 전체병변부피 is not None
        and BNA포함률 is not None
        else None
    )

    # Atlas 외부 병변의 존재는
    # 그 자체로 정합 오류로 판정하지 않습니다.

    # -------------------------------------------------------------------------
    # G. H5 변환 및 영상 헤더
    # -------------------------------------------------------------------------

    H5행 = H5변환.loc[환자]

    H5읽기성공 = 참값(
        H5행["SimpleITK읽기성공"]
    )

    H5역변환가능 = 참값(
        H5행["역변환생성가능"]
    )

    if not H5읽기성공 or not H5역변환가능:

        경고등록(
            경고,
            환자,
            "NCCT_MNI_TRANSFORM_REVIEW",
            "Atlas변환",
            "변환 읽기 또는 역변환 검사 확인 필요",
            "27-89C-2"
        )

    sform미활성수 = int(
        (
            pd.to_numeric(
                공간G["sform_code"],
                errors="coerce"
            ) == 0
        ).sum()
    )

    # sform_code == 0 자체를 정합 오류로
    # 판정하지 않고 기록만 보존합니다.

    # -------------------------------------------------------------------------
    # H. 대표 단면 시각적 QC
    # -------------------------------------------------------------------------

    MRI배경이상관찰 = (
        시각["MRI배경이상"]
        if 시각 is not None
        else None
    )

    CTA범위제한관찰 = (
        시각["CTA범위제한의심"]
        if 시각 is not None
        else None
    )

    if MRI배경이상관찰 is True:

        경고등록(
            경고,
            환자,
            "MRI_BACKGROUND_ARTIFACT_CANDIDATE",
            "추적영상시각QC",
            "뇌 조직 외부 띠 또는 삼각형 신호",
            "AI 보조 대표단면 QC",
            추적정답사용=True
        )

    if CTA범위제한관찰 is True:

        경고등록(
            경고,
            환자,
            "CTA_COVERAGE_LIMITATION_CANDIDATE",
            "초기영상시각QC",
            "CTA 하부 직선 및 경사 영상 경계",
            "AI 보조 대표단면 QC"
        )

    Atlas경계의심 = (
        시각 is not None
        and "불일치의심" in 시각["Atlas"]
    )

    if Atlas경계의심:

        경고등록(
            경고,
            환자,
            "ATLAS_BOUNDARY_REVIEW",
            "Atlas시각QC",
            시각["Atlas"],
            "AI 보조 대표단면 QC",
            추적정답사용=True
        )

    # -------------------------------------------------------------------------
    # I. 최종 검토 우선순위
    # -------------------------------------------------------------------------

    우선검토필요 = (
        환자 in 기존우선집합
        or len(경고) > 0
    )

    집중검토필요 = (
        CTP두프레임음의상관
        or 특수65504수 > 0
        or 두후보병변포함률0
        or MRI배경이상관찰 is True
        or CTA범위제한관찰 is True
    )

    if 집중검토필요:

        우선순위 = "HIGH_REVIEW"

    elif 우선검토필요:

        우선순위 = "REVIEW"

    else:

        우선순위 = "ROUTINE_REVIEW"

    # 모든 환자의 실제 해부학적 정합은
    # 아직 독립적으로 확정되지 않았습니다.

    통합품질결과.append({
        "환자": 환자,
        "split": "개발자료",

        "기본영상검사성공": 참값(
            기본["기본영상검사성공"]
        ),

        "정합정량검사완료": 참값(
            기본["정합비교전체완료"]
        ),

        "ADC확보": 참값(
            기본["ADC검사성공"]
        ),

        "영상격자일치": bool(
            공간G["CT격자일치"].map(참값).all()
        ),

        "이동의심비교쌍수": len(이동경고쌍),
        "이동의심비교쌍": ";".join(이동경고쌍),

        "반전의심비교쌍수": len(반전경고쌍),
        "반전의심비교쌍": ";".join(반전경고쌍),

        "CTP첫프레임Pearson": 첫Pearson,
        "CTP중간프레임Pearson": 중간Pearson,

        "CTP낮은상관검토": CTP낮은상관,
        "CTP두프레임낮은상관": CTP두프레임낮은상관,
        "CTP두프레임음의상관": CTP두프레임음의상관,
        "CTP상관미확정": Pearson미확정,

        "CTPGeometryDynamic_AtlasDice": 후보Dice,
        "CTP후보Dice검토": 후보Dice낮음,

        "Geometry병변포함률_pct": Geometry포함률,
        "Dynamic병변포함률_pct": Dynamic포함률,
        "교집합병변포함률_pct": 교집합포함률,

        "병변후보포함률낮음": 낮은병변포함률,
        "두후보병변포함률0": 두후보병변포함률0,

        "CTP대표일정신호값": 숫자(
            일정["대표일정신호값"]
        ),

        "Atlas내CTP일정신호비율_pct": 숫자(
            일정["Atlas내일정신호비율_pct"]
        ),

        "병변내CTP일정신호비율_pct": 숫자(
            일정["병변내일정신호비율_pct"]
        ),

        "정합관류Inf수": Inf수,
        "원본관류Inf수": 원본Inf수,

        "정합관류65504수": 특수65504수,

        "관류Inf발견지도": ";".join(
            Inf관류지도
        ),

        "관류65504발견지도": ";".join(
            특수65504지도
        ),

        "DWI기대방향일치": DWI방향,
        "ADC기대방향일치": ADC방향,

        "DWI분리도": DWI분리도,
        "ADC분리도": ADC분리도,

        "전체병변부피_mL": 전체병변부피,

        "동맥Atlas병변포함률_pct": 동맥포함률,
        "Brainnetome병변포함률_pct": BNA포함률,

        "동맥Atlas외부병변부피_mL": 동맥외병변부피,
        "Brainnetome외부병변부피_mL": BNA외병변부피,

        "H5변환읽기성공": H5읽기성공,
        "H5역변환가능": H5역변환가능,

        "sform미활성영상수": sform미활성수,

        "AI보조시각QC수행": 시각 is not None,

        "MRI배경이상관찰": MRI배경이상관찰,
        "CTA범위제한의심": CTA범위제한관찰,
        "Atlas경계불일치의심": Atlas경계의심,

        "시각QC판정": (
            시각["판정"]
            if 시각 is not None
            else "미검토"
        ),

        "기존우선검토": 환자 in 기존우선집합,
        "종합우선검토필요": 우선검토필요,

        "신규우선검토": (
            우선검토필요
            and 환자 not in 기존우선집합
        ),

        "검토우선순위": 우선순위,

        "경고수": len(경고),
        "경고목록": ";".join(경고),

        "원본DWI확정": 참값(
            원본자료결과.loc[
                환자,
                "원본DWI확정"
            ]
        ),

        "원본병변확정": 참값(
            원본자료결과.loc[
                환자,
                "원본병변확정"
            ]
        ),

        "실제해부학정합확정": False,
        "실제좌우정확성확정": False,
        "실제CTP촬영범위확정": False,
        "실제원본병변보존확정": False,

        "전문의검증완료": False,

        "개발코호트유지": True,
        "환자자동제외": False,
        "영상자동수정": False,

        "QC정보모델입력사용": False,

        "후속관류검증진행가능": True,
        "최종모델학습승인": False,
        "최종공간품질판정": "REVIEW",
    })


# =============================================================================
# 14. 통합 품질 관리표 저장
# =============================================================================

통합DF = pd.DataFrame(
    통합품질결과
)

환자범위검증(
    통합DF,
    "환자",
    "최종 통합 품질 관리표",
    환자중복금지=True
)

if not 통합DF[
    "개발코호트유지"
].all():

    raise RuntimeError(
        "개발 코호트 유지 조건 불일치"
    )

if 통합DF[
    "환자자동제외"
].any():

    raise RuntimeError(
        "환자 자동 제외 발견"
    )

if 통합DF[
    "QC정보모델입력사용"
].any():

    raise RuntimeError(
        "QC 정보 모델 입력 사용 발견"
    )

CSV저장(
    통합DF,
    "03_최종_환자별_공간품질관리표_QC전용.csv"
)

경고DF = pd.DataFrame(
    경고상세결과
)

CSV저장(
    경고DF,
    "04_환자별_공간품질경고_상세.csv"
)


# =============================================================================
# 15. 우선 검토 환자 재구성
# =============================================================================

우선순위정렬 = {
    "HIGH_REVIEW": 0,
    "REVIEW": 1,
    "ROUTINE_REVIEW": 2,
}

우선검토DF = 통합DF.loc[
    통합DF["종합우선검토필요"]
].copy()

우선검토DF["_정렬"] = (
    우선검토DF["검토우선순위"]
    .map(우선순위정렬)
)

우선검토DF = 우선검토DF.sort_values(
    ["_정렬", "경고수", "환자"],
    ascending=[True, False, True]
).drop(columns="_정렬")

우선표시열 = [
    "환자",
    "검토우선순위",
    "기존우선검토",
    "신규우선검토",
    "AI보조시각QC수행",
    "경고수",
    "경고목록",
    "CTP첫프레임Pearson",
    "CTP중간프레임Pearson",
    "CTPGeometryDynamic_AtlasDice",
    "정합관류Inf수",
    "정합관류65504수",
    "ADC기대방향일치",
    "MRI배경이상관찰",
    "CTA범위제한의심",
]

CSV저장(
    우선검토DF[우선표시열],
    "05_최종_우선검토환자_목록.csv"
)

신규검토DF = 우선검토DF.loc[
    우선검토DF["신규우선검토"]
]

CSV저장(
    신규검토DF[우선표시열],
    "06_신규추가_우선검토환자.csv"
)

미검토DF = 우선검토DF.loc[
    ~우선검토DF["AI보조시각QC수행"]
]

CSV저장(
    미검토DF[우선표시열],
    "07_추가시각검토_필요환자.csv"
)


# =============================================================================
# 16. CTP 공간 대응 및 관류 특수값 종합
# =============================================================================

CTP종합열 = [
    "환자",
    "CTP첫프레임Pearson",
    "CTP중간프레임Pearson",
    "CTP낮은상관검토",
    "CTP두프레임낮은상관",
    "CTP두프레임음의상관",
    "CTP상관미확정",
    "CTPGeometryDynamic_AtlasDice",
    "CTP후보Dice검토",
    "Geometry병변포함률_pct",
    "Dynamic병변포함률_pct",
    "교집합병변포함률_pct",
    "병변후보포함률낮음",
    "두후보병변포함률0",
    "CTP대표일정신호값",
    "Atlas내CTP일정신호비율_pct",
    "병변내CTP일정신호비율_pct",
    "정합관류Inf수",
    "정합관류65504수",
    "관류Inf발견지도",
    "실제CTP촬영범위확정",
]

CSV저장(
    통합DF[CTP종합열],
    "08_CTP_공간대응_관류품질_종합.csv"
)

관류품질요약 = []

for 종류, G in 관류특수값.groupby(
    "관류종류"
):

    관류품질요약.append({
        "관류종류": 종류,

        "검사환자수": G["환자"].nunique(),

        "원본Inf발견환자수": int(
            (G["원본Inf수"] > 0).sum()
        ),

        "정합Inf발견환자수": int(
            (G["정합Inf수"] > 0).sum()
        ),

        "원본Inf전체수": int(
            G["원본Inf수"].sum()
        ),

        "정합Inf전체수": int(
            G["정합Inf수"].sum()
        ),

        "정합65504발견환자수": int(
            (G["정합65504수"] > 0).sum()
        ),

        "정합65504전체수": int(
            G["정합65504수"].sum()
        ),

        "원본최소값": 숫자(
            pd.to_numeric(
                G["원본최소"],
                errors="coerce"
            ).min()
        ),

        "정합최소값": 숫자(
            pd.to_numeric(
                G["정합최소"],
                errors="coerce"
            ).min()
        ),

        "실제물리단위확정": False,
        "특수값발생원인확정": False,
        "처리정책최종확정": False,
    })

CSV저장(
    관류품질요약,
    "09_관류지도별_특수값_종합요약.csv"
)


# =============================================================================
# 17. Atlas 포함률 및 분석 범위 종합
# =============================================================================

Atlas범위요약 = []

for 종류, G in Atlas결과.groupby(
    "Atlas종류"
):

    포함률 = pd.to_numeric(
        G["병변포함률_pct"],
        errors="coerce"
    )

    병변부피 = pd.to_numeric(
        G["병변전체부피_mL"],
        errors="coerce"
    )

    유효 = (
        포함률.notna()
        & 병변부피.notna()
    )

    전체부피 = float(
        병변부피[유효].sum()
    )

    포함부피 = float(
        (
            병변부피[유효]
            * 포함률[유효]
            / 100.0
        ).sum()
    )

    Atlas범위요약.append({
        "Atlas종류": 종류,
        "환자수": len(G),
        "포함률계산가능환자수": int(유효.sum()),

        "환자평균병변포함률_pct": 숫자(
            포함률.mean()
        ),

        "환자중앙병변포함률_pct": 숫자(
            포함률.median()
        ),

        "최소병변포함률_pct": 숫자(
            포함률.min()
        ),

        "최대병변포함률_pct": 숫자(
            포함률.max()
        ),

        "전체병변부피_mL": 전체부피,

        "Atlas내병변부피_mL": 포함부피,

        "Atlas외병변부피_mL": (
            전체부피 - 포함부피
        ),

        "부피가중병변포함률_pct": (
            포함부피 / 전체부피 * 100
            if 전체부피 > 0
            else None
        ),

        "전체뇌마스크사용승인": False,
        "실제해부학적정합확정": False,
    })

CSV저장(
    Atlas범위요약,
    "10_Atlas_분석범위_종합요약.csv"
)


# =============================================================================
# 18. 개발군 유지 및 향후 데이터 사용 기준
# =============================================================================

# 아래 파일은 환자 선택 및 데이터 분리 관리용입니다.
# 환자별 정답 관련 품질 경고와 수치를 넣지 않습니다.
#
# 보관군은 영상이나 정답을 검사하지 않고
# 환자 ID와 분할 정보만 유지합니다.

코호트관리결과 = []

for 환자 in sorted(
    개발군 | 보관군
):

    개발여부 = 환자 in 개발군

    코호트관리결과.append({
        "subject": 환자,

        "split": (
            "개발자료"
            if 개발여부
            else "보관평가자료"
        ),

        "retain_in_cohort": True,

        "allow_development_preprocessing": 개발여부,
        "allow_exploratory_analysis": 개발여부,

        "allow_final_model_training_now": False,
        "allow_final_holdout_evaluation_now": False,

        "auto_exclude": False,
    })

CSV저장(
    코호트관리결과,
    "11_코호트_유지및데이터접근관리표.csv"
)


# =============================================================================
# 19. 모델 입력 및 데이터 누수 방지 정책
# =============================================================================

변수사용정책 = [
    {
        "자료": "NCCT",
        "역할": "초기의료영상",
        "초기예측입력": "품질검증후가능",
        "조건": "유효 영상 범위 및 전처리 확인",
    },
    {
        "자료": "CTA",
        "역할": "초기혈관영상",
        "초기예측입력": "품질검증후가능",
        "조건": "촬영 범위 및 배경값 검사 필요",
    },
    {
        "자료": "CBF CBV MTT Tmax",
        "역할": "초기관류영상",
        "초기예측입력": "27-89D검증후결정",
        "조건": "비유한값 및 물리 단위 검증",
    },
    {
        "자료": "4D CTP",
        "역할": "초기관류시계열",
        "초기예측입력": "추가검증후가능",
        "조건": "프레임 시간 단위 및 유효 범위 확인",
    },
    {
        "자료": "동맥Atlas",
        "역할": "혈관공급영역특징",
        "초기예측입력": "조건부가능",
        "조건": "초기 CT 기반 정합 및 ROI 정의 확인",
    },
    {
        "자료": "BrainnetomeAtlas",
        "역할": "해부학적영역특징",
        "초기예측입력": "조건부가능",
        "조건": "초기 CT 기반 정합 및 ROI 정의 확인",
    },
    {
        "자료": "Geometry Candidate",
        "역할": "촬영범위탐색후보",
        "초기예측입력": "미승인",
        "조건": "실제 촬영범위로 확정하지 않음",
    },
    {
        "자료": "Dynamic Candidate",
        "역할": "시간변화신호후보",
        "초기예측입력": "추가검증후가능",
        "조건": "실제 촬영범위로 확정하지 않음",
    },
    {
        "자료": "추적DWI",
        "역할": "정답품질검토",
        "초기예측입력": "금지",
        "조건": "QC 및 정답 검토 전용",
    },
    {
        "자료": "추적ADC",
        "역할": "정답품질검토",
        "초기예측입력": "금지",
        "조건": "QC 및 정답 검토 전용",
    },
    {
        "자료": "최종DWI병변마스크",
        "역할": "정답",
        "초기예측입력": "금지",
        "조건": "학습 정답 및 평가에만 사용",
    },
    {
        "자료": "추적영상기반정합품질",
        "역할": "QC",
        "초기예측입력": "금지",
        "조건": "정답 또는 미래 영상 기반 파생값",
    },
    {
        "자료": "병변부피 및 병변포함률",
        "역할": "정답기반분석",
        "초기예측입력": "금지",
        "조건": "성능 평가 및 탐색적 진단 전용",
    },
    {
        "자료": "최종공간품질관리표",
        "역할": "QC",
        "초기예측입력": "금지",
        "조건": "환자별 품질 경고 관리 전용",
    },
    {
        "자료": "실제재관류관련시간",
        "역할": "시간조건변수",
        "초기예측입력": "조건부연구변수",
        "조건": (
            "초기 시점에 확정된 관측값으로 취급 금지. "
            "시간 조건부 예측 연구에서만 사용하고 "
            "인과적 치료 효과로 해석하지 않음."
        ),
    },
]

CSV저장(
    변수사용정책,
    "12_모델입력_데이터누수방지정책.csv"
)


# =============================================================================
# 20. STEP 27-89D 후속 처리 정책
# =============================================================================

# 이번 단계에서는 다음 정책을 연구 설계 수준에서
# 정리합니다.
#
# 실제 voxel 유효값 마스크 생성이나 관류값 수정을
# 수행하지 않습니다.

후속정책 = {
    "policy_version": "27-89C-3-v1",

    "study_scope": (
        "기존 독립 연구의 관류 유효값 검증 준비"
    ),

    "team_model_integration": False,

    "cohort": {
        "development_n": 71,
        "holdout_n": 18,
        "automatic_patient_exclusion": False,
        "holdout_access_allowed_now": False,
    },

    "reference_label": {
        "source": "NCCT-aligned follow-up DWI lesion mask",
        "retain_as_reference_label": True,
        "native_lesion_preservation_confirmed": False,
        "individual_small_lesion_accuracy_confirmed": False,
        "clinical_validation_completed": False,
        "automatic_label_modification": False,
    },

    "spatial_alignment": {
        "grid_match_is_anatomical_proof": False,
        "automatic_registration_correction": False,
        "automatic_left_right_flip": False,
        "use_NMI_as_auxiliary_QC_only": True,
        "H5_transform_direction_confirmed": False,
    },

    "analysis_domain": {
        "independent_brain_mask_confirmed": False,
        "arterial_atlas_is_whole_brain_mask": False,
        "brainnetome_is_whole_brain_mask": False,
        "hard_exclusion_using_atlas": False,
        "hard_exclusion_using_geometry_candidate": False,
        "hard_exclusion_using_dynamic_candidate": False,
        "whole_brain_analysis_domain_finalized": False,
    },

    "perfusion": {
        "original_values_preserved": True,

        "nonfinite_values_as_valid_features": False,

        "replace_invalid_values_with_zero": False,

        "missing_values_must_be_distinguished": True,

        "special_65504": (
            "특수값 후보로 별도 표시하여 "
            "27-89D에서 정책별 비교"
        ),

        "negative_values": (
            "관류 종류별 정의를 확인하기 전 "
            "일괄 제거하지 않음"
        ),

        "zero_values": (
            "정상값, 배경값, 미관측값을 "
            "자동으로 동일 취급하지 않음"
        ),

        "CTP_minus1000": (
            "4D CTP의 일정 신호 또는 배경 후보이며 "
            "관류지도 전체에 동일 기준 적용 금지"
        ),

        "actual_acquisition_coverage_confirmed": False,

        "clinical_perfusion_thresholds_approved": False,

        "scaling_and_units_confirmed": False,
    },

    "sensitivity_analysis": {
        "proposed_validity_policies": [
            "finite_only_reference",
            "finite_excluding_65504_candidate",
            "map_specific_plausibility_after_unit_review",
        ],

        "coverage_candidates": [
            "no_candidate_hard_exclusion",
            "geometry_candidate_diagnostic",
            "dynamic_candidate_diagnostic",
            "geometry_dynamic_intersection_diagnostic",
        ],

        "selection_using_holdout": False,

        "selection_using_reference_overlap_only": False,

        "note": (
            "병변 포함률을 이용하여 유효값 정책을 "
            "단독 최적화하지 않음. "
            "정답 기반 비교는 개발군 탐색 진단으로 제한."
        ),
    },

    "model_training": {
        "approved_now": False,
        "patient_level_split_required": True,
        "fit_normalization_on_training_fold_only": True,
        "fit_imputation_on_training_fold_only": True,
        "fit_thresholds_on_training_fold_only": True,
        "use_future_DWI_or_ADC_as_input": False,
        "use_QC_table_as_model_input": False,
        "preserve_final_holdout": True,
    },

    "evaluation": {
        "report_patient_level_results": True,

        "lesion_component_volume_groups_mL": [
            "<=1",
            ">1_and_<=5",
            ">5",
        ],

        "report_small_lesion_detection": True,
        "report_false_positive_volume": True,
        "report_unobserved_or_invalid_regions": True,

        "component_is_not_independent_patient": True,

        "automatic_exclusion_using_outcome_QC": False,
    },
}

JSON저장(
    후속정책,
    "13_STEP27_89D_후속분석정책.json"
)


# =============================================================================
# 21. 연구 한계 및 검증 가능 범위
# =============================================================================

연구한계 = [
    {
        "번호": 1,
        "항목": "실제 해부학적 정합",
        "현재상태": "부분검증",
        "확보근거": "격자 검사 및 정량 정합 보조 지표",
        "미확정사항": "전체 환자 3D 해부학적 정확성",
        "후속조치": "필요시 원본 기반 전문 검토",
    },
    {
        "번호": 2,
        "항목": "원본 DWI 병변 보존",
        "현재상태": "현재자료로검증불가",
        "확보근거": "27-89C-1 원본 자료 탐색",
        "미확정사항": "정합 전후 개별 병변 소실 여부",
        "후속조치": "연구 제한점으로 유지",
    },
    {
        "번호": 3,
        "항목": "CTP 실제 촬영 범위",
        "현재상태": "미확정",
        "확보근거": "Geometry 및 Dynamic 후보 검사",
        "미확정사항": "실제 정합 변환과 촬영 범위",
        "후속조치": "후보를 확정 마스크로 사용 금지",
    },
    {
        "번호": 4,
        "항목": "관류 특수값",
        "현재상태": "이상값확인",
        "확보근거": "원본 정합 Inf 및 극단값 검사",
        "미확정사항": "실제 발생 원인 및 처리 기준",
        "후속조치": "27-89D 정책 비교",
    },
    {
        "번호": 5,
        "항목": "관류 물리 단위",
        "현재상태": "미확정",
        "확보근거": "NIfTI 및 메타데이터 검사",
        "미확정사항": "지도별 물리 단위 및 scaling",
        "후속조치": "임상 임계값 적용 전 검증",
    },
    {
        "번호": 6,
        "항목": "독립 전체 뇌 마스크",
        "현재상태": "미확보",
        "확보근거": "동맥 및 Brainnetome Atlas",
        "미확정사항": "전체 뇌 조직 분석 영역",
        "후속조치": "독립 분석 영역 정의 필요",
    },
    {
        "번호": 7,
        "항목": "좌우 정확성",
        "현재상태": "탐색검사완료",
        "확보근거": "좌우 반전 비교",
        "미확정사항": "독립 해부학 표식 기반 정확성",
        "후속조치": "반전 자동 적용 금지",
    },
    {
        "번호": 8,
        "항목": "NCCT-MNI 변환",
        "현재상태": "수학적읽기검사완료",
        "확보근거": "SimpleITK 및 역변환 생성",
        "미확정사항": "실제 적용 방향 및 템플릿 대응",
        "후속조치": "Atlas 검증 제한점 기록",
    },
    {
        "번호": 9,
        "항목": "시각적 QC",
        "현재상태": "대표환자9명예비검토",
        "확보근거": "Axial Coronal Sagittal PNG 27개",
        "미확정사항": "전체 환자 및 전문의 검토",
        "후속조치": "미검토 환자를 정상으로 처리 금지",
    },
    {
        "번호": 10,
        "항목": "작은 병변 정답 품질",
        "현재상태": "부분검증",
        "확보근거": "환자별 DWI ADC 신호 대응",
        "미확정사항": "개별 작은 병변 정확성",
        "후속조치": "27-91 이후 병변별 신호 분석",
    },
    {
        "번호": 11,
        "항목": "시간 민감도",
        "현재상태": "예측기여도미확정",
        "확보근거": "기존 시간 변수 및 ROI 탐색 실험",
        "미확정사항": "시간 변수의 독립적 예측 기여",
        "후속조치": "시간 포함 제외 및 상호작용 검증",
    },
]

CSV저장(
    연구한계,
    "14_연구한계및미확정사항.csv"
)


# =============================================================================
# 22. 기존 검증 단계별 수행 상태
# =============================================================================

# 결과 파일을 기준으로 27-89D의 저장 상태를 기록합니다.
관류정책실행폴더 = sorted(
    폴더 for 폴더 in 기준폴더.glob("27_89D_perfusion_policy_audit_*")
    if 폴더.is_dir()
)
관류정책완료폴더 = [
    폴더 for 폴더 in 관류정책실행폴더
    if (폴더 / "21_최종검증요약.json").is_file()
]
관류정책중간폴더 = [
    폴더 for 폴더 in 관류정책실행폴더
    if (폴더 / "01_환자별_Fold검증.csv").is_file()
    or (폴더 / "02_환자별_검증결과_진행중.csv").is_file()
]
if 관류정책완료폴더:
    관류정책상태 = "최종요약저장"
    관류정책경로 = str(관류정책완료폴더[-1])
elif 관류정책중간폴더:
    관류정책상태 = "중간결과만저장"
    관류정책경로 = str(관류정책중간폴더[-1])
else:
    관류정책상태 = "실행결과미확인"
    관류정책경로 = ""

단계관리 = [
    {
        "단계": "27-89",
        "수행상태": "완료",
        "연구검증상태": "REVIEW",
        "주요내용": "격자 및 관류값 예비 검사",
        "재실행필요": False,
    },
    {
        "단계": "27-89A",
        "수행상태": "완료",
        "연구검증상태": "REVIEW",
        "주요내용": "원본 정합 관류 특수값 검사",
        "재실행필요": False,
    },
    {
        "단계": "27-89B",
        "수행상태": "완료",
        "연구검증상태": "REVIEW",
        "주요내용": "4D CTP 촬영 범위 후보 분석",
        "재실행필요": False,
    },
    {
        "단계": "27-89C",
        "수행상태": "예비검사완료",
        "연구검증상태": "REVIEW",
        "주요내용": "해부학적 정합 및 병변 보존 예비 검사",
        "재실행필요": False,
    },
    {
        "단계": "27-89C-1",
        "수행상태": "탐색완료",
        "연구검증상태": "자료제한기록",
        "주요내용": "원본 DWI 병변 및 변환 기록 탐색",
        "재실행필요": False,
    },
    {
        "단계": "27-89C-2",
        "수행상태": "정량검사완료",
        "연구검증상태": "부분시각검토",
        "주요내용": "정량 정합 및 대표 환자 시각 QC",
        "재실행필요": False,
    },
    {
        "단계": "27-89C-3",
        "수행상태": "종합검사완료",
        "연구검증상태": "조건부진행가능",
        "주요내용": "공간 품질 종합 및 후속 검증 정책",
        "재실행필요": False,
    },
    {
        "단계": "27-89D",
        "수행상태": 관류정책상태,
        "결과폴더": 관류정책경로,
        "연구검증상태": "조건부진행가능",
        "주요내용": "관류 유효값 처리 정책 검증",
        "재실행필요": False,
    },
]

CSV저장(
    단계관리,
    "15_기존검증단계_완료현황.csv"
)


# =============================================================================
# 23. 경고 유형별 집계
# =============================================================================

if not 경고DF.empty:

    경고요약DF = (
        경고DF.groupby(
            [
                "경고코드",
                "경고구분",
                "추적영상또는정답사용",
            ],
            dropna=False
        )
        .agg(
            환자수=("환자", "nunique"),
            경고건수=("환자", "size"),
        )
        .reset_index()
        .sort_values(
            "환자수",
            ascending=False
        )
    )

else:

    경고요약DF = pd.DataFrame(
        columns=[
            "경고코드",
            "경고구분",
            "추적영상또는정답사용",
            "환자수",
            "경고건수",
        ]
    )

CSV저장(
    경고요약DF,
    "16_공간품질경고_유형별요약.csv"
)


# =============================================================================
# 24. 최종 진행 조건 검증
# =============================================================================

진행조건 = [
    {
        "검증조건": "개발군71명유지",
        "충족": len(통합DF) == 71,
        "필수조건": True,
    },
    {
        "검증조건": "보관군18명분리",
        "충족": len(보관군) == 18
        and not bool(개발군 & 보관군),
        "필수조건": True,
    },
    {
        "검증조건": "개발군기본영상검사완료",
        "충족": bool(
            통합DF["기본영상검사성공"].all()
        ),
        "필수조건": True,
    },
    {
        "검증조건": "개발군영상격자검사완료",
        "충족": bool(
            통합DF["영상격자일치"].all()
        ),
        "필수조건": True,
    },
    {
        "검증조건": "정량정합검사완료",
        "충족": bool(
            통합DF["정합정량검사완료"].all()
        ),
        "필수조건": True,
    },
    {
        "검증조건": "기존Atlas결과재현",
        "충족": bool(
            Atlas재현성["재현성일치"].all()
        ),
        "필수조건": True,
    },
    {
        "검증조건": "대표환자9명QC기록",
        "충족": int(
            통합DF["AI보조시각QC수행"].sum()
        ) == 9,
        "필수조건": True,
    },
    {
        "검증조건": "환자자동제외없음",
        "충족": not bool(
            통합DF["환자자동제외"].any()
        ),
        "필수조건": True,
    },
    {
        "검증조건": "QC모델입력사용없음",
        "충족": not bool(
            통합DF["QC정보모델입력사용"].any()
        ),
        "필수조건": True,
    },
    {
        "검증조건": "전체해부학정합확정",
        "충족": False,
        "필수조건": False,
    },
    {
        "검증조건": "실제CTP촬영범위확정",
        "충족": False,
        "필수조건": False,
    },
    {
        "검증조건": "원본병변보존확정",
        "충족": False,
        "필수조건": False,
    },
    {
        "검증조건": "독립뇌마스크확정",
        "충족": False,
        "필수조건": False,
    },
    {
        "검증조건": "관류물리단위확정",
        "충족": False,
        "필수조건": False,
    },
]

진행가능 = all(
    r["충족"]
    for r in 진행조건
    if r["필수조건"]
)

for 행 in 진행조건:

    행["판정"] = (
        "PASS"
        if 행["충족"]
        else (
            "FAIL"
            if 행["필수조건"]
            else "REVIEW"
        )
    )

CSV저장(
    진행조건,
    "17_STEP27_89D_진행조건_검증.csv"
)

# 다음 단계 진입 가능 여부와
# 최종 모델 학습 가능 여부는 서로 다릅니다.

if 진행가능:

    다음단계판정 = "CONDITIONAL_GO_27_89D"

else:

    다음단계판정 = "HOLD"

최종학습승인 = False


# =============================================================================
# 25. 결과 재현성 및 입력자료 기록
# =============================================================================

CSV저장(
    pd.DataFrame(
        입력기록
    ).drop_duplicates(
        subset=["경로"]
    ),
    "18_입력자료_재현성기록.csv"
)

실험설정 = {
    "previous_result_directories": {
        k: str(v)
        for k, v
        in 이전폴더목록.items()
    },

    "ctp_pearson_review_threshold": (
        CTP상관검토기준
    ),

    "ctp_candidate_dice_review_threshold": (
        CTP후보Dice검토기준
    ),

    "reference_lesion_overlap_review_threshold_pct": (
        병변후보포함률검토기준_pct
    ),

    "thresholds_clinically_validated": False,

    "input_hash_scope": (
        "기존 CSV JSON 및 검토 PNG 파일"
    ),

    "original_nifti_reloaded": False,
    "original_nifti_hash_rechecked": False,

    "model_training": False,
    "image_registration_reexecuted": False,

    "team_model_integration": False,
}

JSON저장(
    실험설정,
    "19_실험설정.json"
)


# =============================================================================
# 26. 최종 종합 요약
# =============================================================================

기존우선검토완료수 = int(
    (
        통합DF["기존우선검토"]
        &
        통합DF["AI보조시각QC수행"]
    ).sum()
)

요약 = {
    "개발군수": len(개발군),
    "보관군수": len(보관군),
    "개발군보관군중복수": len(
        개발군 & 보관군
    ),

    "통합품질관리환자수": len(통합DF),

    "기본영상검사성공환자수": int(
        통합DF["기본영상검사성공"].sum()
    ),

    "영상격자일치환자수": int(
        통합DF["영상격자일치"].sum()
    ),

    "정량정합검사완료환자수": int(
        통합DF["정합정량검사완료"].sum()
    ),

    "영상공간정보검사수": len(공간정보),
    "정량정합비교수": len(정합지표),

    "공간이동검토환자수": int(
        (통합DF["이동의심비교쌍수"] > 0).sum()
    ),

    "좌우반전검토환자수": int(
        (통합DF["반전의심비교쌍수"] > 0).sum()
    ),

    "DWI기대방향일치환자수": int(
        (통합DF["DWI기대방향일치"] == True).sum()
    ),

    "ADC기대방향일치환자수": int(
        (통합DF["ADC기대방향일치"] == True).sum()
    ),

    "ADC기대방향불일치환자수": int(
        (통합DF["ADC기대방향일치"] == False).sum()
    ),

    "CTP낮은상관검토환자수": int(
        통합DF["CTP낮은상관검토"].sum()
    ),

    "CTP두프레임낮은상관환자수": int(
        통합DF["CTP두프레임낮은상관"].sum()
    ),

    "CTP두프레임음의상관환자수": int(
        통합DF["CTP두프레임음의상관"].sum()
    ),

    "CTP상관미확정환자수": int(
        통합DF["CTP상관미확정"].sum()
    ),

    "CTP후보Dice검토환자수": int(
        통합DF["CTP후보Dice검토"].sum()
    ),

    "병변후보포함률낮은환자수": int(
        통합DF["병변후보포함률낮음"].sum()
    ),

    "두후보병변포함률0환자수": int(
        통합DF["두후보병변포함률0"].sum()
    ),

    "정합관류Inf발견환자수": int(
        (통합DF["정합관류Inf수"] > 0).sum()
    ),

    "정합관류Inf전체수": int(
        통합DF["정합관류Inf수"].sum()
    ),

    "정합관류65504발견환자수": int(
        (통합DF["정합관류65504수"] > 0).sum()
    ),

    "정합관류65504전체수": int(
        통합DF["정합관류65504수"].sum()
    ),

    "H5변환읽기성공환자수": int(
        통합DF["H5변환읽기성공"].sum()
    ),

    "H5역변환가능환자수": int(
        통합DF["H5역변환가능"].sum()
    ),

    "Atlas재현성비교수": len(
        Atlas재현성
    ),

    "Atlas재현성불일치수": int(
        (~Atlas재현성["재현성일치"]).sum()
    ),

    "동맥Atlas환자평균병변포함률_pct": 숫자(
        통합DF[
            "동맥Atlas병변포함률_pct"
        ].mean()
    ),

    "Brainnetome환자평균병변포함률_pct": 숫자(
        통합DF[
            "Brainnetome병변포함률_pct"
        ].mean()
    ),

    "기존우선검토환자수": len(
        기존우선집합
    ),

    "종합우선검토환자수": len(
        우선검토DF
    ),

    "신규우선검토환자수": len(
        신규검토DF
    ),

    "집중검토환자수": int(
        (
            통합DF["검토우선순위"]
            == "HIGH_REVIEW"
        ).sum()
    ),

    "AI보조시각QC환자수": len(
        시각QC기록
    ),

    "AI보조시각QC이미지수": sum(
        r["QC이미지수"]
        for r in 시각QC결과
        if r["AI보조시각QC수행"]
    ),

    "기존우선검토중시각QC환자수": (
        기존우선검토완료수
    ),

    "우선검토중시각QC미완료환자수": len(
        미검토DF
    ),

    "전체시각QC미완료환자수": (
        len(개발군) - len(시각QC기록)
    ),

    "MRI배경이상관찰환자수": int(
        (
            통합DF["MRI배경이상관찰"]
            == True
        ).sum()
    ),

    "CTA범위제한의심관찰환자수": int(
        (
            통합DF["CTA범위제한의심"]
            == True
        ).sum()
    ),

    "실제해부학정합확정환자수": 0,
    "실제좌우정확성확정환자수": 0,
    "실제CTP촬영범위확정환자수": 0,
    "원본병변보존확정환자수": 0,

    "전문의검증완료환자수": 0,

    "개발코호트유지환자수": int(
        통합DF["개발코호트유지"].sum()
    ),

    "환자자동제외수": 0,

    "보관군영상사용": False,
    "보관군정답사용": False,

    "원본의료영상재분석": False,
    "의료영상자동수정": False,
    "모델학습": False,
    "팀원모델통합": False,

    "필수진행조건충족": 진행가능,
    "STEP27_89D진행가능": 진행가능,
    "STEP27_89D저장상태": 관류정책상태,
    "STEP27_89D결과폴더": 관류정책경로,
    "최종모델학습승인": 최종학습승인,

    "다음단계판정": 다음단계판정,

    "공간품질최종판정": "REVIEW",

    "종합판정": (
        "PASS_FOR_NEXT_VALIDATION"
        if 진행가능
        else "FAIL_HOLD"
    ),
}

JSON저장(
    요약,
    "20_최종검증요약.json"
)


# =============================================================================
# 27. 주요 결과 출력
# =============================================================================

print("\n" + "=" * 90)
print("공간 품질 요약")
print("=" * 90)

print(
    통합DF[
        [
            "환자",
            "검토우선순위",
            "경고수",
            "CTP낮은상관검토",
            "정합관류Inf수",
            "AI보조시각QC수행",
            "최종공간품질판정",
        ]
    ].to_string(index=False)
)

print("\n" + "=" * 90)
print("품질 경고 요약")
print("=" * 90)

print(
    경고요약DF.to_string(
        index=False
    )
)

print("\n" + "=" * 90)
print("추가 우선 검토 환자")
print("=" * 90)

if not 신규검토DF.empty:

    print(
        신규검토DF[
            [
                "환자",
                "검토우선순위",
                "경고목록",
            ]
        ].to_string(index=False)
    )

else:

    print("신규 검토 환자 없음")

print("\n" + "=" * 90)
print("관류값 품질 요약")
print("=" * 90)

print(
    pd.DataFrame(
        관류품질요약
    ).to_string(index=False)
)

print("\n" + "=" * 90)
print("Atlas 병변 포함률 요약")
print("=" * 90)

print(
    pd.DataFrame(
        Atlas범위요약
    ).round(6).to_string(index=False)
)

print("\n" + "=" * 90)
print("27-89D 검증 진행 조건")
print("=" * 90)

print(
    pd.DataFrame(
        진행조건
    ).to_string(index=False)
)

print("\n" + "=" * 90)
print("27-89C-3 최종 결과")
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
    "\n주의 1: 기존 검사 결과를 종합했으며 "
    "원본 의료영상 전체를 재검사하지 않았습니다."
)

print(
    "주의 2: 대표 환자 9명의 관찰 기록은 "
    "첨부 코드에 기록된 AI 보조 예비 시각 검토이며 "
    "전문의 검증을 의미하지 않습니다."
)

print(
    "주의 3: 검사 경고가 없는 환자도 "
    "정상 정합을 최종 확정하지 않습니다."
)

print(
    "주의 4: CTP 후보 마스크는 "
    "실제 촬영 범위로 확정하지 않습니다."
)

print(
    "주의 5: QC 전용 파일은 "
    "모델 입력 특징과 결합하지 않습니다."
)

print(
    "주의 6: 환자 자동 제외, 영상 수정, "
    "팀원 모델 통합을 수행하지 않았습니다."
)

print(
    "주의 7: 다음 단계 진행 가능 판정은 "
    "관류 유효값 검증에 대한 승인이며 "
    "최종 모델 학습 승인이 아닙니다."
)

if not 진행가능:

    raise RuntimeError(
        "필수 진행 조건 미충족. "
        "27-89D 진행 전 결과 확인 필요."
    )

