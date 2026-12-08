from pathlib import Path
from datetime import datetime

import ast
import csv
import json
import hashlib
import subprocess
import shutil
import difflib
import os
import re


# =============================================================================
# 27-90B-1-B. HD-CTBET 개발군 전체 실행
# =============================================================================

작업폴더 = Path(
    r"C:\Users\konyang\Documents\ChatGPT\3-2 융합설계 (Brain)"
)

기준폴더 = Path(
    r"D:\Brain(Dataset)\Brain\ISLES24_outputs_v7"
    r"\atlas_batch\20261105_231601"
)

파이썬 = (
    작업폴더
    / ".venv_brain_27_43"
    / "Scripts"
    / "python.exe"
)

모델파이썬 = (
    작업폴더
    / ".venv_brain_27_90B_hdctbet"
    / "Scripts"
    / "python.exe"
)

PILOT폴더 = 기준폴더 / (
    "27_90B_brain_domain_reconstruction_pilot_"
    "20261201_002721_112957"
)

검증폴더 = 기준폴더 / (
    "27_90B_3_cpu_gpu_equivalence_audit_"
    "20261201_031530_634930"
)

원본코드 = (
    작업폴더
    / "brain_27_90B_hdctbet_pilot_adapted.py"
)

기대원본코드SHA256 = (
    "aa63bd3856342beed8154f78bd0f2cd877"
    "ae5eede09ff32d4d973b08fd9ba801"
)

기대커밋 = (
    "78da973bb23a1264eec00183fb9c455dd219a677"
)

분할폴더 = (
    기준폴더
    / "27_25_exploratory_baseline_20261115_042915_671523"
)

분할파일 = (
    분할폴더 / "27_25_patient_split.csv"
)

폴드파일 = (
    분할폴더 / "27_25_development_folds.csv"
)

QC파일 = (
    PILOT폴더 / "09_수동QC기록표.csv"
)

PILOT요약파일 = (
    PILOT폴더 / "13_최종검증요약.json"
)

가중치기록파일 = (
    PILOT폴더
    / "14_모델가중치_후보재현성기록.csv"
)

검증요약파일 = (
    검증폴더 / "15_최종검증요약.json"
)

실험시각 = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

실행기록폴더 = (
    기준폴더
    / f"27_90B_1_full_execution_{실험시각}"
)

실행기록폴더.mkdir(
    parents=True,
    exist_ok=False
)

# 현재 파일럿 QC 파일과 해시가 일치하는 연구자 승인 기록입니다.
승인폴더직접지정 = 기준폴더 / "27_90B_1_QC_approval_20261201_152557_962206"

전체실행승인 = True

# 기존 PILOT 환경과 동일한 CPU 추론 사용
기대추론장치 = "cpu"

대상PILOT = {
    "sub-stroke0001",
    "sub-stroke0005",
    "sub-stroke0037",
    "sub-stroke0079",
    "sub-stroke0094",
    "sub-stroke0097",
    "sub-stroke0113"
}


# =============================================================================
# 1. 공통 함수
# =============================================================================

def 필수조건(조건, 메시지):

    if not 조건:
        raise RuntimeError(메시지)


def 파일해시(경로):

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
        encoding="utf-8-sig"
    ) as f:

        return json.load(f)


def JSON저장(경로, 자료):

    with Path(경로).open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            자료,
            f,
            ensure_ascii=False,
            indent=2
        )


def CSV읽기(경로):

    with Path(경로).open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        return list(csv.DictReader(f))


def CSV저장(경로, 자료, 컬럼=None):

    if 컬럼 is None:

        필수조건(
            bool(자료),
            f"CSV 자료 없음: {경로}"
        )

        컬럼 = list(자료[0].keys())

    with Path(경로).open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=컬럼
        )

        writer.writeheader()
        writer.writerows(자료)


print("=" * 85)
print("27-90B-1-B. HD-CTBET 개발군 전체 실행")
print("=" * 85)

print("실행 기록 폴더:", 실행기록폴더)


# =============================================================================
# 2. 기존 실행 환경 및 파일 검증
# =============================================================================

print("\n[1] 기존 실행 환경 검증")

필수경로 = [
    파이썬,
    모델파이썬,
    원본코드,
    분할파일,
    폴드파일,
    QC파일,
    PILOT요약파일,
    가중치기록파일,
    검증요약파일
]

for 경로 in 필수경로:

    필수조건(
        경로.is_file(),
        f"필수 파일 없음: {경로}"
    )

    print("PASS:", 경로.name)

원본코드해시 = 파일해시(원본코드)

필수조건(
    원본코드해시 == 기대원본코드SHA256,
    "실제 성공한 PILOT 코드와 SHA256이 다릅니다. "
    "기존 코드를 임의 변경하지 마세요."
)

print("PILOT 원본 코드 SHA256: PASS")


# =============================================================================
# 3. 환자 분할 및 Fold 검증
# =============================================================================

print("\n[2] 환자 분할 및 Fold 검증")

분할자료 = CSV읽기(분할파일)
폴드자료 = CSV읽기(폴드파일)

환자목록 = [
    row["subject"]
    for row in 분할자료
]

필수조건(
    len(환자목록) == 89
    and len(set(환자목록)) == 89,
    "환자 분할 중복 또는 전체 환자 수 불일치"
)

개발군 = {
    row["subject"]
    for row in 분할자료
    if row["split"] == "개발자료"
}

보관군 = {
    row["subject"]
    for row in 분할자료
    if row["split"] == "보관평가자료"
}

필수조건(
    len(개발군) == 71,
    "개발군 수 불일치"
)

필수조건(
    len(보관군) == 18,
    "보관군 수 불일치"
)

필수조건(
    not 개발군.intersection(보관군),
    "개발군과 보관군 중복"
)

필수조건(
    대상PILOT.issubset(개발군),
    "PILOT 환자 구성 불일치"
)

폴드매핑 = {
    row["subject"]: int(row["validation_fold"])
    for row in 폴드자료
}

필수조건(
    len(폴드자료) == 71
    and len(폴드매핑) == 71
    and set(폴드매핑) == 개발군,
    "개발군 Fold 구성 불일치"
)

필수조건(
    set(폴드매핑.values())
    == {1, 2, 3, 4, 5},
    "Fold 번호 불일치"
)

for fold in range(1, 6):

    검증수 = sum(
        v == fold
        for v in 폴드매핑.values()
    )

    print(
        f"Fold {fold}: "
        f"Train {71 - 검증수}, "
        f"Validation {검증수}"
    )

CSV저장(
    실행기록폴더 / "01_전체실행_허용환자목록.csv",
    [
        {
            "subject": 환자,
            "split": "개발자료",
            "validation_fold": 폴드매핑[환자]
        }

        for 환자 in sorted(개발군)
    ]
)

print("개발군 71명 / 보관군 18명: PASS")


# =============================================================================
# 4. 27-90B-3 기술적 검증 결과 확인
# =============================================================================

print("\n[3] STEP 27-90B-3 기술적 검증 확인")

검증요약 = JSON읽기(검증요약파일)

for 항목 in [
    "합성마스크검증통과",
    "CPU_GPU동등성검증",
    "기존27_90B_2결과재현",
    "가중치SHA256재검증",
    "기존자료변경없음",
    "기술적필수조건충족"
]:

    필수조건(
        검증요약.get(항목) is True,
        f"기존 기술적 검증 미통과: {항목}"
    )

필수조건(
    검증요약.get("실제환자PASS수") == 7
    and 검증요약.get("처리오류수") == 0,
    "27-90B-3 환자별 검증 불일치"
)

필수조건(
    검증요약.get("보관군영상접근기록수") == 0
    and 검증요약.get("금지영상접근기록수") == 0,
    "기존 영상 접근 기록 이상"
)

필수조건(
    Path(
        검증요약["사용한PILOT폴더"]
    ).resolve() == PILOT폴더.resolve(),
    "기존 PILOT 계보 불일치"
)

print("27-90B-3 기술적 검증: PASS")


# =============================================================================
# 5. 실제 연구자 QC 승인 확인
# =============================================================================

print("\n[4] PILOT QC 승인 기록 확인")

if 승인폴더직접지정:

    승인후보폴더 = [
        Path(승인폴더직접지정)
    ]

else:

    승인후보폴더 = sorted(
        기준폴더.glob(
            "27_90B_1_QC_approval_*"
        )
    )

유효승인기록 = []

for 폴더 in 승인후보폴더:

    p = 폴더 / "05_QC_승인요약.json"

    if not p.is_file():
        continue

    자료 = JSON읽기(p)

    if (
        자료.get("STEP") == "27-90B-1-A"
        and 자료.get("연구자명시적승인") is True
        and 자료.get("전체후보생성승인") is True
        and 자료.get("승인환자수") == 7

        and 자료.get("승인범위")
        == "DEVELOPMENT_CANDIDATE_GENERATION_ONLY"

        and 자료.get("최종학습마스크승인") is False

        and 자료.get("잔여품질경고유지") is True

        and 자료.get("승인QC_SHA256")
        == 파일해시(QC파일)

        and 자료.get("27_90B_3요약_SHA256")
        == 파일해시(검증요약파일)

        and 자료.get("분할파일_SHA256")
        == 파일해시(분할파일)

        and Path(
            자료["PILOT폴더"]
        ).resolve() == PILOT폴더.resolve()

        and Path(
            자료["QC파일"]
        ).resolve() == QC파일.resolve()
    ):

        유효승인기록.append(
            (p, 자료)
        )

필수조건(
    len(유효승인기록) == 1,
    "현재 QC 파일과 일치하는 승인 기록을 "
    "하나로 확정할 수 없습니다."
)

승인요약경로, 승인요약 = 유효승인기록[0]

QC자료 = CSV읽기(QC파일)

필수조건(
    len(QC자료) == 7
    and {
        row["환자"]
        for row in QC자료
    } == 대상PILOT,
    "PILOT QC 환자 구성 불일치"
)

for row in QC자료:

    필수조건(
        row["신규후보최종판정"] == "PASS",
        f"QC 미승인: {row['환자']}"
    )

    필수조건(
        bool(row["검토자"].strip())
        and bool(row["검토근거"].strip()),
        f"QC 근거 누락: {row['환자']}"
    )

    필수조건(
        row["검토자"] == 승인요약["검토자"],
        "QC 검토자와 승인 기록 불일치"
    )

    필수조건(
        row["승인범위"]
        == "DEVELOPMENT_CANDIDATE_GENERATION_ONLY",
        "QC 승인 범위 불일치"
    )

    필수조건(
        row["최종학습마스크승인"] == "False",
        "최종 학습 마스크 승인 상태 오류"
    )

shutil.copy2(
    승인요약경로,
    실행기록폴더 / "02_QC_승인요약.json"
)

shutil.copy2(
    QC파일,
    실행기록폴더 / "03_PILOT_QC_승인기록.csv"
)

print("PILOT 승인 환자: 7/7명")
print("연구자:", 승인요약["검토자"])
print("전체 후보 생성 승인: PASS")


# =============================================================================
# 6. 모델 환경 동일성 검증
# =============================================================================

print("\n[5] 기존 HD-CTBET 모델 환경 검증")

기존환경파일 = (
    PILOT폴더 / "02_model_environment_freeze.txt"
)

기존설치파일 = (
    PILOT폴더 / "03_model_install_provenance.txt"
)

for p in [기존환경파일, 기존설치파일]:

    필수조건(
        p.is_file(),
        f"PILOT 환경 기록 없음: {p}"
    )

기존환경 = 기존환경파일.read_text(
    encoding="utf-8"
)

현재환경 = subprocess.run(
    [
        str(모델파이썬),
        "-m",
        "pip",
        "freeze"
    ],
    capture_output=True,
    text=True,
    encoding="utf-8",
    errors="strict",
    check=True
).stdout

필수조건(
    기존환경 == 현재환경,
    "PILOT과 현재 HD-CTBET 환경이 다릅니다."
)

환경확인코드 = r'''
import importlib.metadata as md
import json

packages = [
    "HD_CTBET",
    "torch",
    "numpy",
    "nibabel",
    "SimpleITK",
    "nnunet"
]

dist = md.distribution("HD_CTBET")
direct = dist.read_text("direct_url.json")

print(json.dumps({
    "packages": {
        p: md.version(p)
        for p in packages
    },
    "direct_url": json.loads(direct) if direct else None
}))
'''

환경확인 = subprocess.run(
    [
        str(모델파이썬),
        "-X", "utf8",
        "-c", 환경확인코드
    ],
    capture_output=True,
    text=True,
    encoding="utf-8",
    check=True
)

환경정보 = json.loads(
    환경확인.stdout
)

현재커밋 = (
    환경정보["direct_url"]["vcs_info"]["commit_id"]
)

필수조건(
    현재커밋 == 기대커밋,
    "HD-CTBET Git Commit 불일치"
)

기대버전 = {
    "HD_CTBET": "1.1",
    "torch": "2.11.0+cpu",
    "numpy": "1.26.4",
    "nibabel": "5.4.2",
    "SimpleITK": "2.5.8",
    "nnunet": "1.7.1"
}

for 패키지, 버전 in 기대버전.items():

    필수조건(
        환경정보["packages"].get(패키지) == 버전,
        f"패키지 버전 불일치: {패키지}"
    )

    print("PASS:", 패키지, 버전)

JSON저장(
    실행기록폴더 / "04_현재모델환경.json",
    환경정보
)

(
    실행기록폴더 / "05_model_environment_freeze.txt"
).write_text(
    현재환경,
    encoding="utf-8"
)

print("PILOT 모델 환경 동일: PASS")
print("추론 장치: CPU 유지")


# =============================================================================
# 7. 실제 가중치 파일 재검증
# =============================================================================

print("\n[6] 모델 가중치 SHA256 검증")

기존가중치자료 = CSV읽기(가중치기록파일)

가중치검증 = []

기대가중치이름 = {
    "CT_0.model",
    "CT_0.model.pkl"
}

for row in 기존가중치자료:

    값목록 = [
        str(value).strip()
        for value in row.values()
        if value is not None
    ]

    이름후보 = {
        Path(value).name

        for value in 값목록

        if Path(value).name in 기대가중치이름
    }

    if len(이름후보) != 1:
        continue

    이름 = next(iter(이름후보))

    경로후보 = set()

    for value in 값목록:

        try:

            p = Path(value)

            if (
                p.is_absolute()
                and p.name == 이름
                and p.is_file()
            ):

                경로후보.add(
                    p.resolve()
                )

        except (OSError, ValueError):

            continue

    해시후보 = {
        value.lower()

        for value in 값목록

        if re.fullmatch(
            r"[0-9a-fA-F]{64}",
            value
        )
    }

    필수조건(
        len(경로후보) == 1
        and len(해시후보) == 1,
        f"가중치 경로 또는 해시 불확정: {이름}"
    )

    경로 = next(iter(경로후보))
    기대해시 = next(iter(해시후보))

    실제해시 = 파일해시(경로)

    필수조건(
        실제해시 == 기대해시,
        f"가중치 파일 변경 발견: {이름}"
    )

    가중치검증.append({
        "파일명": 이름,
        "경로": str(경로),
        "기대SHA256": 기대해시,
        "실제SHA256": 실제해시,
        "일치": True
    })

    print("PASS:", 이름)

필수조건(
    len(가중치검증) == 2
    and {
        row["파일명"]
        for row in 가중치검증
    } == 기대가중치이름,
    "실제 사용 가중치 2개 확인 실패"
)

CSV저장(
    실행기록폴더 / "06_모델가중치_SHA256검증.csv",
    가중치검증
)


# =============================================================================
# 8. 기존 PILOT 코드를 FULL 모드로 안전하게 변환
# =============================================================================

print("\n[7] FULL 실행 코드 생성")

원본소스 = 원본코드.read_text(
    encoding="utf-8-sig"
)

필수조건(
    "27-90B-v1-환경맞춤-r2" in 원본소스,
    "성공한 PILOT 코드 버전 불일치"
)

트리 = ast.parse(원본소스)

# 변경이 허용된 최상위 설정만 수정한다.
# 추론 함수, 마스크 계산, 입력 데이터 처리 함수는 수정하지 않는다.

변경설정 = {

    "실행모드": (
        "PILOT",
        "FULL"
    ),

    "전체실행승인": (
        False,
        True
    ),

    "승인된PILOT폴더": (
        "",
        str(PILOT폴더)
    ),

    "신규환경설치허용": (
        True,
        False
    )
}

편집목록 = []

원본바이트 = 원본소스.encode("utf-8")

줄목록 = 원본바이트.splitlines(
    keepends=True
)


def 바이트위치(줄, 열):

    return (
        sum(
            len(s)
            for s in 줄목록[:줄 - 1]
        )
        + 열
    )


for 변수명, (기존값, 신규값) in 변경설정.items():

    후보 = []

    for node in 트리.body:

        if isinstance(node, ast.Assign):

            if (
                len(node.targets) == 1
                and isinstance(
                    node.targets[0],
                    ast.Name
                )
                and node.targets[0].id == 변수명
            ):

                후보.append(node.value)

        elif isinstance(node, ast.AnnAssign):

            if (
                isinstance(
                    node.target,
                    ast.Name
                )
                and node.target.id == 변수명
            ):

                후보.append(node.value)

    필수조건(
        len(후보) == 1,
        f"설정 변수 확정 실패: {변수명}"
    )

    node = 후보[0]

    실제기존값 = ast.literal_eval(node)

    필수조건(
        실제기존값 == 기존값,
        f"원본 설정값 불일치: {변수명}"
    )

    시작 = 바이트위치(
        node.lineno,
        node.col_offset
    )

    종료 = 바이트위치(
        node.end_lineno,
        node.end_col_offset
    )

    편집목록.append(
        (
            시작,
            종료,
            repr(신규값).encode("utf-8")
        )
    )

    print(
        f"변경: {변수명} | "
        f"{기존값!r} -> {신규값!r}"
    )

# 뒤쪽부터 변경하여 AST 위치 변화 방지
신규바이트 = 원본바이트

for 시작, 종료, 값 in sorted(
    편집목록,
    key=lambda x: x[0],
    reverse=True
):

    신규바이트 = (
        신규바이트[:시작]
        + 값
        + 신규바이트[종료:]
    )

FULL소스 = 신규바이트.decode(
    "utf-8"
)

기존출력접두어 = (
    "27_90B_brain_domain_reconstruction_"
)

신규출력접두어 = (
    "27_90B_1_brain_domain_reconstruction_"
)

# 승인된 입력 경로와 접두어가 같아도 출력 폴더 선언 한 곳만 변경합니다.
출력폴더노드 = [
    node for node in ast.parse(FULL소스).body
    if isinstance(node, ast.Assign)
    and any(isinstance(target, ast.Name) and target.id == "저장폴더" for target in node.targets)
]
필수조건(len(출력폴더노드) == 1, "FULL 결과 폴더 설정을 찾을 수 없습니다.")
출력폴더선언 = ast.get_source_segment(FULL소스, 출력폴더노드[0])
필수조건(
    bool(출력폴더선언)
    and 출력폴더선언.count(기존출력접두어) == 1
    and FULL소스.count(출력폴더선언) == 1,
    "FULL 결과 폴더의 접두어가 예상과 다릅니다."
)
FULL소스 = FULL소스.replace(
    출력폴더선언,
    출력폴더선언.replace(기존출력접두어, 신규출력접두어, 1),
    1
)

# 신규 실행 코드의 설정 재검증
신규트리 = ast.parse(FULL소스)

최상위설정 = {}

for node in 신규트리.body:

    if (
        isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
    ):

        try:

            최상위설정[
                node.targets[0].id
            ] = ast.literal_eval(node.value)

        except (ValueError, TypeError):

            continue

for 변수명, (_, 신규값) in 변경설정.items():

    필수조건(
        최상위설정.get(변수명) == 신규값,
        f"FULL 설정 검증 실패: {변수명}"
    )

필수조건(
    최상위설정.get("추론장치") == 기대추론장치,
    "기존 PILOT과 추론 장치 불일치"
)

# 원본 함수와 FULL 함수의 AST 비교
def 함수목록(tree):

    return {

        node.name: ast.dump(
            node,
            include_attributes=False
        )

        for node in tree.body

        if isinstance(
            node,
            (ast.FunctionDef, ast.AsyncFunctionDef)
        )
    }

필수조건(
    함수목록(트리) == 함수목록(신규트리),
    "기존 알고리즘 함수 변경 발견"
)

compile(
    FULL소스,
    "<STEP27-90B-1>",
    "exec"
)

실행코드 = (
    실행기록폴더
    / f"27_90B_1_{실험시각}.py"
)

실행코드.write_text(
    FULL소스,
    encoding="utf-8"
)

신규코드해시 = 파일해시(실행코드)

shutil.copy2(
    원본코드,
    실행기록폴더 / "07_PILOT_source_original.py"
)

변경내역 = "".join(
    difflib.unified_diff(
        원본소스.splitlines(keepends=True),
        FULL소스.splitlines(keepends=True),
        fromfile="PILOT",
        tofile="FULL"
    )
)

(
    실행기록폴더 / "08_PILOT_FULL_코드변경내역.diff"
).write_text(
    변경내역,
    encoding="utf-8"
)

print("\n변경 내역:")
print(변경내역)

print("기존 함수 AST 동일: PASS")
print("Python 구문 검사: PASS")
print("FULL 코드 SHA256:", 신규코드해시)


# =============================================================================
# 9. 실행 전 원본 자료 보존 기록
# =============================================================================

print("\n[8] 실행 전 보호 대상 자료 SHA256 기록")

보호대상 = [
    원본코드,
    분할파일,
    폴드파일,
    QC파일,
    PILOT요약파일,
    가중치기록파일,
    검증요약파일,
    승인요약경로,
    기존환경파일,
    기존설치파일
]

보호대상.extend(
    Path(row["경로"])
    for row in 가중치검증
)

# PILOT 결과의 실제 신규 마스크 파일도 보호한다.
PILOT마스크기록 = (
    PILOT폴더 / "10_신규마스크_저장경로.csv"
)

필수조건(
    PILOT마스크기록.is_file(),
    "PILOT 마스크 기록 없음"
)

PILOT마스크자료 = CSV읽기(
    PILOT마스크기록
)

필수조건(
    len(PILOT마스크자료) == 7
    and {
        row["환자"]
        for row in PILOT마스크자료
    } == 대상PILOT,
    "PILOT 마스크 환자 구성 오류"
)

보호대상.append(
    PILOT마스크기록
)

for row in PILOT마스크자료:

    p = Path(row["신규마스크경로"])

    필수조건(
        p.is_file(),
        f"PILOT 마스크 없음: {p}"
    )

    필수조건(
        PILOT폴더.resolve() in p.resolve().parents,
        "PILOT 마스크 경로 오류"
    )

    필수조건(
        파일해시(p)
        == row["신규마스크SHA256"].lower(),
        f"PILOT 마스크 해시 불일치: {row['환자']}"
    )

    보호대상.append(p)

실행전해시 = {
    str(p): 파일해시(p)
    for p in 보호대상
}

JSON저장(
    실행기록폴더 / "09_실행전_보호자료_SHA256.json",
    실행전해시
)

실행설정 = {

    "STEP": "27-90B-1-B",

    "실행모드": "FULL",

    "개발군수": 71,

    "보관군수": 18,

    "기존PILOT승인수": 7,

    "전체후보생성승인": True,

    "최종학습마스크승인": False,

    "실제뇌분할정확도확정": False,

    "기존알고리즘함수변경": False,

    "신규환경설치허용": False,

    "추론장치": 기대추론장치,

    "가중치SHA256일치": True,

    "기존환경동일": True,

    "모델GitCommit": 현재커밋,

    "PILOT폴더": str(PILOT폴더),

    "QC승인요약": str(승인요약경로),

    "원본코드": str(원본코드),

    "원본코드SHA256": 원본코드해시,

    "FULL실행코드": str(실행코드),

    "FULL실행코드SHA256": 신규코드해시,

    "보관군접근허용": False,

    "DWI병변정답사용허용": False,

    "팀원모델통합": False,

    "전체실행승인": 전체실행승인
}

JSON저장(
    실행기록폴더 / "10_전체실행설정.json",
    실행설정
)


# =============================================================================
# 10. FULL 실행 직전 확인
# =============================================================================

print("\n" + "=" * 85)
print("27-90B-1-B. 전체 실행 전 확인")
print("=" * 85)

print("개발군 71명: PASS")
print("보관군 18명 분리: PASS")
print("PILOT 7명 QC 승인: PASS")
print("27-90B-3 기술적 검증: PASS")
print("기존 모델 환경: PASS")
print("기존 모델 가중치: PASS")
print("기존 추론 함수 보존: PASS")
print("추론 장치: CPU")
print("최종 학습 마스크 승인: 미완료")

필수조건(
    전체실행승인,
    "전체 실행 승인 설정이 False입니다."
)

for 경로, 기대해시 in 실행전해시.items():

    필수조건(
        파일해시(Path(경로)) == 기대해시,
        f"실행 전 자료 변경 발견: {경로}"
    )

필수조건(
    파일해시(실행코드) == 신규코드해시,
    "FULL 실행 코드 변경 발견"
)


# =============================================================================
# 11. 개발군 71명 전체 실행
# =============================================================================

print("\n" + "=" * 85)
print("27-90B-1-B. 개발군 전체 실행 시작")
print("=" * 85)

기존FULL폴더 = {
    p.resolve()

    for p in 기준폴더.glob(
        신규출력접두어 + "full_*"
    )

    if p.is_dir()
}

로그파일 = (
    실행기록폴더 / "11_FULL_execution.log"
)

시작시간 = datetime.now()

환경변수 = os.environ.copy()

환경변수["PYTHONUTF8"] = "1"
환경변수["PYTHONIOENCODING"] = "utf-8"
환경변수["MPLBACKEND"] = "Agg"

실행명령 = [
    str(파이썬),
    "-X", "utf8",
    "-u",
    str(실행코드)
]

프로세스 = subprocess.Popen(
    실행명령,
    cwd=str(작업폴더),
    env=환경변수,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    encoding="utf-8",
    errors="replace",
    bufsize=1
)

try:

    with 로그파일.open(
        "w",
        encoding="utf-8"
    ) as 로그:

        for 줄 in 프로세스.stdout:

            print(
                줄,
                end="",
                flush=True
            )

            로그.write(줄)
            로그.flush()

    종료코드 = 프로세스.wait()

except KeyboardInterrupt:

    프로세스.terminate()

    try:

        프로세스.wait(
            timeout=30
        )

    except subprocess.TimeoutExpired:

        프로세스.kill()
        프로세스.wait()

    print("\n사용자에 의해 실행이 중단됨")

    raise

finally:

    if 프로세스.stdout:
        프로세스.stdout.close()

종료시간 = datetime.now()

실행시간 = (
    종료시간 - 시작시간
).total_seconds()


# =============================================================================
# 12. FULL 결과 폴더 확인
# =============================================================================

print("\n[9] FULL 결과 폴더 확인")

현재FULL폴더 = {
    p.resolve()

    for p in 기준폴더.glob(
        신규출력접두어 + "full_*"
    )

    if p.is_dir()
}

신규FULL폴더 = sorted(
    현재FULL폴더 - 기존FULL폴더
)

# 실행 실패의 경우에도 상태를 기록한다.
if 종료코드 != 0 or len(신규FULL폴더) != 1:

    JSON저장(
        실행기록폴더 / "15_최종검증요약.json",
        {
            "STEP": "27-90B-1-B",
            "실행종료코드": 종료코드,
            "신규결과폴더": [
                str(p)
                for p in 신규FULL폴더
            ],
            "전체실행성공": False,
            "최종학습마스크승인": False,
            "STEP27_90C실행승인": False,
            "로그파일": str(로그파일),
            "종합판정": "FAIL_EXECUTION_REVIEW_REQUIRED"
        }
    )

    raise RuntimeError(
        f"FULL 실행 확인 실패. 종료 코드 {종료코드}, 생성한 결과 폴더 {len(신규FULL폴더)}개. "
        f"로그 파일 {로그파일}"
    )

FULL폴더 = 신규FULL폴더[0]

FULL요약파일 = (
    FULL폴더 / "13_최종검증요약.json"
)

필수조건(
    FULL요약파일.is_file(),
    "FULL 최종검증요약 파일 없음"
)

FULL요약 = JSON읽기(FULL요약파일)

print("FULL 결과 폴더:", FULL폴더)

shutil.copy2(
    FULL요약파일,
    실행기록폴더 / "12_FULL_원본검증요약.json"
)


# =============================================================================
# 13. 전체 환자 및 생성 결과 검증
# =============================================================================

print("\n[10] 전체 실행 필수 조건 검증")

기대결과 = {

    "실행모드": "FULL",

    "개발군수": 71,

    "보관군수": 18,

    "실행대상환자수": 71,

    "검사성공환자수": 71,

    "검사오류환자수": 0,

    "생성마스크수": 71,

    "QC이미지수": 213,

    "실제사용가중치확정": True,

    "보관군영상접근수": 0,

    "허용외환자접근수": 0,

    "최종병변정답사용": False,

    "DWI영상사용": False,

    "ADC영상사용": False,

    "관류지도모델입력사용": False,

    "Atlas모델입력사용": False,

    "입력자료변경수": 0,

    "환자자동제외수": 0,

    "신규모델학습": False,

    "팀원모델통합": False,

    "기술적조건충족": True
}

조건검증 = []

for 항목, 기대값 in 기대결과.items():

    실제값 = FULL요약.get(항목)

    통과 = (
        항목 in FULL요약
        and type(실제값) is type(기대값)
        and 실제값 == 기대값
    )

    조건검증.append({
        "검증항목": 항목,
        "기대값": 기대값,
        "실제값": 실제값,
        "통과": 통과
    })

    print(
        f"[{'PASS' if 통과 else 'FAIL'}] "
        f"{항목}: {실제값}"
    )

# 요약에 기록된 환자 수뿐 아니라 실제 마스크 목록 확인
FULL마스크기록 = (
    FULL폴더 / "10_신규마스크_저장경로.csv"
)

마스크검증성공 = False
마스크검증자료 = []

if FULL마스크기록.is_file():

    마스크자료 = CSV읽기(
        FULL마스크기록
    )

    마스크환자 = [
        row["환자"]
        for row in 마스크자료
    ]

    환자구성정상 = (
        len(마스크환자) == 71
        and len(set(마스크환자)) == 71
        and set(마스크환자) == 개발군
    )

    # 환자 구성이 일치하지 않으면
    # 해당 영상 파일은 열지 않는다.
    if 환자구성정상:

        for row in 마스크자료:

            환자 = row["환자"]

            p = Path(
                row["신규마스크경로"]
            ).resolve()

            환자ID = set(
                re.findall(
                    r"sub-stroke\d+",
                    str(p).lower()
                )
            )

            경로정상 = (
                FULL폴더.resolve() in p.parents
                and 환자ID == {환자.lower()}
            )

            해시일치 = False

            if 경로정상 and p.is_file():

                해시일치 = (
                    파일해시(p)
                    == row["신규마스크SHA256"].lower()
                )

            마스크검증자료.append({
                "환자": 환자,
                "경로": str(p),
                "경로정상": 경로정상,
                "SHA256일치": 해시일치
            })

        마스크검증성공 = (
            len(마스크검증자료) == 71
            and all(
                row["경로정상"]
                and row["SHA256일치"]

                for row in 마스크검증자료
            )
        )

CSV저장(
    실행기록폴더 / "13_FULL마스크_SHA256검증.csv",
    마스크검증자료,
    컬럼=[
        "환자",
        "경로",
        "경로정상",
        "SHA256일치"
    ]
)

조건검증.append({
    "검증항목": "실제FULL마스크71명검증",
    "기대값": True,
    "실제값": 마스크검증성공,
    "통과": 마스크검증성공
})

CSV저장(
    실행기록폴더 / "14_FULL_필수조건검증.csv",
    조건검증
)


# =============================================================================
# 14. 기존 자료 및 모델 가중치 보존 확인
# =============================================================================

print("\n[11] 기존 자료 보존 여부 검증")

보존검증 = []

for 경로, 기존해시 in 실행전해시.items():

    p = Path(경로)

    현재해시 = (
        파일해시(p)
        if p.is_file()
        else None
    )

    보존검증.append({
        "경로": 경로,
        "실행전SHA256": 기존해시,
        "실행후SHA256": 현재해시,
        "변경없음": (
            기존해시 == 현재해시
        )
    })

CSV저장(
    실행기록폴더 / "16_기존자료_보존검증.csv",
    보존검증
)

기존자료보존 = all(
    row["변경없음"]
    for row in 보존검증
)

기술적조건충족 = (
    종료코드 == 0

    and all(
        row["통과"]
        for row in 조건검증
    )

    and 기존자료보존
)

print(
    "기존 자료 보존:",
    기존자료보존
)


# =============================================================================
# 15. 최종 결과 요약
# =============================================================================

최종요약 = {

    "STEP": "27-90B-1-B",

    "실행모드": "FULL",

    "모델": "HD-CTBET",

    "추론장치": 기대추론장치,

    "개발군수": 71,

    "보관군수": 18,

    "PILOT연구용QC승인수": 7,

    "실행대상환자수":
        FULL요약.get("실행대상환자수"),

    "검사성공환자수":
        FULL요약.get("검사성공환자수"),

    "검사오류환자수":
        FULL요약.get("검사오류환자수"),

    "생성마스크수":
        FULL요약.get("생성마스크수"),

    "QC이미지수":
        FULL요약.get("QC이미지수"),

    "기존평균동맥Atlas포함률_pct":
        FULL요약.get(
            "기존평균동맥Atlas포함률_pct"
        ),

    "신규평균동맥Atlas포함률_pct":
        FULL요약.get(
            "신규평균동맥Atlas포함률_pct"
        ),

    "평균Atlas포함률변화_pctp":
        FULL요약.get(
            "평균Atlas포함률변화_pctp"
        ),

    "신규Atlas포함률증가환자수":
        FULL요약.get(
            "신규Atlas포함률증가환자수"
        ),

    "신규내부빈단면발생환자수":
        FULL요약.get(
            "신규내부빈단면발생환자수"
        ),

    "품질경고환자수":
        FULL요약.get("품질경고환자수"),

    "실제FULL마스크71명검증":
        마스크검증성공,

    "기존자료보존":
        기존자료보존,

    "모델가중치SHA256검증":
        True,

    "기존환경동일":
        True,

    "보관군영상접근수":
        FULL요약.get("보관군영상접근수"),

    "최종병변정답사용":
        FULL요약.get("최종병변정답사용"),

    "환자자동제외수":
        FULL요약.get("환자자동제외수"),

    "전체실행성공":
        기술적조건충족,

    "전체개발군QC완료":
        False,

    "실제뇌분할정확도확정":
        False,

    "사전학습데이터독립성확정":
        False,

    "최종학습마스크승인":
        False,

    "STEP27_90C실행승인":
        False,

    "팀원모델통합":
        False,

    "실행시간_초":
        실행시간,

    "FULL결과폴더":
        str(FULL폴더),

    "실행기록폴더":
        str(실행기록폴더),

    "QC승인기록":
        str(승인요약경로),

    "종합판정": (
        "PASS_EXECUTION_REVIEW_FULL_QC"

        if 기술적조건충족

        else "FAIL_EXECUTION_REVIEW_REQUIRED"
    )
}

JSON저장(
    실행기록폴더 / "15_최종검증요약.json",
    최종요약
)

print("\n" + "=" * 85)
print("27-90B-1-B. 최종 검증 요약")
print("=" * 85)

print(
    json.dumps(
        최종요약,
        ensure_ascii=False,
        indent=2
    )
)

print("\nFULL 결과 저장 폴더:")
print(FULL폴더)

print("\n실행 기록 저장 폴더:")
print(실행기록폴더)

print("\n최종 판정:")
print(최종요약["종합판정"])

필수조건(
    기술적조건충족,
    "FULL 실행 검증 미통과"
)

print(
    "\n전체 개발군 후보 마스크 생성 완료."
)

print(
    "전체 개발군 QC 검토 전까지 "
    "최종 학습 마스크는 확정하지 않습니다."
)

print(
    "STEP 27-90C는 자동 실행하지 않습니다."
)
