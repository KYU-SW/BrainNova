
# =============================================================================
# STEP 27-90B
# CT 기반 뇌 분석 영역 후보 재구축
# =============================================================================

from pathlib import Path
from datetime import datetime

import os
import sys
import gc
import re
import json
import shutil
import hashlib
import subprocess
import traceback
import tarfile
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import nibabel as nib

from scipy import ndimage

# 노트북의 화면 표시 설정이 독립 환경으로 전달되지 않도록 합니다.
os.environ["MPLBACKEND"] = "Agg"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =============================================================================
# 1. 실행 설정
# =============================================================================

코드버전 = "27-90B-v1-환경맞춤-r2"

# 최초 실행에서는 PILOT 유지
실행모드 = "PILOT"

# 수동 QC 승인 전에는 False 유지
전체실행승인 = False

# FULL 실행 시 승인된 PILOT 결과 폴더를 명시
승인된PILOT폴더 = ""

# 기존 연구 환경과 분리된 환경에 설치
신규환경설치허용 = True

# GPU 호환성 문제를 최소화하기 위해
# 최초 검증은 CPU로 실행
추론장치 = "cpu"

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

이전90A폴더 = 기준폴더 / (
    "27_90A_preprocessing_redesign_audit_20261130_224054_915220"
)

신규환경폴더 = 작업폴더 / (
    ".venv_brain_27_90B_hdctbet"
)

신규파이썬 = (
    신규환경폴더 /
    "Scripts" /
    "python.exe"
)

HD_CTBET_URL = "https://github.com/CAAI/HD-CTBET.git"
HD_CTBET_COMMIT = "78da973bb23a1264eec00183fb9c455dd219a677"
NNUNET_배포파일 = (
    "https://files.pythonhosted.org/packages/94/69/"
    "e924d5234eab1c7bdebef5a81c8dc23a2a7ebd61f19461a72ed8c4940980/nnunet-1.7.1.tar.gz"
)
NNUNET_배포_SHA256 = "0e4836ab1df049585b60c152fc2b4b2cf882728cd93c78e49288c6db90f9f703"
가중치폴더 = 신규환경폴더 / "weights"
가중치출처 = "https://zenodo.org/records/7973721"
가중치MD5 = {
    "CT_0.model": "edefb9023b0e9f4eafb603351cddef1a",
    "CT_0.model.pkl": "6605647fd1f2550de47a47c0587d7884",
}

저장폴더 = 기준폴더 / (
    f"27_90B_brain_domain_reconstruction_"
    f"{실행모드.lower()}_"
    f"{datetime.now():%Y%m%d_%H%M%S_%f}"
)

우선검토환자 = {
    "sub-stroke0001",
    "sub-stroke0005",
    "sub-stroke0037",
    "sub-stroke0079",
    "sub-stroke0094",
    "sub-stroke0097",
    "sub-stroke0113",
}

AFFINE_ATOL = 1e-4

print("=" * 90)
print("27-90B CT 기반 뇌 분석 영역 후보 재구축")
print("=" * 90)

print("코드 버전:", 코드버전)
print("실행 모드:", 실행모드)
print("추론 장치:", 추론장치)


# =============================================================================
# 2. 공통 함수
# =============================================================================

def JSON읽기(경로):

    with Path(경로).open(
        encoding="utf-8-sig"
    ) as f:

        return json.load(f)


def JSON저장(자료, 경로):

    with Path(경로).open(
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
        분자 / 분모 * 100
    )


def 숫자(x):

    try:

        x = float(x)

        return x if np.isfinite(x) else None

    except (ValueError, TypeError):

        return None


def Dice(A, B):

    분모 = int(A.sum()) + int(B.sum())

    if 분모 == 0:

        return None

    return float(
        2 * np.count_nonzero(A & B)
        / 분모
    )


def 실행명령(args, 로그파일, 추가환경=None):

    args = [
        str(x)
        for x in args
    ]

    표시명령 = args.copy()
    if "-c" in 표시명령:
        표시명령[표시명령.index("-c") + 1] = "<HD-CTBET 검증·실행 코드>"
    print("\n실행 명령:", subprocess.list2cmdline(표시명령), flush=True)

    환경 = {
        **os.environ,
        "PYTHONUTF8": "1",
        "PYTHONUNBUFFERED": "1",
        "PYTHONNOUSERSITE": "1",
    }
    if 추가환경:
        환경.update(추가환경)

    with Path(로그파일).open(
        "w",
        encoding="utf-8"
    ) as log:

        with subprocess.Popen(
            args,

            stdout=subprocess.PIPE,

            stderr=subprocess.STDOUT,

            encoding="utf-8",

            errors="replace",

            env=환경,
        ) as proc:

            try:

                for line in proc.stdout:

                    print(
                        line,
                        end="",
                        flush=True
                    )

                    log.write(line)
                    log.flush()

            except KeyboardInterrupt:

                proc.terminate()
                proc.wait()
                raise

            return proc.wait()


# =============================================================================
# 3. 환자 분할 검증
# =============================================================================

분할표 = CSV읽기(분할파일)

if not {
    "subject",
    "split"
} <= set(분할표.columns):

    raise RuntimeError(
        "환자 분할표 컬럼 불일치"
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
        "우선 검토 환자 구성 오류"
    )

if 실행모드 == "PILOT":

    실행환자 = sorted(
        우선검토환자
    )

elif 실행모드 == "FULL":

    if not 전체실행승인:

        raise RuntimeError(
            "PILOT 수동 QC 승인 전 "
            "FULL 실행 금지"
        )

    if not 승인된PILOT폴더:
    

        raise RuntimeError(
            "승인된 PILOT 폴더를 지정하세요."
        )

    실행환자 = sorted(개발군)

else:

    raise RuntimeError(
        "실행모드는 PILOT 또는 FULL이어야 합니다."
    )

print("\n[환자 분할]")
print("개발군:", len(개발군))
print("보관군:", len(보관군))
print("이번 실행:", len(실행환자))


# =============================================================================
# 4. STEP 27-90A 연결
# =============================================================================

이전90A요약파일 = 이전90A폴더 / "30_최종검증요약.json"
if not 이전90A요약파일.is_file():
    raise FileNotFoundError(f"27-90A 최종 검증 요약을 찾을 수 없습니다. {이전90A요약파일}")
이전90A요약 = JSON읽기(이전90A요약파일)

if not (
    이전90A요약.get("개발군수") == 71

    and 이전90A요약.get("보관군수") == 18

    and 이전90A요약.get(
        "검사성공환자수"
    ) == 71

    and 이전90A요약.get(
        "검사오류환자수"
    ) == 0

    and 이전90A요약.get(
        "기존독립후보완전재현수"
    ) == 142

    and 이전90A요약.get(
        "필수조건충족"
    ) is True

    and 이전90A요약.get(
        "보관군영상접근수"
    ) == 0

    and 이전90A요약.get(
        "최종병변정답사용"
    ) is False

    and 이전90A요약.get(
        "팀원모델통합"
    ) is False
):
    raise RuntimeError(f"27-90A 완료 조건을 확인하세요. {이전90A요약파일}")

이전90폴더 = Path(
    이전90A요약["사용한STEP27_90"]
).resolve()

이전90경로표 = CSV읽기(
    이전90폴더 /
    "01_초기영상_입력경로기록.csv"
)

이전90마스크표 = CSV읽기(
    이전90폴더 /
    "11_생성NIfTI_저장경로.csv"
)

이전90A마스크표 = CSV읽기(
    이전90A폴더 /
    "14_비교후보NIfTI_저장경로.csv"
)

for 이름, DF in [
    ("27-90 영상경로", 이전90경로표),
    ("27-90 마스크", 이전90마스크표),
    ("27-90A 마스크", 이전90A마스크표),
]:

    if set(DF["환자"]) != 개발군:

        raise RuntimeError(
            f"{이름}: 환자 구성 불일치"
        )

print("\n[이전 연구 연결]")
print("STEP 27-90A:", 이전90A폴더)
print("연결 검증: PASS")


# =============================================================================
# 5. 저장 폴더 생성
# =============================================================================

저장폴더.mkdir(
    parents=True,
    exist_ok=False
)

로그폴더 = 저장폴더 / "logs"

입력폴더 = 저장폴더 / (
    "model_input_ncct"
)

모델출력폴더 = 저장폴더 / (
    "model_raw_output"
)

마스크폴더 = 저장폴더 / (
    "brain_domain_candidates"
)

QC폴더 = 저장폴더 / (
    "brain_domain_QC"
)

for p in [
    로그폴더,
    입력폴더,
    모델출력폴더,
    마스크폴더,
    QC폴더,
]:

    p.mkdir()

print("저장 위치:", 저장폴더)

초기설정 = {
    "코드버전": 코드버전,
    "실행모드": 실행모드,
    "실행환자": 실행환자,
    "모델저장소": HD_CTBET_URL,
    "모델커밋": HD_CTBET_COMMIT,
    "nnU-Net배포파일_SHA256": NNUNET_배포_SHA256,
    "가중치출처": 가중치출처,
    "추론장치": 추론장치,
    "개발군수": len(개발군),
    "보관군수": len(보관군),
    "사용한27_90A": str(이전90A폴더),
    "사용한27_90": str(이전90폴더),
    "최종병변정답사용계획": False,
}

JSON저장(
    초기설정,
    저장폴더 / "00_실험설정.json"
)


# =============================================================================
# 6. 영상 접근 통제
# =============================================================================

영상접근기록 = []

입력자료기록 = {}

허용역할 = {
    "CT",
    "ATLAS",
    "Brainnetome",
    "Independent150",
    "Independent250",
    "UnionAll",
}


def 경로검증(
    경로,
    환자,
    역할
):

    if 환자 not in 실행환자:

        raise RuntimeError(
            "이번 실행 대상 외 접근 금지"
        )

    if 환자 in 보관군:

        raise RuntimeError(
            "보관군 영상 접근 금지"
        )

    if 역할 not in 허용역할:

        raise RuntimeError(
            f"허용되지 않은 영상 역할: {역할}"
        )

    if not isinstance(경로, (str, Path)) or not str(경로).strip():
        raise ValueError(f"{환자} / {역할}: 영상 경로가 비어 있습니다.")
    경로 = Path(경로).resolve()

    문자열 = str(경로).lower()

    발견ID = set(
        re.findall(
            r"sub-stroke\d+(?!\d)",
            문자열
        )
    )

    if 발견ID != {환자.lower()}:

        raise RuntimeError(
            f"환자 ID 경로 불일치: {경로}"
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
        x in 문자열
        for x in 금지토큰
    ):

        raise RuntimeError(
            "추적영상 또는 정답 접근 금지"
        )

    if not 경로.is_file():
        raise FileNotFoundError(f"{환자} / {역할}: {경로}")

    if not 경로.name.endswith(
        (".nii", ".nii.gz")
    ):

        raise RuntimeError(
            "NIfTI 형식 불일치"
        )

    return 경로


def 경로선택(DF, 조건, 이름):

    rows = DF.loc[조건]

    if len(rows) != 1:

        raise RuntimeError(
            f"{이름}: 경로 후보 "
            f"{len(rows)}개 발견"
        )

    return rows.iloc[0]["경로"]


환자경로 = {}

경로기록 = []

for 환자 in 실행환자:

    paths = {}

    for 역할 in [
        "CT",
        "ATLAS",
        "Brainnetome",
    ]:

        경로 = 경로선택(
            이전90경로표,

            (
                이전90경로표["환자"] == 환자
            )
            &
            (
                이전90경로표["영상역할"]
                == 역할
            ),

            역할
        )

        paths[역할] = 경로검증(
            경로,
            환자,
            역할
        )

    for 기준 in [150, 250]:

        역할 = f"Independent{기준}"

        파일명 = (
            f"intracranial_candidate_"
            f"{기준}.nii.gz"
        )

        경로 = 경로선택(
            이전90마스크표,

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
                .map(lambda p: Path(p).name)
                == 파일명
            ),

            역할
        )

        paths[역할] = 경로검증(
            경로,
            환자,
            역할
        )

    합집합경로 = 경로선택(
        이전90A마스크표,

        (
            이전90A마스크표["환자"]
            == 환자
        )
        &
        (
            이전90A마스크표["후보종류"]
            == "UNION_INDEPENDENT_ALL_ATLAS"
        ),

        "UnionAll"
    )

    paths["UnionAll"] = 경로검증(
        합집합경로,
        환자,
        "UnionAll"
    )

    환자경로[환자] = paths

    for 역할, 경로 in paths.items():

        stat = 경로.stat()

        row = {
            "환자": 환자,
            "역할": 역할,
            "경로": str(경로),
            "파일크기_bytes": stat.st_size,
            "수정시간_ns": stat.st_mtime_ns,
        }

        경로기록.append(row)

        입력자료기록[
            str(경로)
        ] = row

CSV저장(
    경로기록,
    "01_입력영상_경로검증.csv"
)


# =============================================================================
# 7. HD-CTBET 독립 환경 구축
# =============================================================================

print("\n" + "=" * 90)
print("1부. HD-CTBET 독립 환경 확인")
print("=" * 90)

if not 신규파이썬.is_file():
    if not 신규환경설치허용:
        raise RuntimeError(f"HD-CTBET 별도 환경을 찾을 수 없습니다. {신규환경폴더}")
    로그 = 로그폴더 / "01_create_environment.log"
    if 실행명령([sys.executable, "-m", "venv", 신규환경폴더], 로그):
        raise RuntimeError(f"별도 가상환경 생성 실패. {로그}")

모델환경 = {
    "CUDA_VISIBLE_DEVICES": "-1",
    "TORCH_FORCE_WEIGHTS_ONLY_LOAD": "0",
    "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1",
}

# Windows에서 한 환자씩 실행하며, 원래 모델의 저장 함수에서 배열 크기 비교만 바로잡습니다.
호환실행코드 = """
from pathlib import Path
import inspect
import os
import sys

import torch
from HD_CTBET import paths

cache = Path(sys.argv[1])
paths.folder_with_parameter_files = str(cache)

from HD_CTBET import data_loading, run

source = inspect.getsource(data_loading.save_segmentation_nifti)
old = "np.array(seg_old_size) != "
if source.count(old) != 1:
    raise RuntimeError("고정 HD-CTBET의 NIfTI 저장 코드가 예상과 다릅니다.")
source = source.replace(old, "np.array(seg_old_size.shape) != ", 1)
exec(compile(source, data_loading.__file__, "exec"), vars(data_loading))
run.save_segmentation_nifti = data_loading.save_segmentation_nifti

def 순차전처리(trainer, inputs, outputs, num_processes):
    for files, destination in zip(inputs, outputs):
        data, _, properties = trainer.preprocess_patient(files)
        yield destination, (data, properties)

run.preprocess_multithreaded = 순차전처리
if torch.cuda.is_available():
    raise RuntimeError("파일럿 CPU 설정을 확인하세요.")

if sys.argv[2] == "--check":
    import medpy.metric
    from importlib.metadata import distribution

    info = distribution("HD_CTBET").read_text("direct_url.json")
    if not info or sys.argv[3] not in info:
        raise RuntimeError("고정한 HD-CTBET 커밋을 확인할 수 없습니다.")
    print("HD-CTBET, nnU-Net, PyTorch CPU 불러오기 확인")
else:
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    입력경로, 출력경로 = [os.path.abspath(p) for p in sys.argv[2:4]]
    # SimpleITK의 Windows 입출력에는 결과 폴더 기준 상대 경로를 전달합니다.
    공통폴더 = os.path.commonpath([입력경로, 출력경로])
    os.chdir(공통폴더)
    run.run_hd_ctbet(
        [os.path.relpath(입력경로)], [os.path.relpath(출력경로)],
        mode="fast", device="cpu", postprocess=False,
        do_tta=False, keep_mask=True, mixed_precision=False,
    )
"""

모델명령 = [신규파이썬, "-X", "utf8", "-u", "-c", 호환실행코드, 가중치폴더]
호환검사명령 = 모델명령 + ["--check", HD_CTBET_COMMIT]
호환검사로그 = 로그폴더 / "03_hdctbet_compatibility.log"

설치확인 = subprocess.run(
    [str(신규파이썬), "-m", "pip", "show", "HD_CTBET"],
    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
)
if 설치확인.returncode != 0 or 실행명령(호환검사명령, 호환검사로그, 모델환경):
    if not 신규환경설치허용:
        raise RuntimeError(f"HD-CTBET 독립 환경 호환 검사 실패. {호환검사로그}")
    if shutil.which("git") is None:
        raise RuntimeError("HD-CTBET 설치에 필요한 Git을 찾을 수 없습니다.")

    토치로그 = 로그폴더 / "02a_torch_cpu_install.log"
    if 실행명령(
        [신규파이썬, "-m", "pip", "install", "torch==2.11.0+cpu",
         "--index-url", "https://download.pytorch.org/whl/cpu"], 토치로그
    ):
        raise RuntimeError(f"PyTorch CPU 설치 실패. {토치로그}")

    설치로그 = 로그폴더 / "02_hdctbet_install.log"
    # Windows에서 pip가 만든 긴 중간 경로 대신 짧은 경로에서 원본 nnU-Net을 빌드합니다.
    with TemporaryDirectory(prefix="b") as 임시폴더:
        빌드폴더 = Path(임시폴더)
        배포파일 = 빌드폴더 / "n.tar.gz"
        with urlopen(NNUNET_배포파일, timeout=60) as 응답, 배포파일.open("wb") as 파일:
            shutil.copyfileobj(응답, 파일)
        if SHA256(배포파일) != NNUNET_배포_SHA256:
            raise RuntimeError("nnU-Net 공식 배포 파일 체크섬이 일치하지 않습니다.")
        with tarfile.open(배포파일, "r:gz") as 압축:
            압축.extractall(빌드폴더, filter="data")
        소스폴더 = 빌드폴더 / "n"
        (빌드폴더 / "nnunet-1.7.1").rename(소스폴더)
        임시환경 = {"TEMP": str(빌드폴더), "TMP": str(빌드폴더)}
        if 실행명령(
            [신규파이썬, "-m", "pip", "install", "numpy==1.26.4", 소스폴더,
             f"git+{HD_CTBET_URL}@{HD_CTBET_COMMIT}"], 설치로그, 임시환경
        ):
            raise RuntimeError(f"고정 HD-CTBET 설치 실패. {설치로그}")

    if 실행명령(호환검사명령, 호환검사로그, 모델환경):
        raise RuntimeError(f"HD-CTBET 호환 검사 실패. {호환검사로그}")

의존성로그 = 로그폴더 / "04_package_check.log"
if 실행명령([신규파이썬, "-m", "pip", "check"], 의존성로그):
    raise RuntimeError(f"HD-CTBET 환경의 패키지 의존성을 확인하세요. {의존성로그}")

freeze = subprocess.run(
    [str(신규파이썬), "-m", "pip", "freeze"],
    capture_output=True, text=True, encoding="utf-8", errors="replace", check=True,
)
(저장폴더 / "02_model_environment_freeze.txt").write_text(freeze.stdout, encoding="utf-8")

설치정보코드 = (
    "from importlib.metadata import distribution; "
    "d=distribution('HD_CTBET'); print(d.version); print(d.read_text('direct_url.json'))"
)
설치정보 = subprocess.run(
    [str(신규파이썬), "-c", 설치정보코드],
    capture_output=True, text=True, encoding="utf-8", errors="replace", check=True,
)
(저장폴더 / "03_model_install_provenance.txt").write_text(설치정보.stdout, encoding="utf-8")


def 파일MD5(경로):
    with 경로.open("rb") as 파일:
        return hashlib.file_digest(파일, "md5").hexdigest()


# 공식 배포처에 공개된 체크섬과 일치한 파일만 모델에 전달합니다.
가중치폴더.mkdir(exist_ok=True)
for 이름, 기대MD5 in 가중치MD5.items():
    목적지 = 가중치폴더 / 이름
    if 목적지.is_file() and 파일MD5(목적지) == 기대MD5:
        continue
    주소 = f"{가중치출처}/files/{이름}?download=1"
    print(f"공식 가중치 내려받기: {이름}", flush=True)
    요청 = Request(주소, headers={"User-Agent": "BrainNova-HD-CTBET/1.0"})
    with NamedTemporaryFile(dir=가중치폴더, suffix=".part", delete=False) as 파일:
        임시경로 = Path(파일.name)
    try:
        with urlopen(요청, timeout=120) as 응답, 임시경로.open("wb") as 파일:
            shutil.copyfileobj(응답, 파일, length=1024 * 1024)
        if 파일MD5(임시경로) != 기대MD5:
            raise ValueError("공식 파일 체크섬과 일치하지 않습니다.")
        os.replace(임시경로, 목적지)
    except Exception as 오류:
        raise RuntimeError(f"공식 가중치 확보 실패. {주소} ({오류})") from 오류
    finally:
        임시경로.unlink(missing_ok=True)

print("\nHD-CTBET 환경 검사: PASS")


# =============================================================================
# 8. 영상 읽기 및 마스크 검증
# =============================================================================

def 영상읽기(
    환자,
    역할,
    기준영상=None
):

    경로 = 경로검증(
        환자경로[환자][역할],
        환자,
        역할
    )

    영상접근기록.append({
        "환자": 환자,
        "역할": 역할,
        "경로": str(경로),
    })

    img = nib.load(
        str(경로),
        mmap=True
    )

    if len(img.shape) != 3:

        raise RuntimeError(
            f"{역할}: 3D 영상 아님"
        )

    if not np.isfinite(
        img.affine
    ).all():

        raise RuntimeError(
            f"{역할}: affine 이상"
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


def 이진마스크검증(
    arr,
    이름
):

    if not np.isfinite(arr).all():

        raise RuntimeError(
            f"{이름}: 비유한값 포함"
        )

    if not np.all(
        (arr == 0) | (arr == 1)
    ):

        raise RuntimeError(
            f"{이름}: 이진 마스크 아님"
        )

    mask = arr > 0

    if not mask.any():

        raise RuntimeError(
            f"{이름}: 빈 마스크"
        )

    return mask


def 마스크읽기(
    환자,
    역할,
    기준영상
):

    arr, _ = 영상읽기(
        환자,
        역할,
        기준영상
    )

    if 역할 in {
        "ATLAS",
        "Brainnetome",
    }:

        if not np.isfinite(arr).all():

            raise RuntimeError(
                "Atlas 비유한값 포함"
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

            raise RuntimeError(
                "Atlas 라벨값 오류"
            )

        return arr > 0

    return 이진마스크검증(
        arr,
        역할
    )


# =============================================================================
# 9. NCCT 입력 영상 준비
# =============================================================================

def 모델입력준비(
    환자,
    CT,
    CT영상
):

    if CT영상.header.get_xyzt_units()[0] != "mm":

        raise RuntimeError(
            "NCCT 공간단위 확인 실패"
        )

    if not np.isfinite(CT).all():

        raise RuntimeError(
            "NCCT 비유한값 발견. "
            "자동 치환하지 않습니다."
        )

    # 외부 모델에는 NCCT만 전달합니다.
    #
    # 기존 Atlas, DWI, ADC, 최종 병변,
    # 관류지도는 입력으로 전달하지 않습니다.

    환자입력폴더 = (
        입력폴더 / 환자
    )

    환자입력폴더.mkdir()

    경로 = (
        환자입력폴더 /
        f"{환자}_ncct.nii.gz"
    )

    img = nib.Nifti1Image(
        CT.astype(
            np.float32,
            copy=False
        ),

        CT영상.affine
    )

    img.set_data_dtype(
        np.float32
    )

    img.header.set_xyzt_units(
        "mm"
    )

    img.set_sform(
        CT영상.affine,
        code=1
    )

    # 실제 affine의 shear를 손실 없이
    # 보존하기 위해 sform을 기준으로 관리

    img.set_qform(
        None,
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

    재읽기 = nib.load(
        str(경로)
    )

    if (
        재읽기.shape != CT영상.shape

        or not np.allclose(
            재읽기.affine,
            CT영상.affine,
            atol=AFFINE_ATOL,
            rtol=0
        )
    ):

        raise RuntimeError(
            "모델 입력 영상 격자 불일치"
        )

    arr = 재읽기.get_fdata(
        dtype=np.float32,
        caching="unchanged"
    )

    if not np.array_equal(
        arr,
        CT
    ):

        raise RuntimeError(
            "모델 입력 NCCT 신호 변경 발견"
        )

    del arr

    return 경로


# =============================================================================
# 10. HD-CTBET 추론
# =============================================================================

def HD_CTBET추론(
    환자,
    입력경로,
    CT영상
):

    환자출력폴더 = (
        모델출력폴더 / 환자
    )

    환자출력폴더.mkdir()

    추론로그 = 로그폴더 / f"{환자}_inference.log"
    결과영상경로 = 환자출력폴더 / f"{환자}_ncct.nii.gz"
    returncode = 실행명령(
        모델명령 + [입력경로, 결과영상경로],
        추론로그,
        모델환경,
    )

    if returncode != 0:

        raise RuntimeError(
            f"HD-CTBET 추론 실패. {추론로그}"
        )

    # 원본 도구가 마스크와 추출 CT를 함께 저장하므로 마스크만 검사합니다.
    생성파일 = sorted(환자출력폴더.glob("*_mask.nii.gz"))

    if not 생성파일:

        raise RuntimeError(
            "모델 출력 NIfTI 없음"
        )

    이진후보 = []

    출력검사 = []

    for p in 생성파일:

        img = nib.load(
            str(p),
            mmap=True
        )

        격자일치 = bool(
            img.shape == CT영상.shape

            and np.allclose(
                img.affine,
                CT영상.affine,
                atol=AFFINE_ATOL,
                rtol=0
            )
        )

        row = {
            "환자": 환자,
            "출력파일": str(p),
            "shape": str(img.shape),
            "CT격자일치": 격자일치,
            "이진마스크": False,
            "공간단위": (
                img.header.get_xyzt_units()[0]
            ),
        }

        if not 격자일치:

            출력검사.append(row)
            continue

        arr = img.get_fdata(
            dtype=np.float32,
            caching="unchanged"
        )

        binary = bool(
            np.isfinite(arr).all()

            and np.all(
                (arr == 0) | (arr == 1)
            )

            and np.any(arr == 1)
        )

        row["이진마스크"] = binary

        출력검사.append(row)

        if binary:

            이진후보.append(p)

        del arr

    CSV저장(
        출력검사,

        f"{환자}_모델출력검사.csv"
    )

    # 이름만 보고 마스크를 선택하지 않습니다.
    # 여러 개가 발견되면 임의 선택 없이 중단합니다.

    if len(이진후보) != 1:

        raise RuntimeError(
            f"이진 마스크 후보 {len(이진후보)}개. "
            "출력 형식 확인 필요"
        )

    선택경로 = 이진후보[0]

    img = nib.load(
        str(선택경로)
    )

    arr = img.get_fdata(
        dtype=np.float32,
        caching="unchanged"
    )

    mask = 이진마스크검증(
        arr,
        "HD-CTBET"
    )

    del arr

    return mask, 선택경로


# =============================================================================
# 11. 신규 마스크 저장
# =============================================================================

def 마스크저장(
    mask,
    CT영상,
    환자
):

    환자폴더 = (
        마스크폴더 / 환자
    )

    환자폴더.mkdir()

    경로 = 환자폴더 / (
        "hdctbet_brain_domain_candidate.nii.gz"
    )

    img = nib.Nifti1Image(
        mask.astype(np.uint8),
        CT영상.affine
    )

    img.set_data_dtype(
        np.uint8
    )

    img.header.set_xyzt_units(
        "mm"
    )

    img.set_sform(
        CT영상.affine,
        code=1
    )

    img.set_qform(
        None,
        code=0
    )

    nib.save(
        img,
        str(경로)
    )

    saved = nib.load(
        str(경로)
    )

    if (
        saved.shape != CT영상.shape

        or not np.allclose(
            saved.affine,
            CT영상.affine,
            atol=AFFINE_ATOL,
            rtol=0
        )
    ):

        raise RuntimeError(
            "저장 마스크 격자 불일치"
        )

    saved_mask = (
        np.asarray(saved.dataobj) > 0
    )

    if not np.array_equal(
        mask,
        saved_mask
    ):

        raise RuntimeError(
            "저장 마스크 재현성 오류"
        )

    return 경로


# =============================================================================
# 12. 공간적 연속성 검사
# =============================================================================

def 연결요소검사(
    mask,
    voxel_ml
):

    structure = np.ones(
        (3, 3, 3),
        dtype=bool
    )

    labels, n = ndimage.label(
        mask,
        structure=structure
    )

    counts = np.bincount(
        labels.ravel()
    )

    counts[0] = 0

    total = int(mask.sum())

    largest = (
        int(counts.max())
        if n
        else 0
    )

    결과 = {
        "연결요소수": int(n),

        "최대연결요소부피_mL": float(
            largest * voxel_ml
        ),

        "최대연결요소비율_pct": 비율(
            largest,
            total
        ),

        "1mL이상연결요소수": int(
            np.count_nonzero(
                counts[1:] * voxel_ml >= 1.0
            )
        ),
    }

    del labels
    del counts

    # 진단 목적으로 계산할 뿐,
    # 실제 신규 마스크를 제거하지 않습니다.

    return 결과


def 단면연속성검사(
    환자,
    이름,
    mask,
    affine
):

    orientation = nib.aff2axcodes(
        affine
    )

    축후보 = [
        i

        for i, c in enumerate(
            orientation
        )

        if c in {"S", "I"}
    ]

    if len(축후보) != 1:

        raise RuntimeError(
            "상하 방향 축 확인 실패"
        )

    axis = 축후보[0]

    other_axes = [
        i for i in range(3)
        if i != axis
    ]

    counts = mask.sum(
        axis=tuple(other_axes)
    )

    nonzero = np.flatnonzero(
        counts > 0
    )

    if len(nonzero) == 0:

        raise RuntimeError(
            "빈 후보"
        )

    lo = int(nonzero.min())
    hi = int(nonzero.max())

    내부빈단면수 = int(
        np.count_nonzero(
            counts[lo:hi + 1] == 0
        )
    )

    단면기록 = []

    for z, count in enumerate(counts):

        단면기록.append({
            "환자": 환자,
            "후보종류": 이름,
            "단면축": axis,
            "단면번호": z,
            "후보voxel수": int(count),
            "후보내부빈단면": bool(
                lo <= z <= hi
                and count == 0
            ),
        })

    결과 = {
        "최초단면": lo,
        "최종단면": hi,

        "활성단면수": int(
            len(nonzero)
        ),

        "내부빈단면수": (
            내부빈단면수
        ),
    }

    return 결과, 단면기록


# =============================================================================
# 13. 비교 후보 정량 분석
# =============================================================================

def 영역비교(
    환자,
    이름,
    mask,
    CT,
    CT영상,
    동맥Atlas,
    BNA,
    voxel_ml
):

    n = int(mask.sum())

    연결결과 = 연결요소검사(
        mask,
        voxel_ml
    )

    단면결과, 단면기록 = (
        단면연속성검사(
            환자,
            이름,
            mask,
            CT영상.affine
        )
    )

    ctvalues = CT[mask]

    finite = np.isfinite(
        ctvalues
    )

    # HU 범위는 뇌 외부 포함 가능성을
    # 확인하기 위한 탐색 지표입니다.
    #
    # 해당 값으로 조직을 자동 제거하지 않습니다.

    high_hu = int(
        np.count_nonzero(
            finite
            &
            (ctvalues >= 150)
        )
    )

    very_high_hu = int(
        np.count_nonzero(
            finite
            &
            (ctvalues >= 250)
        )
    )

    low_hu = int(
        np.count_nonzero(
            finite
            &
            (ctvalues < -100)
        )
    )

    row = {
        "환자": 환자,
        "후보종류": 이름,

        "후보voxel수": n,

        "후보부피_mL": float(
            n * voxel_ml
        ),

        "동맥Atlas포함률_pct": 비율(
            np.count_nonzero(
                mask & 동맥Atlas
            ),
            int(동맥Atlas.sum())
        ),

        "Brainnetome포함률_pct": 비율(
            np.count_nonzero(
                mask & BNA
            ),
            int(BNA.sum())
        ),

        "동맥AtlasDice": Dice(
            mask,
            동맥Atlas
        ),

        "BrainnetomeDice": Dice(
            mask,
            BNA
        ),

        "HU150이상비율_pct": 비율(
            high_hu,
            n
        ),

        "HU250이상비율_pct": 비율(
            very_high_hu,
            n
        ),

        "HU마이너스100미만비율_pct": 비율(
            low_hu,
            n
        ),

        "실제뇌외부포함률확정": False,

        "실제뇌분할정확도확정": False,
    }

    row.update(
        연결결과
    )

    row.update(
        단면결과
    )

    return row, 단면기록


# =============================================================================
# 14. 상하부 분석 영역 비교
# =============================================================================

def 상하부비교(
    환자,
    후보목록,
    동맥Atlas,
    CT영상,
    voxel_ml
):

    orientation = nib.aff2axcodes(
        CT영상.affine
    )

    axis = next(
        i for i, c in enumerate(
            orientation
        )
        if c in {"S", "I"}
    )

    other_axes = [
        i for i in range(3)
        if i != axis
    ]

    atlas_counts = 동맥Atlas.sum(
        axis=tuple(other_axes)
    )

    support = np.flatnonzero(
        atlas_counts > 0
    )

    if len(support) == 0:

        raise RuntimeError(
            "동맥 Atlas 비어 있음"
        )

    if orientation[axis] == "I":

        support = support[::-1]

    구역목록 = np.array_split(
        support,
        5
    )

    결과 = []

    for i, indices in enumerate(
        구역목록,
        start=1
    ):

        if not len(indices):

            continue

        atlas_sl = np.take(
            동맥Atlas,
            indices,
            axis=axis
        )

        atlas_n = int(
            atlas_sl.sum()
        )

        for 이름, mask in (
            후보목록.items()
        ):

            m = np.take(
                mask,
                indices,
                axis=axis
            )

            overlap = int(
                np.count_nonzero(
                    m & atlas_sl
                )
            )

            결과.append({
                "환자": 환자,
                "후보종류": 이름,

                "상하구역": i,

                "구역정의": (
                    "1=하부, 5=상부"
                ),

                "후보부피_mL": float(
                    m.sum() * voxel_ml
                ),

                "Atlas포함률_pct": 비율(
                    overlap,
                    atlas_n
                ),

                "Atlas누락부피_mL": float(
                    (atlas_n - overlap)
                    * voxel_ml
                ),

                "해부학적정답기반검증": False,
            })

    return 결과


# =============================================================================
# 15. QC 이미지 생성
# =============================================================================

def QC저장(
    환자,
    CT,
    CT영상,
    기존150,
    기존250,
    합집합,
    신규,
    동맥Atlas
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

    C, RAS영상 = canonical(
        CT
    )

    masks = {}

    for 이름, arr in {
        "기존150": 기존150,
        "기존250": 기존250,
        "합집합": 합집합,
        "신규": 신규,
        "Atlas": 동맥Atlas,
    }.items():

        masks[이름], _ = canonical(
            arr.astype(np.uint8)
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

        other_axes = [
            i for i in range(3)
            if i != 축
        ]

        # 신규 마스크와 Atlas 합집합을 이용해
        # 누락 영역도 화면에 포함하도록 단면 선택
        #
        # 이 합집합은 QC 단면 선택에만 사용합니다.

        support = (
            (masks["신규"] > 0)

            |

            (masks["합집합"] > 0)
        )

        area = support.sum(
            axis=tuple(other_axes)
        )

        indices = np.flatnonzero(
            area > 0
        )

        if not len(indices):

            raise RuntimeError(
                "QC 표시 범위 없음"
            )

        lo = int(indices.min())
        hi = int(indices.max())

        slices = [
            int(round(
                lo + q * (hi - lo)
            ))

            for q in [
                0.05,
                0.20,
                0.35,
                0.50,
                0.65,
                0.80,
                0.95,
            ]
        ]

        aspect = (
            spacing[other_axes[1]]
            /
            spacing[other_axes[0]]
        )

        fig, axes = plt.subplots(
            7,
            6,

            figsize=(19, 19)
        )

        titles = [
            "NCCT",
            "Original 250",
            "Original 150",
            "Atlas union",
            "HD-CTBET candidate",
            "New vs original",
        ]

        def sl(arr, index):

            return np.take(
                arr,
                index,
                axis=축
            ).T

        def contour(
            ax,
            mask,
            color
        ):

            if mask.any() and not mask.all():

                ax.contour(
                    mask,
                    levels=[0.5],
                    colors=[color],
                    linewidths=0.65,
                    origin="lower"
                )

        for r, index in enumerate(
            slices
        ):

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
                        fontsize=12
                    )

                # RAS+ 배열의 좌우 방향 표시
                # voxel plane 기준

                if 방향 in {
                    "Axial",
                    "Coronal",
                }:

                    left, right = "L", "R"

                else:

                    left, right = "P", "A"

                ax.text(
                    0.02,
                    0.96,
                    left,
                    color="white",
                    fontsize=7,
                    transform=ax.transAxes,
                    va="top"
                )

                ax.text(
                    0.98,
                    0.96,
                    right,
                    color="white",
                    fontsize=7,
                    transform=ax.transAxes,
                    va="top",
                    ha="right"
                )

            axes[r, 0].text(
                0.02,
                0.03,
                f"Slice {index}",
                color="white",
                fontsize=9,
                transform=axes[r, 0].transAxes
            )

            for c, 이름, 색 in [
                (1, "기존250", "lime"),
                (2, "기존150", "lime"),
                (3, "합집합", "yellow"),
                (4, "신규", "lime"),
            ]:

                contour(
                    axes[r, c],

                    sl(
                        masks[이름],
                        index
                    ) > 0,

                    색
                )

            contour(
                axes[r, 4],

                sl(
                    masks["Atlas"],
                    index
                ) > 0,

                "cyan"
            )

            old = (
                sl(
                    masks["기존250"],
                    index
                ) > 0
            )

            new = (
                sl(
                    masks["신규"],
                    index
                ) > 0
            )

            overlay = np.zeros(
                (*old.shape, 4),

                dtype=np.float32
            )

            # 초록색: 신규 후보에서 추가
            overlay[new & ~old] = [
                0.1,
                1.0,
                0.3,
                0.55,
            ]

            # 붉은색: 신규 후보에서 제외
            overlay[old & ~new] = [
                1.0,
                0.15,
                0.15,
                0.55,
            ]

            axes[r, 5].imshow(
                overlay,
                origin="lower",
                aspect=aspect
            )

            contour(
                axes[r, 5],
                new,
                "lime"
            )

        fig.suptitle(
            f"{환자} | {방향} | RAS+ voxel planes\n"
            "Brain extraction candidate comparison "
            "- manual QC required",

            fontsize=16
        )

        fig.text(
            0.5,
            0.018,

            "Green: candidate / added region | "
            "Red: excluded region | "
            "Cyan: arterial atlas | "
            "Yellow: comparison union",

            ha="center",
            fontsize=11
        )

        fig.tight_layout(
            rect=[
                0,
                0.035,
                1,
                0.95
            ]
        )

        경로 = QC폴더 / (
            f"{환자}_{방향}_brain_domain_QC.png"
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
# 16. 환자별 신규 분석 영역 생성
# =============================================================================

def 환자분석(환자):

    # -------------------------------------------------------------------------
    # A. NCCT 로드
    # -------------------------------------------------------------------------

    CT, CT영상 = 영상읽기(
        환자,
        "CT"
    )

    if CT영상.header.get_xyzt_units()[0] != "mm":

        raise RuntimeError(
            "CT 공간 단위 mm 확인 실패"
        )

    voxel_ml = float(
        abs(
            np.linalg.det(
                CT영상.affine[:3, :3]
            )
        )
        / 1000.0
    )

    if (
        not np.isfinite(voxel_ml)

        or voxel_ml <= 0
    ):

        raise RuntimeError(
            "voxel 부피 오류"
        )

    # -------------------------------------------------------------------------
    # B. NCCT만을 사용한 외부 모델 추론
    # -------------------------------------------------------------------------

    입력경로 = 모델입력준비(
        환자,
        CT,
        CT영상
    )

    신규, 원시출력경로 = HD_CTBET추론(
        환자,
        입력경로,
        CT영상
    )

    # 신규 후보는 원본 모델 출력을
    # 수정하지 않은 상태로 보존합니다.

    신규경로 = 마스크저장(
        신규,
        CT영상,
        환자
    )

    # -------------------------------------------------------------------------
    # C. 비교 자료는 추론 완료 후에만 읽음
    # -------------------------------------------------------------------------

    기존150 = 마스크읽기(
        환자,
        "Independent150",
        CT영상
    )

    기존250 = 마스크읽기(
        환자,
        "Independent250",
        CT영상
    )

    합집합 = 마스크읽기(
        환자,
        "UnionAll",
        CT영상
    )

    동맥Atlas = 마스크읽기(
        환자,
        "ATLAS",
        CT영상
    )

    BNA = 마스크읽기(
        환자,
        "Brainnetome",
        CT영상
    )

    후보목록 = {
        "ORIGINAL_150": 기존150,

        "ORIGINAL_250": 기존250,

        "ATLAS_UNION_COMPARISON": 합집합,

        "HD_CTBET": 신규,
    }

    # -------------------------------------------------------------------------
    # D. 정량 비교
    # -------------------------------------------------------------------------

    비교결과 = []

    전체단면기록 = []

    for 이름, mask in 후보목록.items():

        row, slice_rows = 영역비교(
            환자,
            이름,
            mask,
            CT,
            CT영상,
            동맥Atlas,
            BNA,
            voxel_ml
        )

        비교결과.append(row)

        전체단면기록.extend(
            slice_rows
        )

    비교DF = pd.DataFrame(
        비교결과
    ).set_index(
        "후보종류"
    )

    기존결과 = 비교DF.loc[
        "ORIGINAL_250"
    ]

    신규결과 = 비교DF.loc[
        "HD_CTBET"
    ]

    신규추가 = 신규 & ~기존250

    신규제외 = 기존250 & ~신규

    # -------------------------------------------------------------------------
    # E. 상하부 공간 비교
    # -------------------------------------------------------------------------

    구역결과 = 상하부비교(
        환자,
        후보목록,
        동맥Atlas,
        CT영상,
        voxel_ml
    )

    # -------------------------------------------------------------------------
    # F. 탐색적 품질 경고
    # -------------------------------------------------------------------------

    경고 = []

    신규부피 = float(
        신규결과["후보부피_mL"]
    )

    기존부피 = float(
        기존결과["후보부피_mL"]
    )

    포함률차이 = float(
        신규결과["동맥Atlas포함률_pct"]

        -

        기존결과["동맥Atlas포함률_pct"]
    )

    if not (
        500.0 <= 신규부피 <= 2000.0
    ):

        경고.append(
            "EXPLORATORY_VOLUME_REVIEW"
        )

    if 신규결과["내부빈단면수"] > 0:

        경고.append(
            "INTERNAL_EMPTY_SLICE"
        )

    if (
        신규결과["최대연결요소비율_pct"]
        < 95.0
    ):

        경고.append(
            "FRAGMENTATION_REVIEW"
        )

    if 포함률차이 < -5.0:

        경고.append(
            "ATLAS_OVERLAP_DECREASE_REVIEW"
        )

    if (
        신규결과["HU250이상비율_pct"]
        > 1.0
    ):

        경고.append(
            "HIGH_HU_INCLUSION_REVIEW"
        )

    # 위 기준은 임상적으로 검증된
    # 합격/불합격 임계값이 아닙니다.
    #
    # 우선 검토 대상을 표시할 뿐
    # 환자 및 마스크를 자동 제외하지 않습니다.

    # -------------------------------------------------------------------------
    # G. QC 이미지
    # -------------------------------------------------------------------------

    QC경로 = QC저장(
        환자,
        CT,
        CT영상,
        기존150,
        기존250,
        합집합,
        신규,
        동맥Atlas
    )

    # -------------------------------------------------------------------------
    # H. 환자별 요약
    # -------------------------------------------------------------------------

    summary = {
        "환자": 환자,

        "추론성공": True,

        "CT격자일치": True,

        "기존250부피_mL": 기존부피,

        "신규후보부피_mL": 신규부피,

        "신규_기존부피차이_mL": (
            신규부피 - 기존부피
        ),

        "신규추가부피_mL": float(
            신규추가.sum()
            * voxel_ml
        ),

        "신규제외부피_mL": float(
            신규제외.sum()
            * voxel_ml
        ),

        "기존신규Dice": Dice(
            기존250,
            신규
        ),

        "기존250동맥Atlas포함률_pct": float(
            기존결과[
                "동맥Atlas포함률_pct"
            ]
        ),

        "신규동맥Atlas포함률_pct": float(
            신규결과[
                "동맥Atlas포함률_pct"
            ]
        ),

        "동맥Atlas포함률차이_pctp": (
            포함률차이
        ),

        "신규Brainnetome포함률_pct": float(
            신규결과[
                "Brainnetome포함률_pct"
            ]
        ),

        "기존내부빈단면수": int(
            기존결과[
                "내부빈단면수"
            ]
        ),

        "신규내부빈단면수": int(
            신규결과[
                "내부빈단면수"
            ]
        ),

        "신규최대연결요소비율_pct": float(
            신규결과[
                "최대연결요소비율_pct"
            ]
        ),

        "신규HU250이상비율_pct": float(
            신규결과[
                "HU250이상비율_pct"
            ]
        ),

        "품질경고수": len(경고),

        "품질경고": ";".join(
            경고
        ),

        "QC이미지수": len(
            QC경로
        ),

        "수동QC상태": "PENDING",

        "실제뇌분할정확도확정": False,

        "최종학습영역승인": False,
    }

    마스크기록 = {
        "환자": 환자,

        "모델": "HD-CTBET",

        "입력NCCT": str(
            입력경로
        ),

        "원시모델출력": str(
            원시출력경로
        ),

        "신규마스크경로": str(
            신규경로
        ),

        "신규마스크SHA256": SHA256(
            신규경로
        ),

        "CT격자일치": True,

        "Atlas입력사용": False,

        "관류지도입력사용": False,

        "DWI입력사용": False,

        "ADC입력사용": False,

        "최종병변정답사용": False,

        "후처리로최대연결요소강제선택": False,

        "최종마스크승인": False,
    }

    수동QC기록 = {
        "환자": 환자,

        "Axial_QC": QC경로[0],

        "Coronal_QC": QC경로[1],

        "Sagittal_QC": QC경로[2],

        "뇌상부누락": "PENDING",

        "뇌하부누락": "PENDING",

        "소뇌누락": "PENDING",

        "뇌간누락": "PENDING",

        "뇌외부포함": "PENDING",

        "인위적수평절단": "PENDING",

        "신규후보최종판정": "PENDING",

        "검토자": "",

        "검토근거": "",
    }

    return {
        "요약": summary,

        "비교": 비교결과,

        "단면": 전체단면기록,

        "구역": 구역결과,

        "마스크": 마스크기록,

        "수동QC": 수동QC기록,
    }


# =============================================================================
# 17. FULL 실행의 추가 승인 검사
# =============================================================================

if 실행모드 == "FULL":

    승인폴더 = Path(
        승인된PILOT폴더
    )

    승인요약 = JSON읽기(
        승인폴더 /
        "13_최종검증요약.json"
    )

    승인QC = CSV읽기(
        승인폴더 /
        "09_수동QC기록표.csv"
    )

    if (
        승인요약.get("실행모드")
        != "PILOT"

        or 승인요약.get(
            "검사성공환자수"
        ) != 7

        or 승인요약.get(
            "기술적조건충족"
        ) is not True
    ):

        raise RuntimeError(
            "승인된 PILOT 결과 불일치"
        )

    if (
        set(승인QC["환자"])
        != 우선검토환자

        or len(승인QC) != 7
    ):

        raise RuntimeError(
            "PILOT QC 환자 구성 오류"
        )

    if not (
        승인QC["신규후보최종판정"]
        == "PASS"
    ).all():

        raise RuntimeError(
            "PILOT 환자 수동 QC 미승인"
        )

    if (
        승인QC["검토자"]
        .fillna("")
        .str.strip()
        .eq("")
        .any()
    ):

        raise RuntimeError(
            "수동 검토자 기록 없음"
        )

    if (
        승인QC["검토근거"]
        .fillna("")
        .str.strip()
        .eq("")
        .any()
    ):

        raise RuntimeError(
            "수동 검토 근거 없음"
        )

    이전환경 = (
        승인폴더 /
        "02_model_environment_freeze.txt"
    ).read_text(
        encoding="utf-8"
    )

    if 이전환경 != freeze.stdout:

        raise RuntimeError(
            "PILOT과 FULL 모델 환경 불일치"
        )

    이전설치정보 = (
        승인폴더 /
        "03_model_install_provenance.txt"
    ).read_text(
        encoding="utf-8"
    )

    if 이전설치정보 != 설치정보.stdout:

        raise RuntimeError(
            "PILOT과 FULL 설치 계보 불일치"
        )


# =============================================================================
# 18. 환자별 실행
# =============================================================================

print("\n" + "=" * 90)
print("2부. 뇌 추출 모델 추론")
print("=" * 90)

전체결과 = []

진행기록 = []

오류기록 = []

for i, 환자 in enumerate(
    실행환자,
    start=1
):

    print(
        f"\n[{i:02d}/{len(실행환자)}] {환자}",
        flush=True
    )

    try:

        결과 = 환자분석(
            환자
        )

        전체결과.append(
            결과
        )

        row = 결과["요약"]

        진행기록.append(row)

        print(
            "COMPLETED | "
            f"기존 {row['기존250부피_mL']:.2f}mL | "
            f"신규 {row['신규후보부피_mL']:.2f}mL | "
            f"Atlas 포함률 차이 "
            f"{row['동맥Atlas포함률차이_pctp']:+.2f}%p",

            flush=True
        )

    except Exception as e:

        오류기록.append({
            "환자": 환자,
            "오류내용": str(e),
            "traceback": traceback.format_exc(),
        })

        진행기록.append({
            "환자": 환자,
            "추론성공": False,
            "오류내용": str(e),
        })

        print(
            f"ERROR: {e}",
            flush=True
        )

    finally:

        plt.close("all")
        gc.collect()

    CSV저장(
        진행기록,
        "04_환자별_검사결과_진행중.csv"
    )

    CSV저장(
        pd.DataFrame(
            오류기록,

            columns=[
                "환자",
                "오류내용",
                "traceback",
            ]
        ),

        "05_처리오류.csv"
    )

    # 첫 환자부터 추론에 실패한 경우
    # 나머지 환자에 무작정 반복 실행하지 않음

    if i == 1 and not 전체결과:

        print(
            "첫 환자 추론 실패. "
            "환경 및 모델 출력 확인을 위해 중단합니다."
        )

        break


# =============================================================================
# 19. 결과 저장
# =============================================================================

if not 전체결과:

    실패요약 = {
        "코드버전": 코드버전,
        "실행모드": 실행모드,
        "검사성공환자수": 0,
        "검사오류환자수": len(오류기록),
        "기술적조건충족": False,
        "최종학습영역승인": False,
        "종합판정": "HOLD_MODEL_EXECUTION",
    }

    JSON저장(
        실패요약,
        저장폴더 /
        "13_최종검증요약.json"
    )

    raise RuntimeError(
        "성공한 환자 없음. "
        "처리오류 및 추론 로그를 확인하세요."
    )

환자DF = pd.DataFrame([
    x["요약"]
    for x in 전체결과
])

비교DF = pd.DataFrame([
    row

    for x in 전체결과

    for row in x["비교"]
])

단면DF = pd.DataFrame([
    row

    for x in 전체결과

    for row in x["단면"]
])

구역DF = pd.DataFrame([
    row

    for x in 전체결과

    for row in x["구역"]
])

마스크DF = pd.DataFrame([
    x["마스크"]
    for x in 전체결과
])

수동QCDF = pd.DataFrame([
    x["수동QC"]
    for x in 전체결과
])

CSV저장(
    환자DF,
    "04_환자별_검사결과.csv"
)

CSV저장(
    비교DF,
    "06_분석후보별_정량비교.csv"
)

CSV저장(
    구역DF,
    "07_상하부구역별_포함률비교.csv"
)

CSV저장(
    단면DF,
    "08_단면별_연속성검사.csv"
)

CSV저장(
    수동QCDF,
    "09_수동QC기록표.csv"
)

CSV저장(
    마스크DF,
    "10_신규마스크_저장경로.csv"
)

CSV저장(
    영상접근기록,
    "11_실제영상접근기록.csv"
)


# =============================================================================
# 20. 입력 자료 변경 확인
# =============================================================================

변경기록 = []

for 경로, row in (
    입력자료기록.items()
):

    stat = Path(경로).stat()

    if (
        stat.st_size
        != row["파일크기_bytes"]

        or stat.st_mtime_ns
        != row["수정시간_ns"]
    ):

        변경기록.append({
            "경로": 경로,
            "변경종류": "INPUT_STAT_CHANGED",
        })

CSV저장(
    pd.DataFrame(
        변경기록,

        columns=[
            "경로",
            "변경종류",
        ]
    ),

    "12_입력자료변경검사.csv"
)


# =============================================================================
# 21. 모델 가중치 재현성 기록
# =============================================================================

# fast 모드에서 읽는 가중치 1개와 해당 모델 설정 파일을 기록합니다.
가중치기록 = []
for 이름 in 가중치MD5:
    경로 = 가중치폴더 / 이름
    if 파일MD5(경로) != 가중치MD5[이름]:
        raise RuntimeError(f"실행 중 가중치 파일이 변경됐습니다. {경로}")
    가중치기록.append({
        "경로": str(경로),
        "파일크기_bytes": 경로.stat().st_size,
        "SHA256": SHA256(경로),
        "실제추론사용확정": True,
    })

CSV저장(
    pd.DataFrame(
        가중치기록,

        columns=[
            "경로",
            "파일크기_bytes",
            "SHA256",
            "실제추론사용확정",
        ]
    ),

    "14_모델가중치_후보재현성기록.csv"
)


# =============================================================================
# 22. 후보별 전체 요약
# =============================================================================

종합DF = (
    비교DF
    .groupby(
        "후보종류"
    )
    .agg(
        환자수=(
            "환자",
            "nunique"
        ),

        평균부피_mL=(
            "후보부피_mL",
            "mean"
        ),

        평균동맥Atlas포함률_pct=(
            "동맥Atlas포함률_pct",
            "mean"
        ),

        최소동맥Atlas포함률_pct=(
            "동맥Atlas포함률_pct",
            "min"
        ),

        평균Brainnetome포함률_pct=(
            "Brainnetome포함률_pct",
            "mean"
        ),

        평균최대연결요소비율_pct=(
            "최대연결요소비율_pct",
            "mean"
        ),

        내부빈단면발생환자수=(
            "내부빈단면수",
            lambda x: int((x > 0).sum())
        ),

        평균HU250이상비율_pct=(
            "HU250이상비율_pct",
            "mean"
        ),
    )
    .reset_index()
)

CSV저장(
    종합DF,
    "15_후보별_종합비교.csv"
)

구역요약 = (
    구역DF
    .groupby([
        "후보종류",
        "상하구역",
    ])
    .agg(
        환자수=(
            "환자",
            "nunique"
        ),

        평균Atlas포함률_pct=(
            "Atlas포함률_pct",
            "mean"
        ),

        평균Atlas누락부피_mL=(
            "Atlas누락부피_mL",
            "mean"
        ),
    )
    .reset_index()
)

CSV저장(
    구역요약,
    "16_상하부구역별_종합요약.csv"
)


# =============================================================================
# 23. 진행 조건 검증
# =============================================================================

성공환자 = set(
    환자DF["환자"]
)

접근환자 = {
    r["환자"]
    for r in 영상접근기록
}

보관군접근수 = len(
    접근환자 & 보관군
)

허용외접근수 = len(
    접근환자 - set(실행환자)
)

기대환자수 = len(
    실행환자
)

마스크존재 = all(
    Path(p).is_file()

    for p in 마스크DF[
        "신규마스크경로"
    ]
)

마스크해시일치 = all(
    SHA256(
        r["신규마스크경로"]
    )
    ==
    r["신규마스크SHA256"]

    for r in 마스크DF.to_dict(
        "records"
    )
)

조건 = [
    {
        "검증조건": "실행대상전원성공",
        "충족": (
            성공환자 == set(실행환자)
        ),
        "필수": True,
    },

    {
        "검증조건": "처리오류없음",
        "충족": len(오류기록) == 0,
        "필수": True,
    },

    {
        "검증조건": "신규마스크격자일치",
        "충족": bool(
            환자DF["CT격자일치"].all()
        ),
        "필수": True,
    },

    {
        "검증조건": "신규마스크저장완료",
        "충족": (
            len(마스크DF) == 기대환자수

            and 마스크존재

            and 마스크해시일치
        ),
        "필수": True,
    },

    {
        "검증조건": "후보비교행수일치",
        "충족": (
            len(비교DF)
            == 기대환자수 * 4
        ),
        "필수": True,
    },

    {
        "검증조건": "QC이미지개수일치",
        "충족": (
            int(
                환자DF[
                    "QC이미지수"
                ].sum()
            )
            == 기대환자수 * 3
        ),
        "필수": True,
    },

    {
        "검증조건": "보관군접근없음",
        "충족": 보관군접근수 == 0,
        "필수": True,
    },

    {
        "검증조건": "허용외환자접근없음",
        "충족": 허용외접근수 == 0,
        "필수": True,
    },

    {
        "검증조건": "입력자료변경없음",
        "충족": len(변경기록) == 0,
        "필수": True,
    },

    {
        "검증조건": "사전학습자료계보확정",
        "충족": False,
        "필수": False,
    },

    {
        "검증조건": "실제사용가중치확정",
        "충족": len(가중치기록) == len(가중치MD5),
        "필수": False,
    },

    {
        "검증조건": "신규마스크수동QC완료",
        "충족": False,
        "필수": False,
    },

    {
        "검증조건": "실제뇌분할정확도확정",
        "충족": False,
        "필수": False,
    },
]

for row in 조건:

    row["판정"] = (
        "PASS"

        if row["충족"]

        else (
            "FAIL"
            if row["필수"]
            else "REVIEW"
        )
    )

기술적조건충족 = all(
    row["충족"]

    for row in 조건

    if row["필수"]
)

CSV저장(
    조건,
    "17_후속단계_진행조건검증.csv"
)


# =============================================================================
# 24. 후속 연구 정책
# =============================================================================

후속정책 = {
    "연구단계": "27-90B",

    "실행모드": 실행모드,

    "환자분할유지": True,

    "기존연구결과보존": True,

    "외부모델": {
        "이름": "HD-CTBET",

        "신규학습": False,

        "추론입력": ["NCCT"],

        "학습데이터중복확인완료": False,

        "실제사용가중치확정": len(가중치기록) == len(가중치MD5),
    },

    "brain_domain": {
        "Atlas기반강제제한": False,

        "CTP촬영범위기반강제제한": False,

        "DWI정답기반후보수정": False,

        "신규마스크최종확정": False,
    },

    "perfusion_domain": {
        "brain_domain과독립관리": True,

        "실제관측범위확정": False,

        "관류전처리정책확정": False,
    },

    "PILOT": {
        "기술적실행완료": (
            기술적조건충족
            and 실행모드 == "PILOT"
        ),

        "수동QC필요": True,

        "자동FULL전환금지": True,
    },

    "STEP27_90C": {
        "즉시실행승인": False,

        "전체개발군마스크생성필요": True,

        "가중치및학습계보확인필요": True,

        "수동QC완료필요": True,
    },

    "최종학습영역승인": False,

    "환자자동제외": False,

    "팀원데이터통합": False,

    "팀원모델통합": False,
}

JSON저장(
    후속정책,

    저장폴더 /
    "18_후속전처리정책.json"
)


# =============================================================================
# 25. 최종 검증 요약
# =============================================================================

최종요약 = {
    "코드버전": 코드버전,

    "실행모드": 실행모드,

    "모델": "HD-CTBET",

    "개발군수": len(개발군),

    "보관군수": len(보관군),

    "실행대상환자수": 기대환자수,

    "검사성공환자수": len(
        성공환자
    ),

    "검사오류환자수": len(
        오류기록
    ),

    "기존후보평균부피_mL": 숫자(
        환자DF[
            "기존250부피_mL"
        ].mean()
    ),

    "신규후보평균부피_mL": 숫자(
        환자DF[
            "신규후보부피_mL"
        ].mean()
    ),

    "기존평균동맥Atlas포함률_pct": 숫자(
        환자DF[
            "기존250동맥Atlas포함률_pct"
        ].mean()
    ),

    "신규평균동맥Atlas포함률_pct": 숫자(
        환자DF[
            "신규동맥Atlas포함률_pct"
        ].mean()
    ),

    "평균Atlas포함률변화_pctp": 숫자(
        환자DF[
            "동맥Atlas포함률차이_pctp"
        ].mean()
    ),

    "신규Atlas포함률증가환자수": int(
        (
            환자DF[
                "동맥Atlas포함률차이_pctp"
            ] > 0
        ).sum()
    ),

    "신규내부빈단면발생환자수": int(
        (
            환자DF[
                "신규내부빈단면수"
            ] > 0
        ).sum()
    ),

    "품질경고환자수": int(
        (
            환자DF[
                "품질경고수"
            ] > 0
        ).sum()
    ),

    "생성마스크수": len(
        마스크DF
    ),

    "QC이미지수": int(
        환자DF[
            "QC이미지수"
        ].sum()
    ),

    "가중치후보파일수": len(
        가중치기록
    ),

    "실제사용가중치확정": len(가중치기록) == len(가중치MD5),

    "사전학습자료계보확정": False,

    "수동QC완료환자수": 0,

    "보관군영상접근수": (
        보관군접근수
    ),

    "허용외환자접근수": (
        허용외접근수
    ),

    "최종병변정답사용": False,

    "DWI영상사용": False,

    "ADC영상사용": False,

    "관류지도모델입력사용": False,

    "Atlas모델입력사용": False,

    "입력자료변경수": len(
        변경기록
    ),

    "환자자동제외수": 0,

    "신규모델학습": False,

    "팀원모델통합": False,

    "기술적조건충족": (
        기술적조건충족
    ),

    "실제뇌분할정확도확정": False,

    "최종학습영역승인": False,

    "STEP27_90C실행승인": False,

    "종합판정": (
        "PASS_EXECUTION_REVIEW_QC"

        if 기술적조건충족

        else "HOLD"
    ),
}

JSON저장(
    최종요약,

    저장폴더 /
    "13_최종검증요약.json"
)


# =============================================================================
# 26. 최종 출력
# =============================================================================

print("\n" + "=" * 90)
print("환자별 뇌 분석 영역 비교")
print("=" * 90)

print(
    환자DF[[
        "환자",

        "기존250부피_mL",

        "신규후보부피_mL",

        "기존250동맥Atlas포함률_pct",

        "신규동맥Atlas포함률_pct",

        "동맥Atlas포함률차이_pctp",

        "신규내부빈단면수",

        "품질경고수",
    ]].round(5).to_string(
        index=False
    )
)

print("\n" + "=" * 90)
print("후보별 비교 요약")
print("=" * 90)

print(
    종합DF.round(5).to_string(
        index=False
    )
)

print("\n" + "=" * 90)
print("상하부 영역 비교")
print("=" * 90)

print(
    구역요약.round(5).to_string(
        index=False
    )
)

print("\n" + "=" * 90)
print("27-90B 최종 요약")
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
    "\n주의 1: HD-CTBET 결과는 "
    "신규 뇌 분석 후보입니다."
)

print(
    "주의 2: 높은 Atlas 포함률이 "
    "뇌 분할 정확도를 보장하지 않습니다."
)

print(
    "주의 3: 신규 후보를 "
    "임의로 후처리하거나 "
    "최대 연결요소로 강제 제한하지 않았습니다."
)

print(
    "주의 4: 외부 모델의 학습 데이터와 "
    "실제 사용 가중치의 계보 확인이 필요합니다."
)

print(
    "주의 5: 수동 QC 승인 전까지 "
    "최종 학습 영역으로 사용할 수 없습니다."
)

print(
    "주의 6: 보관군과 "
    "최종 병변 정답은 사용하지 않았습니다."
)

if not 기술적조건충족:

    raise RuntimeError(
        "STEP 27-90B 기술적 실행 조건 미충족"
    )

