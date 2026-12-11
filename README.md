<div align="center">
  <img src="docs/readme_assets/viabrain_transparent.png" alt="VIABRAIN team logo" height="105" />
  <img src="docs/readme_assets/brainnova_transparent.png" alt="BrainNova project logo" height="105" />

# BrainNova

### 급성 허혈성 뇌졸중에서 재관류 관련 시간 변화에 따른 뇌 조직 위험 분석

**Time-conditioned Brain Tissue Risk Analysis · VIABRAIN**

건양대학교 의료IT공학과 3-2 융합설계 프로젝트

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)
![PySide6](https://img.shields.io/badge/PySide6-Desktop%20UI-258759)
![Status](https://img.shields.io/badge/Scope-Research%20Only-475569)

</div>

> **연구용 프로토타입입니다.** 본 시스템의 위험 점수는 임상적으로 검증된 경색 확률이나 치료 효과가 아닙니다. 환자 진단, 재관류 치료 여부 결정 및 예후 판단에 사용할 수 없습니다.

## 목차

- [프로젝트 소개](#1-프로젝트-소개)
- [시스템 아키텍처](#2-시스템-아키텍처)
- [데이터 구성](#3-데이터-구성)
- [의료영상 전처리](#4-의료영상-전처리)
- [모델 설계 및 학습](#5-모델-설계-및-학습)
- [독립 성능 평가](#6-독립-성능-평가)
- [시간 조건 및 ROI 분석](#7-시간-조건-및-roi-분석)
- [사용자 인터페이스](#8-사용자-인터페이스)
- [실행 환경 및 사용 방법](#9-실행-환경-및-사용-방법)
- [재현성 및 개발 기록](#10-재현성-및-개발-기록)
- [한계 및 향후 연구](#11-한계-및-향후-연구)
- [연구팀 및 참고 자료](#12-연구팀-및-참고-자료)
- [연구에 사용한 수식 상세 정리](#13-연구에-사용한-수식-상세-정리)

## 1. 프로젝트 소개

급성 허혈성 뇌졸중(Acute Ischemic Stroke, AIS)은 뇌혈관 폐색으로 인해 뇌 조직에 충분한 혈류가 공급되지 않는 질환입니다. 재관류 관련 시간은 중요한 변수이지만, 동일한 시간 조건에서도 초기 혈관 상태와 관류 특성, 병변의 공간적 분포는 환자마다 다릅니다.

BrainNova는 초기 NCCT, CTA, CTP와 임상 정보를 통합해 향후 뇌경색 영역의 위험 점수를 예측하고, **같은 환자의 시간 조건을 변경할 때 동결 모델의 공간적 위험 점수가 어떻게 변화하는지** 분석하는 연구 시스템입니다. 기존 병변을 분할하는 작업과 달리 추적 영상의 최종 경색을 예측하는 문제를 다룹니다.

### 연구 목표

- 서로 다른 초기 의료영상의 공간 정보를 검증하고 통합합니다.
- 3D Residual U-Net을 이용하여 복셀 단위 영상 특징과 위험 점수를 추출합니다.
- NIHSS와 재관류 관련 시간 정보를 결합해 시간 조건부 위험 점수를 계산합니다.
- Atlas 기반 관심영역(ROI)별 평균 위험 변화량과 시간 민감도를 비교합니다.
- 2D 의료영상, 3D 시각화, 시간 선택 및 ROI 통계를 데스크톱 UI에서 연동합니다.

## 2. 시스템 아키텍처

![BrainNova 시스템 아키텍처](docs/readme_assets/architecture.png)

*전체 연구 흐름을 나타낸 개념 아키텍처입니다. 추적 병변 마스크는 학습과 평가에만 이용되며, 시간 조건 분석의 입력으로 사용하지 않습니다.*

| 계층 | 구성 | 주요 역할 |
|---|---|---|
| 데이터 | ISLES’24, 초기 영상, NIHSS, 시간 기록 | 환자별 입력 구성 |
| 전처리 | NCCT 기준 격자, HD-CTBET, CTP 관측 영역 | 영상 공간 검증 및 유효성 관리 |
| 모델 | FROZEN_V31, IMAGE_HEAD, TIME_HEAD | 영상 기반 및 시간 조건부 위험 점수 |
| 분석 | 시간별 위험 지도, Atlas ROI, 상대 관류 중첩 | 위험 변화의 공간적·정량적 분석 |
| 표현 | PySide6, PyQtGraph, PyVista/VTK | 2D·3D 시각화 및 상호작용 |

## 3. 데이터 구성

### 3.1 데이터셋 및 입력 변수

ISLES’24 (Ischemic Stroke Lesion Segmentation Challenge) 자료를 이용했습니다. 최종 연구 코호트는 89명입니다. 초기 공개 자료 149명 중 시간 관련 후보군 95명을 구성한 후 원본 시간 역전 3명, 촬영 시간 결측 2명, 공간 단위·관측 범위 미해결 1명을 제외했습니다. 149명에서 95명까지의 전체 선별 조건은 초기 기록을 바탕으로 한 것으로 원본 선별 로그의 추가 확인이 필요합니다.

| 자료 | 분석 역할 |
|---|---|
| NCCT | 초기 뇌 구조, 기준 영상 |
| CTA | 혈관 구조 |
| 4D CTP | 기하학적 촬영 범위와 동적 신호 확인 |
| CBF | 혈류량 특성 |
| CBV | 혈액량 특성 |
| MTT | 평균 통과시간 특성 |
| Tmax | 관류 지연 특성 |
| LVO mask | 대혈관 폐색 위치 관련 특징 |
| NIHSS | 초기 신경학적 중증도 |
| 시간 기록 | 영상 촬영부터 마지막 혈관조영/재개통 관련 기록까지의 대리 시간 |
| 추적 병변 마스크 | 감독학습 정답 및 동결 모델 평가에만 사용 |

시간 변수는 정확한 발병-재관류 시간이나 실제 혈류 회복 시각과 동일하지 않습니다.

### 3.2 환자 단위 데이터 분할

| 구분 | 환자 수 | 목적 |
|---|---:|---|
| Train | 46 | 모델 학습 및 정규화 통계 산출 |
| Inner | 10 | 모델 선택 및 개발 |
| Outer | 15 | 개발 단계의 별도 성능 평가 |
| Holdout | 18 | 최종 독립 성능 평가 |
| 합계 | **89** | 환자 단위 분할 |

Development 71명(Train + Inner + Outer)과 Holdout 18명을 구분했습니다. 초기 개발 단계(STEP27-98)는 개발군 71명의 환자 단위 5-Fold OOF 평가를 수행한 것으로 인계 기록에 남아 있습니다. 최종 3D Residual U-Net은 고정 Train/Inner/Outer 분할로 학습한 단일 모델이며, 최종 모델 자체의 5회 교차검증 결과와 혼용하지 않습니다. 기존 개발 OOF 결과와 최종 Outer 평가 결과를 혼용하지 않습니다. 최종 가중치와 임계값을 동결한 뒤 UI 분석 단계에서는 정답 재접근, 재학습 및 독립 성능 재평가를 수행하지 않는 정책을 적용했습니다.

## 4. 의료영상 전처리

### 4.1 공간 격자 검증

NCCT를 기준으로 정합된 CTA 및 관류 지도의 배열 크기(Shape), 복셀 간격(Spacing), 방향(Orientation), Affine 정보를 비교했습니다. 모든 환자의 원본 영상을 동일한 배열 크기로 강제 변환하는 것이 아니라 동일 환자의 영상들이 같은 공간 격자를 사용하는지 검사합니다.

Affine은 복셀 좌표를 물리 공간 좌표로 변환하는 4×4 행렬입니다. 예를 들어 한 환자의 NCCT 배열은 512 × 602 × 65, 복셀 간격은 약 0.46875 × 0.46875 × 2.0 mm이며, 환자별 촬영 조건은 다를 수 있습니다. 격자 일치는 해부학적 정합 정확도를 완전히 보장하지 않습니다.

### 4.2 뇌 영역 추출 및 관류 유효성

사전 학습된 HD-CTBET으로 NCCT에서 이진 뇌 마스크를 생성합니다. CPU fast 모드, TTA 및 추가 후처리 비활성화 설정을 사용한 전처리 복구 코드가 확인됩니다. 자세한 수식과 검증 기준은 13절을 참조합니다. 기하학적 촬영 범위와 4D CTP 시간축의 유한값 및 변화량을 검사하여 관류 관측 후보를 정의합니다.

$$M_{obs}=M_{brain}\cap M_{geometry}\cap M_{dynamic}$$

각 관류 지도는 유한값 여부, 특수값 및 분포 유효성 등을 추가 검사합니다. 관류 정보 미확인 영역을 정상 조직과 구분하며, 모든 0 또는 음수 값을 일괄 제거하지 않습니다.

### 4.3 영상 정규화

Train 46명에서만 산출한 통계를 이용합니다. 정규화 통계는 이후 평가군에 다시 적합하지 않습니다.

$$X_{norm}=\frac{\operatorname{clip}(X,L,U)-\mu}{\sigma}$$

| 영상 | 하한 | 상한 | 평균 | 표준편차 |
|---|---:|---:|---:|---:|
| NCCT | 0 | 80 | 30.6671 | 15.9602 |
| CTA | 0 | 90 | 45.9537 | 21.5903 |
| CBF | 0.000001 | 164.75 | 21.4411 | 23.6463 |
| CBV | -8.640625 | 39.03125 | 4.5549 | 5.8452 |
| MTT | -65.25 | 28.875 | 11.1918 | 11.2404 |
| Tmax | -30 | 24.15625 | 2.1792 | 7.6319 |

관류값의 물리적 단위는 근거가 충분하지 않아 임상 기준으로 해석하지 않습니다.

### 4.4 상대 관류 특징

환자 내 유효 관류값의 분포를 기준으로 CBF·CBV는 하위 15% 방향, MTT·Tmax는 상위 15% 방향의 엄격한 백분위 조건을 사용합니다.

$$R(v)=\frac{N_{abnormal}(v)}{N_{valid}(v)}$$

유효 관류 지표가 없는 복셀은 별도로 처리합니다. 이 기준은 임상 Core/Penumbra 분류나 정상 대비 rCBF 기준과 동일하지 않습니다.

## 5. 모델 설계 및 학습

### 5.1 3D Residual U-Net을 사용한 이유

뇌경색 예측은 개별 CT 슬라이스가 아닌 입체적인 뇌 구조와 주변 조직의 정보를 고려해야 하는 문제입니다.

| 구성 | 선택 이유 |
|---|---|
| 3D Convolution | 인접 슬라이스 사이의 연속성 및 공간적 문맥 반영 |
| Encoder | 다양한 해상도에서 영상 특징 추출 |
| Decoder | 공간 해상도를 복원하여 복셀 단위 점수 산출 |
| U-Net Skip Connection | 인코더의 세부 위치 정보를 디코더에 전달 |
| Residual Block | 잔차 연결로 특징 및 기울기 전달을 보조 |
| Window/Patch 기반 처리 | 전체 3D CT 처리의 메모리 부담 완화 |

Residual Block의 일반적인 표현은 $y=F(x)+x$이며 입력과 출력 차원이 다를 때 투영 연결을 사용할 수 있습니다. U-Net의 인코더-디코더 연결과 블록 내부 잔차 연결은 서로 다른 구조입니다. 위 설명은 아키텍처 선정 근거이며, 2D 모델 대비 우수성을 입증한 비교 실험 결과는 아닙니다.

### 5.2 최종 모델 구성

| 모델 | 구성 | 고정 임계값 |
|---|---|---:|
| FROZEN_V31 | 3D windowed residual U-Net 기반 영상 모델 | 0.30 |
| IMAGE_HEAD | 동결 영상 출력 및 관류·NIHSS 특징을 결합한 15차원 head | 0.15 |
| TIME_HEAD | 15개 기반 특징 + 시간 관련 특징 3개를 결합한 18차원 head | 0.15 |

최종 영상 모델의 개발 기록: 입력 16채널, batch size 2, 환자당 12개 patch, 30 epoch 학습, best epoch 25. 정확한 손실 함수·옵티마이저·augmentation 상세는 원본 학습 코드 확인 전 단정하지 않습니다.

### 5.3 시간 조건부 위험 점수

TIME_HEAD는 표준화 시간과 영상 logit 및 상대 관류 특징의 상호작용을 이용합니다.

$$t_s=\frac{t-133.436231884058}{76.36796766471439}$$

$$p(v,t)=\sigma\left(a(v)+s(v)(t-\mu_t)\right),\qquad \sigma(x)=\frac{1}{1+e^{-x}}$$

$$s(v)=\frac{w_{16}+w_{17}z(v)+w_{18}r(v)}{\sigma_t}$$

여기서 $z(v)$는 동결 영상 logit, $r(v)$는 동결 모델에 사용된 상대 관류 특징, $a(v)$는 학습군 평균 시간에서의 logit, $s(v)$는 복셀별 분당 logit 변화율입니다. 시간 항의 실제 동결 계수는 각각 약 0.147640, -0.001299, -0.122421입니다.

저장된 logit 및 기울기 지도를 이용해 시간 조건만 변경합니다. 새로운 영상 모델 학습이나 반복 추론 없이 연구 시나리오를 계산할 수 있습니다.

## 6. 독립 성능 평가

![Outer 및 Holdout 평가 지표](docs/readme_assets/01_independent_metrics.png)

| 평가군 | 모델 | AUROC ↑ | AP ↑ | Dice ↑ | Brier ↓ |
|---|---|---:|---:|---:|---:|
| Outer (15) | FROZEN_V31 | 0.7672 | 0.1556 | 0.1555 | 0.01724 |
| Outer (15) | IMAGE_HEAD | 0.7713 | 0.1554 | 0.1442 | 0.01491 |
| Outer (15) | TIME_HEAD | 0.7702 | 0.1552 | 0.1445 | 0.01477 |
| Holdout (18) | FROZEN_V31 | 0.8378 | 0.1909 | 0.1769 | 0.02584 |
| Holdout (18) | IMAGE_HEAD | 0.8421 | 0.1898 | 0.1682 | 0.01913 |
| Holdout (18) | **TIME_HEAD** | **0.8431** | 0.1900 | 0.1681 | **0.01898** |

Holdout TIME_HEAD의 lesion-F1은 0.03577, 평균 AVD는 28.038 mL입니다. Dice는 0.1681(95% CI 약 0.0726–0.2857)로 낮고, 병변 탐지 및 위치·크기 예측에 개선이 필요합니다. IMAGE_HEAD 대비 AUROC +0.000957, Brier -0.000143으로 변화는 작으며 Dice 개선은 확인되지 않았습니다. Outer에서는 시간 추가에 따른 AUROC 향상도 나타나지 않았습니다.

AUROC는 위험 점수의 상대적인 순위 구분 능력이며, Dice는 공간 중첩 정도를 의미합니다. 높은 AUROC가 높은 분할 정확도 또는 임상 활용 가능성을 보장하지 않습니다.

$$Dice=\frac{2TP}{2TP+FP+FN},\qquad Brier=\frac{1}{N}\sum_i(p_i-y_i)^2$$

본 연구는 최종 경색을 초기 영상에서 예측하는 문제이므로 기존 DWI 병변 분할과 평가 목적이 다릅니다. 다만 과제 난이도 자체가 낮은 성능을 정당화하지는 않습니다.

## 7. 시간 조건 및 ROI 분석

### 7.1 고정 시간 시나리오

60, 90, 120, 180, 240, 300, 360, 420분의 고정 시간 조건을 분석했습니다. 동결 모델의 고정 임계값 0.15를 이용해 위험 영역을 정의합니다.

$$M(v,t)=\mathbf{1}[p(v,t)\ge 0.15]$$

$$V(t)=\frac{|\det(A_{3\times3})|}{1000}\sum_v M(v,t)$$

위험 부피는 임계값 이상인 모델 점수 영역의 부피(mL)이며 실제 경색 부피가 아닙니다.

![고정 시간별 위험 점수와 부피](docs/readme_assets/02_global_time_curves.png)

### 7.2 실제 기록 시간 기준 분석

$$t_{scenario}=t_{recorded}+\Delta t$$

기술 검증이 확인된 STEP20A–20E에서는 -60, -30, -15, 0, +15, +30, +60분을 적용했습니다. 동결 학습 시간 범위(약 48.97–429.73분)를 벗어나는 조건 및 빈 LVO 예외 환자는 해당 분석에서 제한합니다. 학습 범위 내에서도 Holdout 관측 시간 범위 밖의 조건은 주의가 필요합니다.

같은 7개 조건을 모두 분석할 수 있는 환자 9명의 평균 위험 부피 결과입니다.

| 기록 시간 대비 | 평균 위험 부피 (mL) | 기준 대비 변화 (mL) |
|---|---:|---:|
| -60분 | 46.14 | -3.49 |
| -30분 | 47.84 | -1.79 |
| -15분 | 48.72 | -0.92 |
| 0분 | 49.64 | 0.00 |
| +15분 | 50.59 | +0.95 |
| +30분 | 51.57 | +1.94 |
| +60분 | 53.59 | +3.95 |

위 수치는 동일 환자 9명의 탐색적 모델 시나리오 결과입니다. 실제로 더 빨리 치료받았을 때 보존되는 조직량이나 치료 지연으로 인한 손상량으로 해석할 수 없습니다. +120분 확장 코드는 후속 개발되었으나 이 문서 작성 시점에는 실제 Windows 실행 결과 및 수동 검증이 확보되지 않아 위 결과에 포함하지 않았습니다.

### 7.3 위험 영역 변화 및 관류 중첩

기록 시간 위험 영역을 $B$, 시나리오 위험 영역을 $T$라고 할 때 유지 영역 $B\cap T$, 제외 영역 $B\setminus T$, 추가 영역 $T\setminus B$를 구분합니다. 변화 영역과 상대 관류 이상 영역의 중첩도 계산합니다.

9명 동일 환자군에서 -60분 시 평균 제외 영역은 3.49mL이며 상대 관류 이상 중첩은 2.47mL였습니다. +60분 시 평균 추가 영역은 3.95mL이며 중첩은 2.70mL였습니다. 관류 특징이 모델 입력에 포함되므로 중첩은 독립적 임상 검증에 해당하지 않습니다.

### 7.4 Atlas ROI 시간 민감도

Brainnetome Atlas 기반 좌우 기저핵, 측두엽, 두정엽, 후두엽과 별도 혈관 Atlas 수치 라벨 4·14를 탐색적으로 분석합니다.

$$\bar p_R(t)=\frac{1}{|R|}\sum_{v\in R}p(v,t)$$

$$S_R(t)=\frac{1}{|R|}\sum_{v\in R}60s(v)p(v,t)(1-p(v,t))$$

평균 점수 변화량과 120분에서의 시간당 변화율을 구합니다. 고정 시간 분석에서는 두정엽 후보 영역의 평균 위험 변화가 상대적으로 컸습니다. 이는 모델 내 변화율이며 실제 뇌 조직의 생물학적 취약성 순위를 입증하지 않습니다.

![ROI별 시간 민감도 — 탐색적 후보](docs/readme_assets/03_roi_sensitivity_provisional.png)

Atlas의 환자별 해부학적 정합 및 혈관 라벨의 MCA 대응은 완전히 확인되지 않았습니다. 기존 그래프의 MCA candidate 표기는 잠정 라벨에 해당합니다.

## 8. 사용자 인터페이스

BrainNova는 웹 서비스가 아닌 Windows 기반 데스크톱 연구용 프로그램입니다.

### 8.1 2D·3D 영상 및 고정 시간 분석 화면

| 60분 조건 | 420분 조건 |
|---|---|
| ![60분 UI](docs/readme_assets/ui_fixed_-60min.png) | ![420분 UI](docs/readme_assets/ui_fixed_+30min.png) |

*실제 기존 UI 실행 캡처입니다. 최신 상대 시간 UI 전체 화면을 재현한 이미지가 아닙니다.*

![고정 시간 비교](docs/readme_assets/fixed_time_comparison.png)

### 8.2 환자별 기록 시간 선택

<img src="docs/readme_assets/ui_relative_v7_controls.png" alt="v7 상대 시간 버튼과 슬라이더 실제 캡처" width="360" />

*실제 v7 시간 선택부 캡처: -60~+60분. +120분 버전 검증 전 화면입니다.*

주요 기능:

- 개발군 71명과 독립 평가군 18명 선택; 최신 상대 시간 분석은 Holdout에 한정합니다.
- NCCT, CTA 및 관류 영상 선택, 축상면·관상면·시상면 조회.
- 2D/3D 위험 지도 및 ROI 표시, 시간 선택 버튼·슬라이더·자동 재생.
- 주황: 위험 유지, 파랑: 위험 제외, 빨강: 위험 추가, 회색 계열: 유효 관류값 없음, 청록 윤곽: 잠정 ROI.
- 위험 부피, 관류 중첩, ROI별 요약 및 변화 그래프 표시.
- 범위 밖의 시나리오와 빈 LVO 예외의 분석 제한.

## 9. 실행 환경 및 사용 방법

| 구분 | 환경 |
|---|---|
| OS | Windows |
| 모델 개발 | Python, PyTorch 2.11.0+cu128, CUDA 12.8 (개발 환경 기록) |
| GPU | NVIDIA RTX 5060 8GB |
| 영상 처리 | NumPy, NiBabel, SciPy, HD-CTBET |
| UI | PySide6 6.12.1, PyQtGraph 0.14.0, PyVista 0.49.3, PyVistaQt 0.14.1, VTK 9.7.2 |
| 평가 | Panoptica 2.1.7 및 수치 평가 코드 |

### 실행 전 준비

1. 연구 데이터 이용 권한을 확보하고 ISLES’24 원본 자료 및 동결 산출물을 준비합니다.
2. 기존 모델 가중치, 영상 마스크, 시간 지도, UI manifest 및 의존 UI 소스를 로컬에서 준비합니다.
3. 각 코드에 설정된 로컬 데이터 경로와 Python 가상환경을 확인합니다.
4. 동결 산출물과 연결된 UI 진입 파일을 해당 환경에서 실행합니다.

```powershell
# 연구용 UI 실행 예시: 실제 경로로 바꿔 사용
& "<UI 가상환경>\Scripts\python.exe" -X utf8 "<동결 UI 결과 폴더>\main_time_final_project_v7.py"
```

현재 문서는 연구 기록 및 재현 절차를 설명합니다. 저장소 원격 파일 구조와 실행 가능 여부를 새로 확인하지 못했으므로 `git clone`만으로 실행할 수 있다고 보장하지 않습니다. 원본 의료영상, 가중치 및 모든 분석 산출물이 공개 저장소에 포함된다는 의미도 아닙니다.

## 10. 재현성 및 개발 기록

| 단계 | 주요 작업 |
|---|---|
| 27-89B / 90B / 90C | CTP 관측 영역 및 HD-CTBET 기반 유효성 재구성 |
| 27-103-13 v3.1 / 14 | 최종 3D 영상 모델 및 두 head 학습·동결 |
| 15 / 15A / 15B | Outer 평가, Holdout 전처리 복원 및 최종 평가 |
| 16 | 18명 공간-시간 지도 306개 생성, 기존 결과 재현 검사 |
| 17 / 17A | ROI 시간 분석 및 Atlas 정합 근거 감사 |
| 18 / 19A | 동결 결과 JSON 통합 및 읽기 전용 UI 연동 |
| 20A | 상대 시간 분석: 유효 시나리오 109개 |
| 20B / 20C-R / 20D-R | 관류 단위 근거 감사, 상대 관류 분류 및 공간 중첩 |
| 20E | ROI 1,199행과 UI 통합, 기술 smoke test 통과 |
| 20E-v7 | 기존 UI 레이아웃·시간 버튼 복원, 기술 검증 통과 보고 |

최종 가중치, 환자 분할, 임계값, 입력 파일 및 산출물의 SHA256을 이용해 변경 여부를 검증합니다. 최종 연구 UI는 저장된 동결 결과를 조회하는 방식으로 구성했습니다. 기술 smoke test의 성공과 임상 성능·사용성 검증은 서로 구분합니다.

## 11. 한계 및 향후 연구

| 한계 | 개선 방향 |
|---|---|
| 낮은 Dice와 lesion-F1 | 병변 불균형과 소병변 탐지 개선, 더 큰 독립 코호트 검증 |
| 적은 학습 환자 수 | 추가 다기관 자료 및 외부 평가 |
| 시간 변수의 대리값 사용 | 임상 기록의 정확한 시간 정의와 관측 검증 |
| 상대 관류 특징 | 물리 단위·참조 영역 확인 후 임상 관류 기준 검증 |
| Atlas 해부학 정합 미확인 | 변환 경로 및 라벨 의미의 정량적·시각적 검증 |
| 탐색적 시간 시나리오 | 인과 추론 및 임상적 효과 검증과 분리하여 연구 |
| 로컬 경로 의존성 | 경로 설정 외부화 및 실행 환경 패키징 |

본 프로젝트는 시간 조건별 위험 변화와 해부학적 영역의 차이를 시각화하는 연구 파이프라인을 구축했다는 점에 의미가 있습니다. 실제 치료 효과나 조직 보존을 입증한 연구는 아닙니다.

## 12. 연구팀 및 참고 자료

**VIABRAIN · BrainNova** — 건양대학교 의료IT공학과 3-2 융합설계

- 지도교수: 허용도, 한주혁 교수님
- 팀원: 최예진, 박수빈, 임서윤

### 데이터 및 기술 참고 자료

- [ISLES Challenge](https://www.isles-challenge.org/)
- [PyTorch](https://pytorch.org/)
- [NiBabel](https://nipy.org/nibabel/)
- [Qt for Python (PySide6)](https://doc.qt.io/qtforpython-6/)
- [PyVista](https://docs.pyvista.org/)
- [Brainnetome Atlas](https://atlas.brainnetome.org/)

의료영상 및 파생 이미지의 공개·재배포는 해당 데이터셋의 이용 조건을 따릅니다. 저장소에 업로드하기 전에 캡처의 환자 식별 정보 및 데이터 사용 권한을 검토해야 합니다.

## 13. 연구에 사용한 수식 상세 정리

아래 수식은 전처리(27-89B/90B/90C, 15A), 동결 평가 설정(15/15B), 시간 지도(16/20A), ROI(17/20E), 관류 중첩(20C-R/20D-R)의 구현을 중심으로 정리합니다. 모델 구조의 일반 원리와 실제 동결 구현을 구분하며, 임상적 치료 효과를 의미하지 않습니다.

### 13.1 기호 및 공간 좌표

| 기호 | 의미 |
|---|---|
| $v=(i,j,k)$ | NCCT 격자의 복셀 인덱스 |
| $A$ | NIfTI의 4×4 Affine 행렬 |
| $X_m(v)$ | 영상 종류 $m$의 복셀값 |
| $Q_q$ | 해당 분포의 $q$번째 백분위수 |
| $\mathbf{1}[C]$ | 조건 $C$가 참이면 1, 아니면 0 |
| $p(v,t)$ | 시간 조건 $t$에서의 모델 위험 점수 |
| $R$ | 특정 해부학적 ROI 내 복셀 집합 |

**① 복셀 좌표 → 물리 좌표**

$$
\begin{bmatrix}x\\y\\z\\1\end{bmatrix} = A\begin{bmatrix}i\\j\\k\\1\end{bmatrix},\qquad A=\begin{bmatrix}D&\mathbf{b}\\0&1\end{bmatrix}
$$

$D=A_{1:3,1:3}$은 3×3 선형 변환, $\mathbf{b}$는 위치 이동입니다. 복셀 간격은 각 열 벡터의 길이 $d_j=\|D_{:,j}\|_2$로 산출합니다. 방향은 Affine에서 축 방향 코드를 확인합니다. 공간 검증은 동일 환자의 NCCT 기준 배열 크기 및 Affine 일치 여부를 확인하며, 복구 코드에서는 Affine 절대 허용오차 $10^{-4}$, 상대 허용오차 0을 사용합니다.

실제 예시: 0017번 환자의 NCCT 배열은 512×602×65, 간격은 약 0.46875×0.46875×2.0 mm, 원본 방향은 LAS입니다. 다음 행렬은 UI manifest에 기록된 Affine을 소수점 여섯 자리로 표시한 것입니다.

$$
A=\begin{bmatrix}-0.468750&0&0&120.000000\\0&0.444527&-0.634609&-219.874786\\0&0.148737&1.896647&-207.257294\\0&0&0&1\end{bmatrix}
$$

**② CTP 원본 격자 → NCCT 기준 촬영 범위 후보**

$$
T_{\mathrm{ref\to raw}}=A_{\mathrm{CTP}}^{-1}A_{\mathrm{NCCT}}
$$

NCCT 복셀을 원본 CTP의 격자 좌표로 대응시키고, 원본 격자의 1 마스크를 최근접 보간(order=0)으로 투영하여 기하학적 범위 후보 $M_{\mathrm{geometry}}$를 생성합니다. 이 헤더 기반 후보는 실제 조직별 관류 획득을 보장하지 않습니다.

### 13.2 HD-CTBET 및 CTP 유효 영역

**③ 이진 뇌 마스크**

$$
M_{\mathrm{brain}}(v)=\begin{cases}1&\text{HD-CTBET brain region}\\0&\text{outside brain}\end{cases}
$$

사전 학습된 HD-CTBET에 NCCT만 입력합니다. 복구 코드에서는 원본 신호와 Affine을 유지한 float32 NIfTI를 생성하고, 고정 모델 가중치 검증 후 CPU, fast 모드, postprocess=False, do_tta=False, keep_mask=True, mixed_precision=False로 추론합니다. 출력이 비어 있지 않은 이진 마스크이고 NCCT와 동일 격자인지 검증합니다. HD-CTBET 자체의 학습은 수행하지 않습니다.

**④ 동적 CTP 신호 조건**

정합된 4D CTP의 시간 프레임을 $I(v,\tau)$라고 하면,

$$
D_{\mathrm{CTP}}(v)=\max_{\tau}I(v,\tau)-\min_{\tau}I(v,\tau)
$$

$$
M_{\mathrm{dynamic}}(v)=\mathbf{1}[\text{all frames finite}\ \land\ D_{\mathrm{CTP}}(v)>0]
$$

모든 시간 프레임이 유한하고 시간축의 변화량이 양수인 복셀을 동적 신호 후보로 정의합니다.

**⑤ 관류 관측 영역 및 미관측 영역**

$$
M_{\mathrm{obs}}=M_{\mathrm{brain}}\cap M_{\mathrm{geometry}}\cap M_{\mathrm{dynamic}},\qquad M_{\mathrm{unknown}}=M_{\mathrm{brain}}\setminus M_{\mathrm{obs}}
$$

세 조건을 모두 만족하는 뇌 복셀만 관류 관측 후보입니다. 마스크가 0과 1이면 교집합은 세 마스크의 곱과 같습니다. 관측 후보와 개별 관류 지도에서 수치적으로 유효한 영역은 구분합니다.

**⑥ 관류 지도별 수치 유효성**

$$
V_m(v)=\mathbf{1}[v\in M_{\mathrm{obs}}]\cdot\mathbf{1}[\operatorname{isfinite}(X_m(v))]\cdot\mathbf{1}[|X_m(v)|\ne65504]
$$

관류 지도별 유효 복셀이 1,000개 미만이거나 $Q_{99}\le Q_1$인 경우 해당 지도는 평가 불가로 처리합니다. 단순히 값이 0이거나 음수라는 이유로 제외하지 않습니다.

### 13.3 정규화 및 상대 관류 특징

**⑦ Clipping + Z-score**

$$
X'_m(v)=\frac{\min(\max(X_m(v),L_m),U_m)-\mu_m}{\sigma_m}
$$

정규화 계수와 범위는 4.3절의 실제 Train 46명 통계를 사용합니다. 관류 지도의 경우 유효 복셀만 정규화하고 그 외는 0으로 채우되 유효성 마스크를 별도 입력합니다. STEP16은 기존 평가와 동일하게 float16 저장 후 float32로 복원합니다.

**⑧ 환자별 상대 관류 이상 판정**

$$
A_{\mathrm{CBF}}(v)=V_{\mathrm{CBF}}(v)\mathbf{1}[X_{\mathrm{CBF}}(v)<Q_{15}^{\mathrm{CBF}}],\quad A_{\mathrm{CBV}}(v)=V_{\mathrm{CBV}}(v)\mathbf{1}[X_{\mathrm{CBV}}(v)<Q_{15}^{\mathrm{CBV}}]
$$

$$
A_{\mathrm{MTT}}(v)=V_{\mathrm{MTT}}(v)\mathbf{1}[X_{\mathrm{MTT}}(v)>Q_{85}^{\mathrm{MTT}}],\quad A_{\mathrm{Tmax}}(v)=V_{\mathrm{Tmax}}(v)\mathbf{1}[X_{\mathrm{Tmax}}(v)>Q_{85}^{\mathrm{Tmax}}]
$$

백분위수는 환자별 유효값에서 구합니다. 엄격한 부등호를 적용하므로 경계값이 같은 경우 정확히 15%를 강제 선택하지 않습니다. 이 기준은 rCBF 30%, Tmax 6초 등의 임상 기준과 다릅니다.

**⑨ 유효·이상 관류 지도 개수와 비율**

$$
N_{\mathrm{valid}}(v)=\sum_{m\in\mathcal{P}}V_m(v),\quad N_{\mathrm{abnormal}}(v)=\sum_{m\in\mathcal{P}}A_m(v),\quad \mathcal{P}=\{\mathrm{CBF,CBV,MTT,Tmax}\}
$$

$$
R_{\mathrm{raw}}(v)=\begin{cases}\dfrac{N_{\mathrm{abnormal}}(v)}{N_{\mathrm{valid}}(v)}&N_{\mathrm{valid}}(v)>0\\\mathrm{NaN}&N_{\mathrm{valid}}(v)=0\end{cases}
$$

예를 들어 유효한 4개 지도 중 3개에 상대 이상 플래그가 있으면 원시 점수는 0.75입니다. Head에 입력하는 개수 특징은 $c(v)=N_{\mathrm{abnormal}}(v)/4$입니다. 원시 비율과 개수 특징은 같은 변수가 아닙니다.

**⑩ 상대 관류 점수의 robust 정규화**

$$
r(v)=2\frac{\operatorname{clip}(R_{\mathrm{raw}}(v),Q_1,Q_{99})-Q_1}{Q_{99}-Q_1}-1
$$

STEP16의 동결 설정은 `constant_zero`입니다. $Q_{99}=Q_1$이면 0으로 처리하고 관측 영역 밖의 입력도 0으로 채웁니다. 이 정규화 특징과 STEP20C-R의 원시 비율을 혼용하지 않습니다.

**⑪ 상대 관류 분류**

$$
C(v)=\begin{cases}0&v\notin M_{\mathrm{brain}}\\1&v\in M_{\mathrm{brain}},\ N_{\mathrm{valid}}=0\\2&N_{\mathrm{valid}}>0,\ N_{\mathrm{abnormal}}=0\\3&N_{\mathrm{abnormal}}>0\end{cases}
$$

클래스 2는 '상대 이상 플래그 없음'을 의미하며 정상 조직이라고 진단하지 않습니다. 클래스 3은 기존 이상 플래그의 합집합이며 임상적으로 확정된 저관류 조직이 아닙니다.

### 13.4 모델 구조와 동결 Head

**⑫ 3D Convolution / Residual Block (구조의 일반 원리)**

$$
Y_o(v)=b_o+\sum_i\sum_{\delta\in\mathcal{K}}W_{o,i}(\delta)X_i(v+\delta),\qquad y=F(x;W)+x
$$

3D 합성곱은 공간 이웃과 여러 입력 채널을 함께 고려합니다. 잔차 연결은 특징 전달을 보조하고, U-Net skip connection은 인코더와 디코더의 위치 특징을 연결합니다. 이 식은 구조의 일반 표현입니다. 실제 블록별 커널, 활성화, 정확한 학습 손실 및 옵티마이저는 원본 최종 학습 코드 확인 전 확정하지 않습니다.

**⑬ Sigmoid 및 Logit**

$$
\sigma(u)=\frac{1}{1+e^{-u}},\qquad z(v)=\ln\frac{\tilde p(v)}{1-\tilde p(v)},\quad \tilde p(v)=\operatorname{clip}(p_{\mathrm{V31}}(v),10^{-5},1-10^{-5})
$$

동결 영상 모델 점수를 logit으로 변환하여 Head에 사용합니다. 양 끝점 clipping은 로그 계산의 발산을 방지합니다.

**⑭ NIHSS 및 시간 표준화**

$$
n_s=\frac{\mathrm{NIHSS}-13.181818181818182}{5.989419847172866},\qquad t_s=\frac{t-133.436231884058}{76.36796766471439}
$$

NIHSS 결측 시 표준화 입력을 0으로 채우고 결측 플래그 $m_n=1$을 함께 제공합니다. 관측값이 있으면 $m_n=0$입니다. 시간 단위는 분입니다.

**⑮ IMAGE_HEAD / TIME_HEAD 입력 벡터**

$$
\begin{aligned}
\mathbf{x}_{15}(v)=[&z,r,c,M_{\mathrm{obs}},M_{\mathrm{unknown}},\\
&X'_{\mathrm{CBF}},V_{\mathrm{CBF}},X'_{\mathrm{CBV}},V_{\mathrm{CBV}},\\
&X'_{\mathrm{MTT}},V_{\mathrm{MTT}},X'_{\mathrm{Tmax}},V_{\mathrm{Tmax}},n_s,m_n]
\end{aligned}
$$

$$
\mathbf{x}_{18}(v,t)=[\mathbf{x}_{15}(v),t_s,t_s z(v),t_s r(v)]
$$

$$
p_{\mathrm{image}}(v)=\sigma(b_I+\mathbf{w}_I^\top\mathbf{x}_{15}),\qquad p(v,t)=\sigma(b_T+\mathbf{w}_T^\top\mathbf{x}_{18})
$$

15개 기본 입력과 시간 관련 3개 입력은 STEP16의 실제 순서입니다. 두 Head의 계수는 각각 다르게 학습되어 동결되므로 TIME_HEAD의 시간항을 0으로 만든 결과가 IMAGE_HEAD와 반드시 동일하지는 않습니다.

**실제 동결 계수 (소수점 여섯 자리)**

| 입력 순서 | 특징 | IMAGE_HEAD | TIME_HEAD |
|---:|---|---:|---:|
| 1 | 영상 logit z | 0.808086 | 0.810110 |
| 2 | 상대 관류 특징 r | -0.023887 | -0.030348 |
| 3 | 이상 지도 개수 / 4 | 0.086351 | 0.082123 |
| 4 | CTP 관측 마스크 | 0.079053 | 0.078292 |
| 5 | CTP 미관측 마스크 | 0.015413 | 0.013967 |
| 6 | CBF 정규화 | -0.010384 | -0.011210 |
| 7 | CBF 유효성 | 0.079053 | 0.078292 |
| 8 | CBV 정규화 | 0.077779 | 0.073672 |
| 9 | CBV 유효성 | 0.079053 | 0.078292 |
| 10 | MTT 정규화 | -0.017868 | -0.016832 |
| 11 | MTT 유효성 | 0.116919 | 0.115057 |
| 12 | Tmax 정규화 | 0.007038 | 0.011515 |
| 13 | Tmax 유효성 | 0.079053 | 0.078292 |
| 14 | NIHSS 표준화 | 0.594338 | 0.619581 |
| 15 | NIHSS 결측 | -0.061064 | -0.079615 |
| 16 | 표준화 시간 | — | 0.147640 |
| 17 | 시간 × 영상 logit | — | -0.001299 |
| 18 | 시간 × 상대 관류 특징 | — | -0.122421 |
| — | 절편 | -1.436500 | -1.437667 |

### 13.5 시간 조건부 위험 점수 및 시간 민감도

**⑯ TIME_HEAD의 해석적 분해**

$$
a(v)=b_T+\sum_{i=1}^{15}w_{T,i}x_i(v),\qquad s(v)=\frac{w_{T,16}+w_{T,17}z(v)+w_{T,18}r(v)}{\sigma_t}
$$

$$
s(v)=\frac{0.147639721632-0.001298940857z(v)-0.122421078384r(v)}{76.36796766471439}
$$

$$
\boxed{p(v,t)=\sigma\left(a(v)+s(v)(t-\mu_t)\right)}
$$

저장된 $a(v)$와 $s(v)$를 이용하므로 새로운 영상 모델 추론 없이 시간 조건을 계산할 수 있습니다. $a(v)$는 학습군 평균 시간에서의 logit, $s(v)$는 분당 logit 변화율입니다.

**⑰ 환자별 상대 시간 및 허용 범위**

$$
t_{\mathrm{scenario}}=t_{\mathrm{recorded}}+\Delta t
$$

$$
48.9666666667\le t_{\mathrm{scenario}}\le429.7333333333
$$

기존 검증된 상대 시간은 -60, -30, -15, 0, +15, +30, +60분입니다. +120분 확장 코드는 개발되었으나 실제 실행 검증 자료는 미확보 상태입니다. 예시로 기록 시간이 160.75분이면 +120분 조건은 280.75분입니다. 이는 고정 시간 120분과 다릅니다. 빈 LVO 환자(1명)의 상대 시간 분석을 제한하며 범위 밖 조건을 강제로 잘라내거나 대체하지 않습니다.

**⑱ 위험 점수 변화량 및 미분**

$$
\Delta p(v;t_1,t_2)=p(v,t_2)-p(v,t_1)
$$

$$
\frac{\partial p(v,t)}{\partial t}=s(v)p(v,t)(1-p(v,t)),\qquad S(v,t)=60s(v)p(v,t)(1-p(v,t))
$$

$S$는 시간당 위험 점수 변화율입니다. 120분 시점의 시간당 기울기를 ROI 그래프에 사용합니다. 이 값은 실제 조직 손상 속도가 아닙니다.

### 13.6 위험 영역 및 물리적 부피

**⑲ 임계값 기반 위험 영역**

$$
M(v,t)=\mathbf{1}[v\in M_{\mathrm{brain}}]\mathbf{1}[p(v,t)\ge\theta],\qquad \theta=0.15
$$

FROZEN_V31 평가 임계값은 0.30이며 IMAGE_HEAD와 TIME_HEAD는 0.15로 고정했습니다. 임상 판정 기준이 아닙니다.

**⑳ 복셀 부피 / 위험 부피 / 점수 가중 부피**

$$
V_{\mathrm{voxel}}=\frac{|\det D|}{1000}\ \mathrm{mL},\quad V(t)=V_{\mathrm{voxel}}\sum_v M(v,t),\quad V_{\mathrm{weighted}}(t)=V_{\mathrm{voxel}}\sum_{v\in M_{\mathrm{brain}}}p(v,t)
$$

Affine 공간 단위가 mm일 때 1,000 mm³=1 mL입니다. 예시 0017번 환자는 복셀당 약 0.000439453 mL입니다. 점수 가중 부피는 모델 점수의 합을 물리적 부피로 환산한 지표일 뿐, 실제 경색 부피가 아닙니다.

**㉑ 시간 변화에 따른 위험 영역 유지·제외·추가**

기록 시간 위험 집합을 $B$, 시나리오 위험 집합을 $T$로 정의합니다.

$$
K=B\cap T,\quad E=B\setminus T,\quad G=T\setminus B
$$

$$
V_E=|E|V_{\mathrm{voxel}},\qquad V_G=|G|V_{\mathrm{voxel}},\qquad \Delta V=V_G-V_E=V(T)-V(B)
$$

$K$는 유지, $E$는 제외, $G$는 추가 영역입니다. 제외 영역을 실제 회복 또는 조직 보존으로 해석하지 않습니다.

**㉒ 관류 이상 중첩 및 유효 영역 기준 중첩률**

변화 영역 $H$를 $K,E,G$ 중 하나라고 하면,

$$
V_{H,c}=|H\cap\{v:C(v)=c\}|V_{\mathrm{voxel}},\qquad c\in\{1,2,3\}
$$

$$
f_{\mathrm{all}}=\frac{V_{H,3}}{V_{H,1}+V_{H,2}+V_{H,3}},\qquad f_{\mathrm{evaluable}}=\frac{V_{H,3}}{V_{H,2}+V_{H,3}},\qquad f_{\mathrm{unknown}}=\frac{V_{H,1}}{V_H}
$$

백분율 표시는 각 비율에 100을 곱합니다. 분모가 0이면 정의되지 않은 값으로 처리합니다. 동일 관류 특징이 모델 입력에도 사용되어 중첩 결과는 독립적인 임상 검증이 아닙니다.

### 13.7 ROI 및 집단 분석

**㉓ ROI의 정의와 평균 위험 점수**

$$
R=M_{\mathrm{brain}}\cap\{v:L_{\mathrm{atlas}}(v)\in\mathcal{L}_R\},\qquad \bar p_R(t)=\frac{1}{|R|}\sum_{v\in R}p(v,t)
$$

ROI는 해당 Atlas 라벨 집합과 뇌 마스크의 교집합으로 정의합니다. Atlas의 해부학적 정합 및 MCA 대응이 완전히 확인되지 않아 ROI 분석은 잠정적입니다.

**㉔ ROI 시간 변화량 및 평균 시간 민감도**

$$
\Delta\bar p_R(t_1,t_2)=\frac{1}{|R|}\sum_{v\in R}[p(v,t_2)-p(v,t_1)],\qquad S_R(t)=\frac{1}{|R|}\sum_{v\in R}60s(v)p(v,t)(1-p(v,t))
$$

60→180분, 60→420분 및 120분 시점의 시간당 기울기에 사용합니다.

**㉕ ROI 위험 부피와 비율**

$$
V_R(t)=V_{\mathrm{voxel}}\sum_{v\in R}M(v,t),\qquad F_R(t)=100\frac{\sum_{v\in R}M(v,t)}{|R|}
$$

빈 ROI는 비율과 평균을 정의하지 않습니다. ROI 크기가 서로 다르므로 절대 위험 부피 변화량과 면적 대비 변화 비율은 별도로 해석합니다.

**㉖ 동일 환자 집단의 평균 및 변화율**

$$
\overline{V}(t)=\frac{1}{n}\sum_{j=1}^{n}V_j(t),\qquad \overline{\Delta V}(t)=\frac{1}{n}\sum_{j=1}^{n}[V_j(t)-V_j(t_0)]
$$

$$
\Delta V_{\%}=100\frac{\overline{V}(t)-\overline{V}(t_0)}{\overline{V}(t_0)}
$$

상대 시간 조건 모두에 해당하는 동일 환자 9명의 기준 부피 49.6366 mL, -60분 46.1436 mL, +60분 53.5890 mL를 이용하면 각각 약 -7.04%, +7.96%입니다. 이는 집단 평균 부피의 변화율이며 개별 환자 변화율의 평균과 다릅니다. 중첩률 역시 환자별 비율의 평균과 집단 평균 부피의 비율은 구분합니다.

### 13.8 성능 평가 수식

$TP,FP,FN,TN$은 복셀 단위 참양성, 거짓양성, 거짓음성, 참음성입니다. 아래 정의는 평가 지표의 일반적인 수학적 표현이며, 실제 개별 병변 매칭과 빈 마스크 처리 등은 동결 평가 구현을 따릅니다.

| 지표 | 수식 | 해석 |
|---|---|---|
| Dice | $\frac{2TP}{2TP+FP+FN}$ | 실제 병변과 예측 병변의 중첩 |
| Precision | $\frac{TP}{TP+FP}$ | 예측 병변 중 실제 병변 비율 |
| Sensitivity (Recall) | $\frac{TP}{TP+FN}$ | 실제 병변 중 탐지 비율 |
| Specificity | $\frac{TN}{TN+FP}$ | ROC의 이해에 필요한 비병변 판별 지표 |
| FPR | $\frac{FP}{FP+TN}$ | ROC의 가로축 |
| AUROC | $\int_0^1\mathrm{TPR}(\mathrm{FPR})\,d\mathrm{FPR}$ | 임계값 전반의 점수 구분 능력 |
| AP | $\sum_n(R_n-R_{n-1})P_n$ | Precision–Recall 곡선의 평균 정밀도 |
| Brier Score | $\frac{1}{N}\sum_{i=1}^{N}(p_i-y_i)^2$ | 점수와 정답 간 평균 제곱 오차 |
| Lesion F1 | $\frac{2TP_L}{2TP_L+FP_L+FN_L}$ | 병변 단위 매칭 기반 F1 |
| AVD | $\lvert V_{\mathrm{pred}}-V_{\mathrm{true}}\rvert$ | 병변 부피의 절대 차이(mL) |
| ALCD | $\lvert N_{\mathrm{pred}}-N_{\mathrm{true}}\rvert$ | 병변 개수 절대 차이 |

Lesion F1, AVD, ALCD는 Panoptica 기반 공식 평가 절차를 사용한 결과입니다. Specificity 및 FPR은 AUROC를 설명하는 보조 정의로, 별도 최종 요약 지표로 보고한 것은 아닙니다. 실제 Holdout TIME_HEAD 결과는 Dice 0.16811076, AUROC 0.84305973, AP 0.19003204, Brier 0.01898449입니다.

**㉗ 환자 단위 평균과 bootstrap 신뢰구간**

$$
\bar m=\frac{1}{n}\sum_{j=1}^{n}m_j,\qquad d_j=m_{T,j}-m_{I,j},\qquad \bar d=\frac{1}{n}\sum_j d_j
$$

동결 평가 계획은 5,000회 bootstrap을 사용합니다. 환자 단위 재표집을 통해 평균 및 동일 환자에서의 모델 간 차이의 95% 신뢰구간을 산출합니다. TIME_HEAD−IMAGE_HEAD의 Dice 차이는 약 -0.000076이며 신뢰구간이 0을 포함합니다. 시간 추가가 공간적 분할 성능을 개선했다고 단정할 수 없습니다.

### 13.9 수식과 결과의 확인 근거

| 근거 자료 (로컬 연구 기록) | 확인 내용 |
|---|---|
| `27_103_15A_20261206_063037_966781.py` 및 15A v5 | HD-CTBET 입력·출력, CTP 격자 투영 및 동적 범위 |
| `00_고정평가계획.json` | 정규화 통계, 임계값, 두 Head의 계수, 5,000회 bootstrap |
| `BrainNova_STEP_27_103_16.ipynb` | 실제 15/18 입력 순서, logit clipping, robust 정규화, 시간 분해 및 미분 |
| `BrainNova_STEP_27_103_17.ipynb` | ROI 위험 점수·시간 민감도 |
| `BrainNova_STEP_27_103_20A.ipynb` | 기록 시간 기준 조건과 위험 부피 변화 |
| `BrainNova_STEP_27_103_20CR.ipynb`, `BrainNova_STEP_27_103_20DR.ipynb` | 상대 관류 분류, 공간 중첩 및 비율 |
| `BrainNova_STEP_27_103_20E.ipynb`, `06_UI_최종연동.json` | ROI별 시간·중첩 통계 및 UI 연동 |
| `01_독립평가_통합.csv`, `09_동일환자_차이신뢰구간.csv` | 모델 성능 및 동일 환자 비교 |
| `04_동일환자_집단요약.csv`, `04_동일환자_집단중첩요약.csv` | 동일 환자 9명의 변화량 및 중첩 통계 |

이 목록은 수식 작성에 참고한 연구 자료의 이름으로, 해당 파일이 모두 GitHub 저장소에 포함되어 있음을 의미하지 않습니다. 최종 모델의 원본 학습 손실(예: Dice Loss/BCE)과 optimizer·augmentation의 정확한 조합은 현재 확인 가능한 최종 학습 원본이 없어 임의 기재하지 않았습니다. 
