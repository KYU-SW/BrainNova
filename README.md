# BrainNova

**VIABRAIN | Konyang University | Medical IT Engineering**

CTA·CTP 기반 허혈성 뇌졸중 병변 예측 및 재관류 시간 조건에 따른
공간적 위험 변화 분석 연구 프로젝트

## 1. Project Overview

BrainNova는 초기 의료영상과 임상정보를 활용하여 허혈성 뇌졸중의
최종 뇌경색 병변을 예측하고, 재관류 시간 조건에 따른 공간적 위험 변화와
뇌 영역별 시간 민감도를 분석하는 연구용 시스템이다.

## 2. Research Pipeline

1. 의료영상 및 임상정보 무결성 검사
2. 영상 공간 정합 및 품질 검증
3. HD-CTBET 기반 뇌 분석 영역 구축
4. 관류영상 유효값 검증 및 특징 추출
5. CTA·CTP 기반 다중 모달 입력 구성
6. Residual 3D U-Net 기반 병변 예측
7. 동결 영상 모델 기반 경량 시간 조건부 모델
8. 독립 평가 및 모델 성능 검증
9. 재관류 시간별 공간 위험 지도 생성
10. Atlas 기반 ROI별 시간 민감도 분석
11. BrainNova 연구용 UI 통합

## 3. Repository Structure

    BrainNova/
    ├── preprocessing/   # 영상 전처리 및 품질 검증
    ├── training/        # 모델 학습 및 구조 정의
    ├── evaluation/      # 독립 평가 및 검증
    ├── time_analysis/   # 재관류 시간별 공간 위험 분석
    ├── roi_analysis/    # Atlas 기반 ROI 분석
    ├── ui/              # BrainNova 연구용 UI
    ├── notebooks/       # 전체 연구 및 탐색 과정
    ├── requirements/    # 환경별 라이브러리 기록
    ├── .gitignore
    └── README.md

## 4. Dataset

- ISLES 2024 Dataset
- Development cohort: 71 subjects
- Training: 46 subjects
- Inner validation: 10 subjects
- Outer evaluation: 15 subjects
- Holdout evaluation: 18 subjects

The original medical images and patient-level clinical data
are not distributed through this repository.

Users must obtain the dataset through its official distribution
channel and comply with its applicable terms.

## 5. Development Environment

- Windows 11
- Python 3.11.7
- PyTorch 2.11.0
- CUDA 12.8
- NVIDIA GeForce RTX 5060
- SimpleITK
- NiBabel
- nnU-Net
- Panoptica
- PySide6
- PyVista
- Visual Studio Code

Environment-specific package versions are recorded in
the requirements directory.

## 6. Frozen Model Configuration

| Model | Fixed Threshold |
|---|---:|
| FROZEN_V31 | 0.30 |
| IMAGE_HEAD | 0.15 |
| TIME_HEAD | 0.15 |

Primary analysis model: TIME_HEAD

Model parameters and thresholds were kept fixed during
the final holdout evaluation.

## 7. Independent Holdout Evaluation

Holdout cohort: 18 subjects

| Metric | FROZEN_V31 | IMAGE_HEAD | TIME_HEAD |
|---|---:|---:|---:|
| Dice | 0.1769 | 0.1682 | 0.1681 |
| AUROC | 0.8378 | 0.8421 | 0.8431 |
| Average Precision | 0.1909 | 0.1898 | 0.1900 |
| Brier Score | 0.02584 | 0.01913 | 0.01898 |
| Lesion F1 | 0.03694 | 0.03486 | 0.03577 |

## 8. Research UI

Main entry point:

    ui/main_time_final_project_v5.py

The interface integrates medical image visualization,
lesion prediction results, spatial risk maps,
and ROI-level time sensitivity analysis.

The original datasets, checkpoints, research outputs,
and local path configuration are required for execution.

The repository is not yet verified as a standalone,
portable installation.

## 9. Reproducibility

The repository preserves selected research source code,
notebooks, model architecture definitions, and package records.

The integrated notebook includes exploratory experiments
and historical research procedures.

It should not be executed sequentially without reviewing
its training, evaluation, and file-writing operations.

Additional model training is not required to preserve
the existing frozen research results.

## 10. Limitations

- Limited lesion segmentation performance.
- Limited independent evaluation cohort size.
- Generalization to external clinical datasets is unverified.
- Overfitting has not been conclusively excluded.
- Time-conditioned scenarios represent model-based associations,
  not verified causal treatment effects.
- Scenario maps have not been clinically validated.
- Some source files contain environment-specific absolute paths.
- Full standalone reproducibility has not yet been verified.

## 11. Disclaimer

BrainNova is a research and educational prototype.

It is not a clinically validated medical device and must not
be used for clinical diagnosis or treatment decisions.

## 12. Acknowledgements

- ISLES 2024 Challenge and dataset contributors
- Open-source medical imaging and deep learning libraries
- Konyang University
- Department of Medical IT Engineering
- VIABRAIN
