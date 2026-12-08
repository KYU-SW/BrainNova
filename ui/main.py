import os
import sys
import re
import traceback

from pathlib import Path

os.environ["QT_API"] = "pyside6"

import numpy as np
import nibabel as nib

from PySide6.QtCore import (
    Qt,
    QTimer
)

from PySide6.QtWidgets import (
    QApplication,
    QWidget,
    QDialog,
    QLabel,
    QPushButton,
    QComboBox,
    QCheckBox,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QFileDialog,
    QMessageBox,
    QSplitter,
    QSizePolicy,
    QHeaderView
)

from main_ui07_v3_backup import (
    MainWindow as PreviousMainWindow
)

from main_ui07_backup import (
    BASE_ROOT,
    UI_ROOT,
    load_aligned_volume
)

from main_ui04_backup import (
    DATA_ROOT,
    MODALITIES,
    SPLIT_FILE,
    SliceViewer
)


# ============================================================
# UI-07 보완 + UI-08 신규 환자 입력
# ============================================================

PERFUSION_ROOT = (
    BASE_ROOT
    / "27_90C_hdctbet_perfusion_reconstruction_20261201_211329_306776"
    / "perfusion_candidates"
)

PERFUSION_MODALITIES = [
    "CBF",
    "CBV",
    "MTT",
    "Tmax"
]


# ============================================================
# 1. 신규 환자 의료영상 공간 검사
# ============================================================

class ExternalPatient:

    def __init__(self, paths):

        self.paths = paths

        self.images = {}

        reference_shape = None
        reference_affine = None

        for modality in MODALITIES:

            path = Path(paths[modality])

            if not path.is_file():

                raise FileNotFoundError(
                    str(path)
                )

            image = nib.load(
                str(path)
            )

            if len(image.shape) != 3:

                raise RuntimeError(
                    f"{modality}: 3D NIfTI 필요"
                )

            if not np.isfinite(
                image.affine
            ).all():

                raise RuntimeError(
                    f"{modality}: Affine 오류"
                )

            unit = image.header.get_xyzt_units()[0]

            if unit != "mm":

                raise RuntimeError(
                    f"{modality}: 공간 단위 확인 필요"
                )

            determinant = np.linalg.det(
                image.affine[:3, :3]
            )

            if (
                not np.isfinite(determinant)
                or abs(determinant) < 1e-10
            ):

                raise RuntimeError(
                    f"{modality}: 공간 변환 오류"
                )

            spacing = nib.affines.voxel_sizes(
                image.affine
            )

            if (
                not np.isfinite(spacing).all()
                or np.any(spacing <= 0)
            ):

                raise RuntimeError(
                    f"{modality}: Voxel 간격 오류"
                )

            if reference_shape is None:

                reference_shape = image.shape

                reference_affine = (
                    image.affine.copy()
                )

            else:

                if image.shape != reference_shape:

                    raise RuntimeError(
                        f"{modality}: NCCT Shape 불일치\n"
                        "사전 영상 정합이 필요합니다."
                    )

                if not np.allclose(

                    image.affine,

                    reference_affine,

                    atol=1e-4,

                    rtol=0
                ):

                    raise RuntimeError(
                        f"{modality}: Affine 불일치\n"
                        "사전 영상 정합이 필요합니다."
                    )

            self.images[modality] = image

            print(
                f"[PASS] External {modality}"
                f" | Shape={image.shape}"
                f" | Spacing={spacing.round(3)}"
            )

        self.orientation_transform = (
            nib.orientations.ornt_transform(

                nib.orientations.io_orientation(
                    reference_affine
                ),

                nib.orientations.axcodes2ornt(
                    ("R", "A", "S")
                )
            )
        )

        self.affine = (
            reference_affine
            @ nib.orientations.inv_ornt_aff(

                self.orientation_transform,

                reference_shape
            )
        )

        self.spacing = (
            nib.affines.voxel_sizes(
                self.affine
            )
        )

        self.volume = self.load_volume(
            "NCCT"
        )

        self.shape = self.volume.shape

        direction = (
            self.affine[:3, :3]
            / self.spacing[np.newaxis, :]
        )

        self.oblique = not np.allclose(
            direction,
            np.eye(3),
            atol=1e-3,
            rtol=0
        )

    def load_volume(self, modality):

        data = self.images[modality].get_fdata(

            dtype=np.float32,

            caching="unchanged"
        )

        data = nib.orientations.apply_orientation(

            data,

            self.orientation_transform
        )

        data = np.asarray(
            data,
            dtype=np.float32
        ).copy()

        data[~np.isfinite(data)] = np.nan

        if modality in PERFUSION_MODALITIES:

            # 기존 연구에서 확인된 특수값 후보
            # 신규 영상의 임상적 유효성은 별도 확인 필요

            data[
                np.abs(data) == 65504
            ] = np.nan

        return data


# ============================================================
# 2. 신규 환자 입력 파일 선택 화면
# ============================================================

class ExternalUploadDialog(QDialog):

    def __init__(self, parent=None):

        super().__init__(parent)

        self.setWindowTitle(
            "VIABRAIN | 신규 환자 의료영상 입력"
        )

        self.resize(850, 550)

        self.paths = {}

        self.patient = None

        self.path_labels = {}

        root = QVBoxLayout(self)

        title = QLabel(
            "NEW PATIENT INPUT"
        )

        title.setStyleSheet(
            "font-size: 23px;"
            "font-weight: bold;"
            "color: #72BDE8;"
        )

        root.addWidget(title)

        description = QLabel(
            "동일 환자의 NCCT, CTA 및 4개 관류 영상을 "
            "선택하세요.\n"
            "현재 단계는 의료영상 입력 및 공간 검증용입니다.\n"
            "아직 AI 모델의 실시간 추론은 실행하지 않습니다."
        )

        description.setWordWrap(True)

        root.addWidget(description)

        root.addSpacing(10)

        for modality in MODALITIES:

            row = QHBoxLayout()

            name = QLabel(modality)

            name.setFixedWidth(65)

            row.addWidget(name)

            path_label = QLabel(
                "파일 선택 대기"
            )

            path_label.setWordWrap(True)

            path_label.setStyleSheet(
                "color: #8FA7BE;"
            )

            row.addWidget(
                path_label,
                stretch=1
            )

            self.path_labels[modality] = (
                path_label
            )

            button = QPushButton(
                "파일 선택"
            )

            button.clicked.connect(

                lambda checked=False, m=modality:

                    self.select_file(m)
            )

            row.addWidget(button)

            root.addLayout(row)

        root.addSpacing(10)

        self.provenance_check = QCheckBox(
            "모든 영상이 동일 환자의 초기 영상이며 "
            "독립 보관군 및 그 복사본이 아님을 확인했습니다."
        )

        root.addWidget(
            self.provenance_check
        )

        self.status = QLabel(
            "필수 의료영상 0 / 6개 선택"
        )

        root.addWidget(self.status)

        self.validate_button = QPushButton(
            "영상 공간 검증 및 불러오기"
        )

        self.validate_button.clicked.connect(
            self.validate_images
        )

        root.addWidget(
            self.validate_button
        )

        root.addStretch()

        note = QLabel(
            "지원 형식: .nii, .nii.gz\n"
            "현재는 사전에 동일 공간으로 정합된 영상만 지원합니다."
        )

        note.setWordWrap(True)

        root.addWidget(note)

    def select_file(self, modality):

        path, _ = QFileDialog.getOpenFileName(

            self,

            f"{modality} 의료영상 선택",

            "",

            "NIfTI Images (*.nii *.nii.gz)"
        )

        if not path:

            return

        selected = Path(path).resolve()

        # UI 개발 단계에서는 기존 연구 데이터
        # 디렉터리의 직접적인 신규 환자 입력을 차단

        if selected.is_relative_to(
            DATA_ROOT.resolve()
        ):

            QMessageBox.warning(

                self,

                "연구 자료 보호",

                "신규 환자 모드에서는 기존 연구 데이터 "
                "폴더를 직접 선택할 수 없습니다.\n"
                "개발군 자료는 기존 환자 선택 기능을 이용하세요."
            )

            return

        # 기존 연구 환자 ID가 경로에 포함되는 경우 차단
        # 파일명을 변경한 복사본까지 확인할 수는 없음

        if re.search(

            r"sub-stroke\d+",

            str(selected),

            flags=re.IGNORECASE
        ):

            QMessageBox.warning(

                self,

                "환자 자료 확인 필요",

                "기존 연구 환자 ID가 포함된 파일은 "
                "신규 환자 모드에서 사용할 수 없습니다."
            )

            return

        self.paths[modality] = selected

        label = self.path_labels[modality]

        label.setText(
            selected.name
        )

        label.setToolTip(
            str(selected)
        )

        label.setStyleSheet(
            "color: #72C9A9;"
        )

        self.status.setText(

            f"필수 의료영상 "

            f"{len(self.paths)} / 6개 선택"
        )

    def validate_images(self):

        if not self.provenance_check.isChecked():

            QMessageBox.warning(

                self,

                "데이터 출처 확인",

                "동일 환자 영상 및 보관군 미사용 여부를 "
                "먼저 확인하세요."
            )

            return

        if set(self.paths) != set(MODALITIES):

            QMessageBox.warning(

                self,

                "입력 영상 부족",

                "6개 의료영상을 모두 선택해야 합니다."
            )

            return

        if len(set(self.paths.values())) != 6:

            QMessageBox.warning(

                self,

                "중복 영상",

                "동일 파일이 여러 영상 종류에 "
                "선택되어 있습니다."
            )

            return

        QApplication.setOverrideCursor(
            Qt.CursorShape.WaitCursor
        )

        self.validate_button.setEnabled(False)

        try:

            self.patient = ExternalPatient(
                self.paths
            )

        except Exception as error:

            QMessageBox.critical(

                self,

                "신규 환자 영상 검증 실패",

                str(error)
            )

            self.patient = None

            return

        finally:

            QApplication.restoreOverrideCursor()

            self.validate_button.setEnabled(True)

        self.accept()


# ============================================================
# 3. 신규 환자 실제 의료영상 미리보기
# ============================================================

class ExternalPreview(QDialog):

    def __init__(self, patient, parent=None):

        super().__init__(parent)

        self.patient = patient

        self.volume = patient.volume

        self.coordinates = [

            size // 2

            for size in patient.shape
        ]

        self.levels = (0.0, 80.0)

        self.setWindowTitle(
            "VIABRAIN | 신규 환자 영상 검증"
        )

        self.resize(1250, 850)

        root = QVBoxLayout(self)

        title = QLabel(
            "신규 환자 의료영상 검증"
        )

        title.setStyleSheet(
            "font-size: 22px;"
            "font-weight: bold;"
            "color: #72BDE8;"
        )

        root.addWidget(title)

        self.modality_combo = QComboBox()

        self.modality_combo.addItems(
            MODALITIES
        )

        root.addWidget(
            self.modality_combo
        )

        self.info_label = QLabel()

        self.info_label.setWordWrap(True)

        root.addWidget(
            self.info_label
        )

        grid = QGridLayout()

        self.viewers = [

            SliceViewer(
                "AXIAL",
                2, 0, 1,
                self.update_coordinates
            ),

            SliceViewer(
                "CORONAL",
                1, 0, 2,
                self.update_coordinates
            ),

            SliceViewer(
                "SAGITTAL",
                0, 1, 2,
                self.update_coordinates
            )
        ]

        for viewer, position in zip(

            self.viewers,

            [(0, 0), (0, 1), (1, 0)]
        ):

            viewer.configure(

                patient.shape,

                patient.spacing
            )

            grid.addWidget(
                viewer,
                *position
            )

        info_panel = QLabel(
            "INPUT STATUS\n\n"
            "6개 의료영상 공간 검사 완료\n\n"
            "신규 환자 AI 예측 미실행\n\n"
            "자동 정합 및 비대칭 특징 생성은\n"
            "후속 단계에서 연결됩니다."
        )

        info_panel.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        info_panel.setWordWrap(True)

        grid.addWidget(
            info_panel,
            1, 1
        )

        grid.setRowStretch(0, 1)
        grid.setRowStretch(1, 1)

        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)

        root.addLayout(
            grid,
            stretch=1
        )

        self.modality_combo.currentTextChanged.connect(
            self.change_modality
        )

        self.refresh_views(True)

    def change_modality(self, modality):

        try:

            volume = self.patient.load_volume(
                modality
            )

            self.volume = volume

            if modality == "NCCT":

                self.levels = (0.0, 80.0)

            else:

                sample = volume[
                    ::3, ::3, ::2
                ]

                finite = sample[
                    np.isfinite(sample)
                ]

                if finite.size:

                    low, high = np.percentile(
                        finite,
                        [2, 98]
                    )

                    if high <= low:

                        high = low + 1.0

                    self.levels = (
                        float(low),
                        float(high)
                    )

                else:

                    self.levels = (0.0, 1.0)

            self.refresh_views()

        except Exception as error:

            QMessageBox.warning(
                self,
                "영상 로딩 오류",
                str(error)
            )

    def update_coordinates(self, changed):

        for axis, value in changed.items():

            self.coordinates[axis] = int(

                np.clip(

                    value,

                    0,

                    self.patient.shape[axis] - 1
                )
            )

        self.refresh_views()

    def refresh_views(self, reset_view=False):

        for viewer in self.viewers:

            viewer.update_slice(

                self.volume,

                self.coordinates,

                self.levels,

                None,

                reset_view=reset_view
            )

        modality = (
            self.modality_combo.currentText()
        )

        self.info_label.setText(

            f"{modality}"

            f" | Shape: {self.patient.shape}"

            f" | Spacing: "

            f"{self.patient.spacing.round(3)} mm"

            f" | Oblique: {self.patient.oblique}\n"

            "격자 일치 확인 — 해부학적 정합 정확성 및 "

            "관류 촬영 범위는 별도 검증 필요"
        )


# ============================================================
# 4. 메인 UI 확장
# ============================================================

class MainWindow(PreviousMainWindow):

    def __init__(self):

        self.validity_status = ""

        self.display_valid_count = None

        self.display_total_count = None

        super().__init__()

        self.setWindowTitle(
            "VIABRAIN | Advanced Stroke Workstation"
        )

        self.add_external_input_button()

        self.configure_compact_layout()

        self.improve_roi_table()

        self.statusBar().showMessage(
            "UI-07 보완 / UI-08 신규 환자 입력 준비"
        )

    # --------------------------------------------------------
    # 5. 신규 환자 업로드 버튼
    # --------------------------------------------------------

    def add_external_input_button(self):

        target = None

        for button in self.findChildren(
            QPushButton
        ):

            if button.text() == "환자 불러오기":

                target = button

                break

        if target is None:

            raise RuntimeError(
                "기존 환자 불러오기 버튼 확인 실패"
            )

        toolbar = self.centralWidget().layout().itemAt(1)

        toolbar_layout = toolbar.layout()

        if toolbar_layout is None:

            raise RuntimeError(
                "기존 상단 메뉴 구조 확인 실패"
            )

        button = QPushButton(
            "신규 환자 영상 입력"
        )

        button.clicked.connect(
            self.open_external_patient
        )

        toolbar_layout.insertWidget(
            1,
            button
        )

        self.external_button = button

    def open_external_patient(self):

        dialog = ExternalUploadDialog(
            self
        )

        if dialog.exec() != QDialog.DialogCode.Accepted:

            return

        if dialog.patient is None:

            return

        preview = ExternalPreview(

            dialog.patient,

            self
        )

        preview.exec()

    # --------------------------------------------------------
    # 6. 화면 크기 및 3D 영역 개선
    # --------------------------------------------------------

    def configure_layout(self):

        # 외부 3분할 Splitter만 조정
        # 기존 내부 2D/3D Splitter에는 적용하지 않음

        for splitter in self.findChildren(
            QSplitter
        ):

            if (
                splitter.orientation()
                == Qt.Orientation.Horizontal
                and splitter.count() == 3
            ):

                splitter.setSizes([
                    225, 1000, 370
                ])

        for viewer in self.viewers:

            viewer.setMinimumHeight(160)

            viewer.setSizePolicy(

                QSizePolicy.Policy.Expanding,

                QSizePolicy.Policy.Expanding
            )

        self.brain_panel.setMinimumHeight(200)

        self.render_frame.setMinimumSize(
            0,
            150
        )

        self.render_frame.setSizePolicy(

            QSizePolicy.Policy.Expanding,

            QSizePolicy.Policy.Expanding
        )

    def configure_compact_layout(self):

        self.configure_layout()

        self.brain_status.setWordWrap(True)

        self.brain_status.setStyleSheet(
            "font-size: 11px;"
            "color: #8CA5BC;"
        )

        # 안내 문구는 범례와 중복되지 않도록 축소

        for label in self.brain_panel.findChildren(
            QLabel
        ):

            if label.text().strip() == (
                "LESION DISPLAY MODE"
            ):

                label.hide()

        QTimer.singleShot(

            100,

            self.balance_viewers
        )

    def balance_viewers(self):

        if not hasattr(
            self,
            "viewer_vertical_splitter"
        ):

            return

        height = (
            self.viewer_vertical_splitter.height()
        )

        # 하단 3D 뇌 지도 영역에 55% 할당

        top = int(height * 0.45)

        bottom = height - top

        self.viewer_vertical_splitter.setSizes([
            top,
            bottom
        ])

        for splitter in [

            self.viewer_top_splitter,

            self.viewer_bottom_splitter
        ]:

            width = splitter.width()

            splitter.setSizes([

                width // 2,

                width - width // 2
            ])

        if self.patient is not None:

            self.refresh_views(
                reset_view=True
            )

    def update_legend(self):

        if not getattr(
            self,
            "mode_buttons_ready",
            False
        ):

            return

        for label in self.legend_labels.values():

            label.hide()

        # 기존 세 줄 범례를 한 개 라벨로 통합

        legend = self.legend_labels["AI"]

        legend.setTextFormat(
            Qt.TextFormat.RichText
        )

        legend.setWordWrap(True)

        legend.setStyleSheet(
            "font-size: 12px;"
        )

        if self.display_mode == "COMPARE":

            legend.setText(

                '<span style="color:#FF4960;">'
                '■ 위양성</span> &nbsp;'

                '<span style="color:#40BFFF;">'
                '■ 미탐지</span> &nbsp;'

                '<span style="color:#42D392;">'
                '■ 일치</span>'
            )

        elif self.display_mode == "REFERENCE":

            legend.setText(

                '<span style="color:#40BFFF;">'
                '■ 실제 DWI 정답 병변</span>'
            )

        else:

            legend.setText(

                '<span style="color:#FF4960;">'
                '■ AI 예측 병변</span>'
            )

        legend.show()

    def update_brain_status(self):

        if not self.analysis_ready:

            return

        outside = (

            np.count_nonzero(

                self.prediction_mask
                & ~self.brain_mask
            )

            * self.voxel_ml
        )

        self.brain_status.setText(

            "드래그: 회전 | 휠: 확대 | 우클릭: 위치\n"

            f"뇌 마스크 외 예측: {outside:.2f} mL"
        )

    # --------------------------------------------------------
    # 7. 실제 뇌 크기 기준 카메라 설정
    # --------------------------------------------------------

    def reset_3d_camera(self):

        if self.plotter is None:

            return

        if self.brain_actor is None:

            return

        try:

            bounds = np.asarray(

                self.brain_actor.GetBounds(),

                dtype=np.float64
            ).reshape(3, 2)

            center = bounds.mean(axis=1)

            extent = (

                bounds[:, 1]

                - bounds[:, 0]
            )

            radius = float(

                np.linalg.norm(extent) / 2.0
            )

            if radius <= 0:

                return

            direction = np.array(
                [1.0, -1.0, 0.8]
            )

            direction /= np.linalg.norm(
                direction
            )

            position = (

                center

                + direction * radius * 4.0
            )

            # 실제 뇌 중심을 Camera Focal Point로 사용
            # 원점에 멀리 떨어진 환자도 동일하게 처리

            self.plotter.camera_position = [

                tuple(position),

                tuple(center),

                (0.0, 0.0, 1.0)
            ]

            self.plotter.enable_parallel_projection()

            width = max(
                self.render_frame.width(),
                1
            )

            height = max(
                self.render_frame.height(),
                1
            )

            aspect = width / height

            self.plotter.camera.parallel_scale = (

                radius * 1.03

                / min(aspect, 1.0)
            )

            self.plotter.renderer.ResetCameraClippingRange()

            self.plotter.render()

        except Exception as error:

            print(
                "[WARNING] 3D Camera:",
                error
            )

            super().reset_3d_camera()

    # --------------------------------------------------------
    # 8. ROI 표 영역명 및 너비 개선
    # --------------------------------------------------------

    def improve_roi_table(self):

        self.roi_table.setWordWrap(True)

        header = self.roi_table.horizontalHeader()

        header.setStretchLastSection(False)

        header.setSectionResizeMode(

            QHeaderView.ResizeMode.Interactive
        )

        self.roi_table.setColumnWidth(
            0, 145
        )

        self.roi_table.setColumnWidth(
            1, 75
        )

        self.roi_table.setColumnWidth(
            2, 95
        )

        self.roi_table.setColumnWidth(
            3, 95
        )

        self.roi_table.setHorizontalScrollBarPolicy(

            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )

        self.roi_table.setHorizontalHeaderLabels([

            "뇌 영역",

            "병변 mL",

            "예측 손상률",

            "추론 포함률"
        ])

    def refresh_roi_table(self, index=None):

        super().refresh_roi_table(index)

        if getattr(
            self,
            "roi_controls_ready",
            False
        ):

            self.improve_roi_table()

            self.roi_table.resizeRowsToContents()

    # --------------------------------------------------------
    # 9. 27-90C 관류 유효성 마스크 로딩
    # --------------------------------------------------------

    def get_perfusion_validity(self, modality):

        if self.patient is None:

            raise RuntimeError(
                "환자 정보 없음"
            )

        if (
            self.patient.subject
            not in self.allowed_subjects
        ):

            raise PermissionError(
                "개발군 외 환자 접근 금지"
            )

        folder = (

            PERFUSION_ROOT

            / self.patient.subject
        )

        valid_path = (

            folder

            / f"{modality}_valid_PRIMARY.nii.gz"
        )

        observation_path = (

            folder

            / "ctp_intersection_within_brain.nii.gz"
        )

        valid = load_aligned_volume(

            valid_path,

            self.patient,

            "binary"

        ).astype(bool)

        observation = load_aligned_volume(

            observation_path,

            self.patient,

            "binary"

        ).astype(bool)

        return valid & observation

    # --------------------------------------------------------
    # 10. 실제 유효 관류값 표시
    # --------------------------------------------------------

    def get_display_levels(self, modality):

        self.validity_status = ""

        self.display_valid_count = None

        self.display_total_count = None

        if modality not in PERFUSION_MODALITIES:

            return super().get_display_levels(
                modality
            )

        try:

            # 기존 원본 영상은 그대로 보존
            # 화면용 데이터만 별도로 복사

            original = self.patient.volume

            validity = self.get_perfusion_validity(
                modality
            )

            if validity.shape != original.shape:

                raise RuntimeError(
                    "관류 유효성 마스크 Shape 불일치"
                )

            valid = (

                validity

                & np.isfinite(original)

                & (np.abs(original) != 65504)
            )

            display = np.full(

                original.shape,

                np.nan,

                dtype=np.float32
            )

            display[valid] = original[valid]

            self.volume = display

            self.display_valid_count = int(
                valid.sum()
            )

            self.display_total_count = int(
                valid.size
            )

            if not valid.any():

                self.validity_status = (
                    "유효성 후보 영역 없음"
                )

                return (0.0, 1.0)

            # 유효 관류값에서만 표시 범위 계산

            values = display[
                ::3, ::3, ::2
            ]

            values = values[
                np.isfinite(values)
            ]

            if not values.size:

                values = display[valid]

            low, high = np.percentile(

                values,

                [2, 98]
            )

            if high <= low:

                high = low + 1.0

            self.validity_status = (
                "27-90C 유효성 후보 마스크 적용"
            )

            print(

                f"[PASS] {self.patient.subject}"

                f" | {modality}"

                f" | Valid={self.display_valid_count:,}"

                f" | Display={low:.4f}~{high:.4f}"
            )

            return (
                float(low),
                float(high)
            )

        except Exception as error:

            # 유효성 마스크가 확인되지 않으면
            # 원본 관류값을 정상값처럼 표시하지 않음

            self.volume = np.full(

                self.patient.shape,

                np.nan,

                dtype=np.float32
            )

            self.validity_status = (
                "유효성 마스크 검증 실패 — 표시 제한"
            )

            print(

                "[WARNING] Perfusion validity:",

                error
            )

            return (0.0, 1.0)

    # --------------------------------------------------------
    # 11. 관류 상태 및 컬러바 설명
    # --------------------------------------------------------

    def change_modality(
        self,
        modality,
        reset_view=False
    ):

        super().change_modality(

            modality,

            reset_view=reset_view
        )

        if self.patient is None:

            return

        if self.patient.current_modality != modality:

            return

        if modality in PERFUSION_MODALITIES:

            if self.display_valid_count:

                self.colorbar_note.setText(

                    "유효성 후보 영역의 상대 표시 범위\n"

                    "검정/투명 영역: 표시 불가\n"

                    "병변: 고정색 윤곽선\n"

                    "임상적 관류 기준 및 단위 미확정"
                )

            else:

                self.colorbar_label.setText(
                    "N/A"
                )

                self.colorbar_note.setText(
                    self.validity_status
                )

            message = (

                f"{self.patient.subject}"

                f" | {modality}"

                f" | {self.validity_status}"
            )

            if self.display_valid_count is not None:

                message += (

                    f" | 유효 voxel: "

                    f"{self.display_valid_count:,}"
                )

            self.statusBar().showMessage(
                message
            )

    # --------------------------------------------------------
    # 12. 3D 로딩 이후 화면 최적화
    # --------------------------------------------------------

    def load_analysis(self):

        super().load_analysis()

        if not self.analysis_ready:

            return

        self.improve_roi_table()

        self.update_legend()

        self.update_brain_status()

        QTimer.singleShot(

            150,

            self.balance_viewers
        )

        QTimer.singleShot(

            350,

            self.reset_3d_camera
        )

        print(
            "[PASS] UI-07 3D 및 분석 화면 개선 적용"
        )


# ============================================================
# 13. 프로그램 실행
# ============================================================

if __name__ == "__main__":

    app = QApplication(sys.argv)

    try:

        window = MainWindow()

        window.showMaximized()

        QTimer.singleShot(

            200,

            window.balance_viewers
        )

    except Exception as error:

        traceback.print_exc()

        QMessageBox.critical(

            None,

            "VIABRAIN 실행 오류",

            str(error)
        )

        sys.exit(1)

    sys.exit(app.exec())
