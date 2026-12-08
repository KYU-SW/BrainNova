import os
import sys
import csv
import hashlib
import re

from pathlib import Path

os.environ["QT_API"] = "pyside6"

import numpy as np
import nibabel as nib
import pyqtgraph as pg

from PySide6.QtCore import Qt, QRectF
from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QLabel,
    QPushButton,
    QComboBox,
    QSlider,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QFrame,
    QMessageBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
    QAbstractItemView
)


# ============================================================
# UI-02 ~ UI-04
# VIABRAIN 실제 의료영상 분석 워크스테이션
# ============================================================

DATA_ROOT = Path(
    r"D:\Brain(Dataset)\Brain"
)

BASE_ROOT = (
    DATA_ROOT
    / "ISLES24_outputs_v7"
    / "atlas_batch"
    / "20261105_231601"
)

SPLIT_FILE = (
    BASE_ROOT
    / "27_25_exploratory_baseline_20261115_042915_671523"
    / "27_25_patient_split.csv"
)

EXPECTED_SPLIT_SHA = (
    "b6eeb93ebf150e0a91748a1939a9e36445"
    "c9dd6d836a80d29a0182896e58e740"
)

MODALITIES = [
    "NCCT",
    "CTA",
    "CBF",
    "CBV",
    "MTT",
    "Tmax"
]

pg.setConfigOptions(
    imageAxisOrder="row-major",
    background="k",
    foreground="#A3B6CB",
    antialias=False
)


# ============================================================
# 1. 개발군 환자 검증
# ============================================================

def load_development_subjects():

    if not SPLIT_FILE.is_file():

        raise FileNotFoundError(
            f"환자 분할 파일 없음:\n{SPLIT_FILE}"
        )

    actual_sha = hashlib.sha256(
        SPLIT_FILE.read_bytes()
    ).hexdigest()

    if actual_sha != EXPECTED_SPLIT_SHA:

        raise RuntimeError(
            "기존 환자 분할 파일의 SHA256이 다릅니다."
        )

    with SPLIT_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        rows = list(csv.DictReader(f))

    subjects = [
        row["subject"].strip()
        for row in rows
        if row["split"].strip() == "개발자료"
    ]

    holdout = {
        row["subject"].strip()
        for row in rows
        if row["split"].strip() == "보관평가자료"
    }

    if len(subjects) != 71:

        raise RuntimeError(
            f"개발군 수 불일치: {len(subjects)}"
        )

    if len(set(subjects)) != 71:

        raise RuntimeError(
            "개발군 환자 ID 중복"
        )

    if len(holdout) != 18:

        raise RuntimeError(
            "독립 보관군 수 불일치"
        )

    if set(subjects) & holdout:

        raise RuntimeError(
            "개발군과 보관군 중복 발견"
        )

    for subject in subjects:

        if not re.fullmatch(
            r"sub-stroke\d+",
            subject
        ):

            raise RuntimeError(
                f"환자 ID 형식 오류: {subject}"
            )

    print("[PASS] 개발군 71명 확인")
    print("[PASS] 보관군 18명 영상 접근 차단")
    print("[PASS] 기존 환자 분할 SHA256 확인")

    return sorted(subjects)


# ============================================================
# 2. 환자별 실제 영상 경로
# ============================================================

def get_patient_paths(subject):

    raw = (
        DATA_ROOT
        / "train"
        / "raw_data"
        / subject
        / "ses-01"
    )

    registered = (
        DATA_ROOT
        / "train"
        / "derivatives"
        / subject
        / "ses-01"
    )

    prefix = f"{subject}_ses-01"

    paths = {

        "NCCT":
            raw
            / f"{prefix}_ncct.nii.gz",

        "CTA":
            registered
            / f"{prefix}_space-ncct_cta.nii.gz"
    }

    for modality in [
        "CBF",
        "CBV",
        "MTT",
        "Tmax"
    ]:

        paths[modality] = (

            registered
            / "perfusion-maps"
            / (
                f"{prefix}_space-ncct_"
                f"{modality.lower()}.nii.gz"
            )
        )

    return paths


# ============================================================
# 3. 의료영상 로딩 및 공간 검증
# ============================================================

class PatientImages:

    def __init__(self, subject, allowed):

        if subject not in allowed:

            raise PermissionError(
                "개발군 외 환자 접근 금지"
            )

        self.subject = subject

        self.paths = get_patient_paths(
            subject
        )

        self.images = {}

        reference_shape = None
        reference_affine = None

        print("\n" + "=" * 65)
        print("환자:", subject)

        for modality in MODALITIES:

            path = self.paths[modality]

            if not path.is_file():

                raise FileNotFoundError(
                    f"{modality} 영상 없음:\n{path}"
                )

            image = nib.load(str(path))

            if len(image.shape) != 3:

                raise RuntimeError(
                    f"{modality}: 3D 영상이 아닙니다."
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
                    f"{modality}: 공간 단위 확인 필요 ({unit})"
                )

            orientation = nib.aff2axcodes(
                image.affine
            )

            if any(
                code is None
                for code in orientation
            ):

                raise RuntimeError(
                    f"{modality}: 영상 방향 확인 불가"
                )

            zooms = nib.affines.voxel_sizes(
                image.affine
            )

            if (
                not np.isfinite(zooms).all()
                or np.any(zooms <= 0)
            ):

                raise RuntimeError(
                    f"{modality}: Voxel 간격 오류"
                )

            if reference_shape is None:

                reference_shape = image.shape

                reference_affine = image.affine.copy()

            else:

                if image.shape != reference_shape:

                    raise RuntimeError(
                        f"{modality}: NCCT Shape 불일치"
                    )

                if not np.allclose(
                    image.affine,
                    reference_affine,
                    atol=1e-4,
                    rtol=0
                ):

                    raise RuntimeError(
                        f"{modality}: NCCT Affine 불일치"
                    )

            self.images[modality] = image

            print(
                f"[PASS] {modality:5s}"
                f" | Shape={image.shape}"
                f" | Orientation={orientation}"
                f" | Spacing={zooms.round(3)}"
            )

        self.original_orientation = "".join(
            nib.aff2axcodes(reference_affine)
        )

        # RAS 방향으로 배열을 재배치한다.
        # 새로운 voxel 보간이나 리샘플링은 하지 않는다.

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

        self.spacing = nib.affines.voxel_sizes(
            self.affine
        )

        self.current_modality = None
        self.volume = None

        self.load_volume("NCCT")

        self.shape = self.volume.shape

        # 비스듬한 촬영 격자 여부 확인
        # Oblique 영상은 정위 해부학 단면과 다를 수 있다.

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

        print("[PASS] 6개 영상 동일 격자 확인")
        print("[PASS] RAS 표시 방향 재배치")
        print("표시 영상 크기:", self.shape)
        print("Oblique:", self.oblique)

    def load_volume(self, modality):

        if modality == self.current_modality:

            return self.volume

        data = self.images[modality].get_fdata(
            dtype=np.float32,
            caching="unchanged"
        )

        data = nib.orientations.apply_orientation(
            data,
            self.orientation_transform
        )

        # 비유한 관류값을 화면에 정상 수치로
        # 표시하지 않도록 NaN으로 처리한다.

        finite = np.isfinite(data)

        invalid_count = int(
            data.size - finite.sum()
        )

        if invalid_count:

            data = data.copy()

            data[~finite] = np.nan

        self.volume = data

        self.current_modality = modality

        self.invalid_count = invalid_count

        print(
            f"[LOAD] {self.subject}"
            f" | {modality}"
            f" | Invalid={invalid_count:,}"
        )

        return self.volume


# ============================================================
# 4. 단면 이동 및 확대/축소 ViewBox
# ============================================================

class MedicalViewBox(pg.ViewBox):

    def __init__(self, wheel_callback):

        super().__init__(
            enableMenu=False
        )

        self.wheel_callback = wheel_callback

        self.setAspectLocked(True)

    def wheelEvent(self, event, axis=None):

        # Ctrl + 휠: 확대 / 축소

        if (
            event.modifiers()
            & Qt.KeyboardModifier.ControlModifier
        ):

            super().wheelEvent(
                event,
                axis=axis
            )

            return

        # 일반 휠: Slice 이동

        delta = event.delta()

        if delta != 0:

            step = 1 if delta > 0 else -1

            self.wheel_callback(step)

        event.accept()


# ============================================================
# 5. 개별 의료영상 단면 뷰어
# ============================================================

class SliceViewer(QFrame):

    def __init__(
        self,
        title,
        axis,
        horizontal_axis,
        vertical_axis,
        parent_callback
    ):

        super().__init__()

        self.axis = axis

        self.horizontal_axis = horizontal_axis

        self.vertical_axis = vertical_axis

        self.parent_callback = parent_callback

        self.spacing = None

        self.setObjectName("viewer")

        layout = QVBoxLayout(self)

        layout.setContentsMargins(5, 5, 5, 5)

        layout.setSpacing(4)

        top = QHBoxLayout()

        self.title = QLabel(title)

        self.title.setObjectName("viewerTitle")

        self.slice_label = QLabel("Slice —")

        top.addWidget(self.title)

        top.addStretch()

        top.addWidget(self.slice_label)

        layout.addLayout(top)

        self.viewbox = MedicalViewBox(
            self.move_slice
        )

        self.canvas = pg.GraphicsLayoutWidget()

        self.plot = self.canvas.addPlot(
            viewBox=self.viewbox
        )

        self.plot.hideAxis("left")

        self.plot.hideAxis("bottom")

        self.plot.hideButtons()

        self.image = pg.ImageItem(
            axisOrder="row-major"
        )

        self.plot.addItem(self.image)

        self.cross_x = pg.InfiniteLine(
            angle=90,
            movable=False,
            pen=pg.mkPen(
                "#56C7D9",
                width=1
            )
        )

        self.cross_y = pg.InfiniteLine(
            angle=0,
            movable=False,
            pen=pg.mkPen(
                "#56C7D9",
                width=1
            )
        )

        self.cross_x.setZValue(5)

        self.cross_y.setZValue(5)

        self.plot.addItem(
            self.cross_x,
            ignoreBounds=True
        )

        self.plot.addItem(
            self.cross_y,
            ignoreBounds=True
        )

        self.cross_x.hide()

        self.cross_y.hide()

        self.canvas.scene().sigMouseClicked.connect(
            self.on_click
        )

        layout.addWidget(
            self.canvas,
            stretch=1
        )

        # 표시 방향 안내

        directions = {

            2: "좌 L  ·  우 R  |  상 A  ·  하 P",

            1: "좌 L  ·  우 R  |  상 S  ·  하 I",

            0: "좌 P  ·  우 A  |  상 S  ·  하 I"
        }

        direction_label = QLabel(
            directions[axis]
        )

        direction_label.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        direction_label.setStyleSheet(
            "color: #8CA5BC; font-size: 11px;"
        )

        layout.addWidget(direction_label)

        self.slider = QSlider(
            Qt.Orientation.Horizontal
        )

        self.slider.setEnabled(False)

        self.slider.valueChanged.connect(
            self.slider_changed
        )

        layout.addWidget(self.slider)

    def move_slice(self, step):

        if not self.slider.isEnabled():

            return

        self.slider.setValue(
            self.slider.value() + step
        )

    def slider_changed(self, value):

        self.parent_callback(
            {self.axis: value}
        )

    def on_click(self, event):

        if self.spacing is None:

            return

        if event.button() != Qt.MouseButton.LeftButton:

            return

        if not self.viewbox.sceneBoundingRect().contains(
            event.scenePos()
        ):

            return

        position = self.viewbox.mapSceneToView(
            event.scenePos()
        )

        x = int(
            np.floor(
                position.x()
                / self.spacing[self.horizontal_axis]
            )
        )

        y = int(
            np.floor(
                position.y()
                / self.spacing[self.vertical_axis]
            )
        )

        self.parent_callback({

            self.horizontal_axis: x,

            self.vertical_axis: y
        })

    def configure(self, shape, spacing):

        self.spacing = spacing

        self.slider.blockSignals(True)

        self.slider.setRange(
            0,
            shape[self.axis] - 1
        )

        self.slider.setEnabled(True)

        self.slider.blockSignals(False)

    def update_slice(
        self,
        volume,
        coordinates,
        levels,
        lut,
        reset_view=False
    ):

        x, y, z = coordinates

        if self.axis == 2:

            image_slice = volume[:, :, z].T

            index = z

        elif self.axis == 1:

            image_slice = volume[:, y, :].T

            index = y

        else:

            image_slice = volume[x, :, :].T

            index = x

        horizontal_spacing = self.spacing[
            self.horizontal_axis
        ]

        vertical_spacing = self.spacing[
            self.vertical_axis
        ]

        width = (
            image_slice.shape[1]
            * horizontal_spacing
        )

        height = (
            image_slice.shape[0]
            * vertical_spacing
        )

        self.image.setLookupTable(lut)

        self.image.setImage(
            image_slice,
            autoLevels=False,
            levels=levels
        )

        # 실제 voxel 간격을 화면 비율에 반영한다.

        self.image.setRect(
            QRectF(
                0,
                0,
                width,
                height
            )
        )

        if reset_view:

            self.viewbox.setRange(
                xRange=(0, width),
                yRange=(0, height),
                padding=0.02
            )

        self.cross_x.setPos(
            (
                coordinates[self.horizontal_axis]
                + 0.5
            )
            * horizontal_spacing
        )

        self.cross_y.setPos(
            (
                coordinates[self.vertical_axis]
                + 0.5
            )
            * vertical_spacing
        )

        self.cross_x.show()

        self.cross_y.show()

        self.slider.blockSignals(True)

        self.slider.setValue(index)

        self.slider.blockSignals(False)

        self.slice_label.setText(
            f"Slice {index + 1}"
            f" / {volume.shape[self.axis]}"
        )


# ============================================================
# 6. VIABRAIN 메인 프로그램
# ============================================================

class MainWindow(QMainWindow):

    def __init__(self):

        super().__init__()

        self.allowed_subjects = (
            load_development_subjects()
        )

        self.patient = None

        self.volume = None

        self.coordinates = [0, 0, 0]

        self.levels = (0, 1)

        self.lut = None

        self.setWindowTitle(
            "VIABRAIN | Cerebral Tissue Fate Analysis"
        )

        self.resize(1500, 900)

        self.setMinimumSize(1000, 650)

        self.setStyleSheet(self.styles())

        self.build_interface()

        self.statusBar().showMessage(
            "UI-02~04 | 개발군 영상 선택 대기"
        )

    # --------------------------------------------------------
    # 전체 프로그램 디자인
    # --------------------------------------------------------

    def styles(self):

        return """
            QMainWindow, QWidget {
                background-color: #0B1119;
                color: #DFE8F2;
                font-family: 'Malgun Gothic';
                font-size: 12px;
            }

            QFrame#panel {
                background-color: #131D29;
                border: 1px solid #263648;
                border-radius: 6px;
            }

            QFrame#viewer {
                background-color: #080C12;
                border: 1px solid #273648;
                border-radius: 4px;
            }

            QLabel {
                background: transparent;
            }

            QLabel#brand {
                font-size: 30px;
                font-weight: bold;
                color: #72BDE8;
            }

            QLabel#heading {
                font-size: 13px;
                font-weight: bold;
                color: #A9BED2;
            }

            QLabel#viewerTitle {
                color: #9DC4E3;
                font-weight: bold;
                font-size: 13px;
            }

            QLabel#value {
                font-size: 22px;
                font-weight: bold;
                color: #72BDE8;
            }

            QPushButton {
                background-color: #1D3248;
                border: 1px solid #304960;
                border-radius: 4px;
                padding: 9px;
            }

            QPushButton:hover {
                background-color: #2A5676;
            }

            QPushButton:checked {
                background-color: #246B9E;
                border-color: #72BDE8;
            }

            QPushButton:disabled {
                background-color: #141E2A;
                color: #637488;
                border-color: #202D3B;
            }

            QComboBox {
                background-color: #0B1119;
                border: 1px solid #344B60;
                border-radius: 4px;
                padding: 7px;
            }

            QComboBox QAbstractItemView {
                background-color: #142130;
                selection-background-color: #246B9E;
            }

            QSlider::groove:horizontal {
                height: 5px;
                background-color: #293B4E;
                border-radius: 2px;
            }

            QSlider::handle:horizontal {
                background-color: #72BDE8;
                width: 12px;
                margin: -4px 0px;
                border-radius: 6px;
            }

            QTableWidget {
                background-color: #0E1721;
                gridline-color: #253547;
                border: 1px solid #263648;
            }

            QHeaderView::section {
                background-color: #1B2A3A;
                color: #A8BBCF;
                padding: 7px;
                border: none;
            }

            QStatusBar {
                background-color: #121C28;
                color: #9EB3C8;
            }

            QSplitter::handle {
                background-color: #293748;
            }
        """

    def heading(self, text):

        label = QLabel(text)

        label.setObjectName("heading")

        return label

    def panel(self):

        frame = QFrame()

        frame.setObjectName("panel")

        return frame

    # --------------------------------------------------------
    # 메인 레이아웃
    # --------------------------------------------------------

    def build_interface(self):

        central = QWidget()

        self.setCentralWidget(central)

        root = QVBoxLayout(central)

        root.setContentsMargins(
            10, 8, 10, 8
        )

        root.setSpacing(8)

        # 상단 브랜드 영역

        header = QHBoxLayout()

        brand = QLabel("VIABRAIN")

        brand.setObjectName("brand")

        subtitle = QLabel(
            "AI-based Cerebral Tissue Fate Analysis"
        )

        header.addWidget(brand)

        header.addSpacing(15)

        header.addWidget(subtitle)

        header.addStretch()

        research = QLabel(
            "RESEARCH USE ONLY"
        )

        research.setStyleSheet(
            "color: #E3B86F; font-weight: bold;"
        )

        header.addWidget(research)

        root.addLayout(header)

        # 상단 기능 메뉴

        toolbar = QHBoxLayout()

        self.open_button = QPushButton(
            "환자 불러오기"
        )

        self.open_button.clicked.connect(
            self.open_patient
        )

        toolbar.addWidget(self.open_button)

        for name in [
            "AI 분석",
            "영상 비교",
            "결과 저장"
        ]:

            button = QPushButton(name)

            button.setEnabled(False)

            button.setToolTip(
                "후속 UI 단계에서 연결 예정"
            )

            toolbar.addWidget(button)

        reset_button = QPushButton(
            "화면 초기화"
        )

        reset_button.clicked.connect(
            self.reset_view
        )

        toolbar.addWidget(reset_button)

        toolbar.addStretch()

        root.addLayout(toolbar)

        # 좌측 / 중앙 / 우측 영역

        splitter = QSplitter(
            Qt.Orientation.Horizontal
        )

        splitter.setChildrenCollapsible(False)

        splitter.addWidget(
            self.build_left_panel()
        )

        splitter.addWidget(
            self.build_viewers()
        )

        splitter.addWidget(
            self.build_right_panel()
        )

        splitter.setStretchFactor(0, 0)

        splitter.setStretchFactor(1, 1)

        splitter.setStretchFactor(2, 0)

        splitter.setSizes([
            220,
            1000,
            270
        ])

        root.addWidget(
            splitter,
            stretch=1
        )

        # 하단 재관류 시간 패널

        time_panel = self.panel()

        time_layout = QHBoxLayout(
            time_panel
        )

        time_layout.addWidget(
            self.heading(
                "재관류 시간 조건 분석"
            )
        )

        time_layout.addSpacing(15)

        time_status = QLabel(
            "시간 조건 모델 검증 후 활성화"
        )

        time_status.setStyleSheet(
            "color: #D6AF73;"
        )

        time_layout.addWidget(time_status)

        time_layout.addStretch()

        root.addWidget(time_panel)

    # --------------------------------------------------------
    # 좌측 환자 정보 및 영상 선택
    # --------------------------------------------------------

    def build_left_panel(self):

        frame = self.panel()

        frame.setMinimumWidth(185)

        frame.setMaximumWidth(300)

        layout = QVBoxLayout(frame)

        layout.setSpacing(8)

        layout.addWidget(
            self.heading("PATIENT INFORMATION")
        )

        self.subject_combo = QComboBox()

        self.subject_combo.addItems(
            self.allowed_subjects
        )

        layout.addWidget(self.subject_combo)

        load_button = QPushButton(
            "선택 환자 영상 열기"
        )

        load_button.clicked.connect(
            self.open_patient
        )

        layout.addWidget(load_button)

        self.patient_info = QLabel(
            "Patient ID: —\n\n"
            "Age: —\n"
            "Sex: —\n"
            "NIHSS: —"
        )

        self.patient_info.setWordWrap(True)

        layout.addWidget(self.patient_info)

        layout.addSpacing(15)

        layout.addWidget(
            self.heading("MEDICAL IMAGES")
        )

        self.modality_buttons = {}

        for modality in MODALITIES:

            button = QPushButton(modality)

            button.setCheckable(True)

            button.setEnabled(False)

            button.clicked.connect(
                lambda checked=False,
                m=modality:
                self.change_modality(m)
            )

            self.modality_buttons[
                modality
            ] = button

            layout.addWidget(button)

        layout.addSpacing(12)

        layout.addWidget(
            self.heading("IMAGE GEOMETRY")
        )

        self.geometry_label = QLabel(
            "Shape: —\n"
            "Orientation: —\n"
            "Spacing: —\n"
            "Grid QC: —"
        )

        self.geometry_label.setWordWrap(True)

        layout.addWidget(
            self.geometry_label
        )

        layout.addStretch()

        instructions = QLabel(
            "마우스 휠: 단면 이동\n"
            "Ctrl + 휠: 확대 / 축소\n"
            "마우스 드래그: 화면 이동\n"
            "영상 클릭: 좌표 동기화"
        )

        instructions.setStyleSheet(
            "color: #829AB2;"
        )

        layout.addWidget(instructions)

        return frame

    # --------------------------------------------------------
    # 중앙 의료영상 뷰어
    # --------------------------------------------------------

    def build_viewers(self):

        widget = QWidget()

        layout = QGridLayout(widget)

        layout.setContentsMargins(
            0, 0, 0, 0
        )

        layout.setSpacing(5)

        self.axial = SliceViewer(

            "AXIAL",

            axis=2,

            horizontal_axis=0,

            vertical_axis=1,

            parent_callback=self.update_coordinates
        )

        self.coronal = SliceViewer(

            "CORONAL",

            axis=1,

            horizontal_axis=0,

            vertical_axis=2,

            parent_callback=self.update_coordinates
        )

        self.sagittal = SliceViewer(

            "SAGITTAL",

            axis=0,

            horizontal_axis=1,

            vertical_axis=2,

            parent_callback=self.update_coordinates
        )

        self.viewers = [

            self.axial,

            self.coronal,

            self.sagittal
        ]

        layout.addWidget(
            self.axial, 0, 0
        )

        layout.addWidget(
            self.coronal, 0, 1
        )

        layout.addWidget(
            self.sagittal, 1, 0
        )

        # UI-05에서 PyVistaQt로 교체할 영역

        brain_panel = QFrame()

        brain_panel.setObjectName("viewer")

        brain_layout = QVBoxLayout(
            brain_panel
        )

        brain_layout.addWidget(
            self.heading("3D BRAIN MAP")
        )

        brain_layout.addStretch()

        placeholder = QLabel(
            "3D Brain Visualization\n\n"
            "UI-05에서 실제 환자 뇌 구조 연결"
        )

        placeholder.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        placeholder.setStyleSheet(
            "color: #71869B;"
        )

        brain_layout.addWidget(
            placeholder
        )

        brain_layout.addStretch()

        layout.addWidget(
            brain_panel, 1, 1
        )

        layout.setRowStretch(0, 1)

        layout.setRowStretch(1, 1)

        layout.setColumnStretch(0, 1)

        layout.setColumnStretch(1, 1)

        return widget

    # --------------------------------------------------------
    # 우측 AI 분석 패널
    # --------------------------------------------------------

    def build_right_panel(self):

        frame = self.panel()

        frame.setMinimumWidth(220)

        frame.setMaximumWidth(320)

        layout = QVBoxLayout(frame)

        layout.addWidget(
            self.heading("AI ANALYSIS")
        )

        layout.addSpacing(10)

        layout.addWidget(
            QLabel("예측 경색 부피")
        )

        volume = QLabel("— mL")

        volume.setObjectName("value")

        layout.addWidget(volume)

        layout.addSpacing(15)

        layout.addWidget(
            self.heading("REGIONAL ANALYSIS")
        )

        self.roi_table = QTableWidget(
            5, 2
        )

        self.roi_table.setHorizontalHeaderLabels([
            "뇌 영역",
            "예측 손상률"
        ])

        self.roi_table.verticalHeader().hide()

        self.roi_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )

        self.roi_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )

        self.roi_table.setMinimumHeight(190)

        for row, region in enumerate([

            "MCA",

            "기저핵",

            "두정엽",

            "측두엽",

            "후두엽"
        ]):

            self.roi_table.setItem(

                row,

                0,

                QTableWidgetItem(region)
            )

            self.roi_table.setItem(

                row,

                1,

                QTableWidgetItem("—")
            )

        layout.addWidget(self.roi_table)

        layout.addSpacing(15)

        layout.addWidget(
            self.heading("MODEL STATUS")
        )

        model_status = QLabel(
            "Not connected\n\n"
            "최종 모델 검증 후 연결"
        )

        model_status.setStyleSheet(
            "color: #D6AF73;"
        )

        layout.addWidget(model_status)

        layout.addSpacing(15)

        layout.addWidget(
            self.heading("CURSOR POSITION")
        )

        self.cursor_label = QLabel(
            "Voxel: —\n"
            "RAS mm: —\n"
            "Value: —"
        )

        self.cursor_label.setWordWrap(True)

        layout.addWidget(self.cursor_label)

        layout.addStretch()

        note = QLabel(
            "연구용 영상 분석 시스템\n"
            "임상적 진단에 사용하지 않음"
        )

        note.setStyleSheet(
            "color: #8497AA;"
        )

        layout.addWidget(note)

        return frame

    # --------------------------------------------------------
    # 환자 의료영상 불러오기
    # --------------------------------------------------------

    def open_patient(self):

        subject = self.subject_combo.currentText()

        QApplication.setOverrideCursor(
            Qt.CursorShape.WaitCursor
        )

        self.statusBar().showMessage(
            f"{subject} 영상 공간 검증 중..."
        )

        QApplication.processEvents()

        try:

            candidate = PatientImages(

                subject,

                set(self.allowed_subjects)
            )

        except Exception as e:

            self.statusBar().showMessage(
                "환자 영상 로딩 실패"
            )

            QMessageBox.critical(

                self,

                "의료영상 로딩 오류",

                str(e)
            )

            return

        finally:

            QApplication.restoreOverrideCursor()

        self.patient = candidate

        self.volume = candidate.volume

        self.coordinates = [

            size // 2

            for size in candidate.shape
        ]

        self.patient_info.setText(

            f"Patient ID:\n{subject}\n\n"

            "Age: —\n"

            "Sex: —\n"

            "NIHSS: —"
        )

        spacing_text = " × ".join(

            f"{v:.2f}"

            for v in candidate.spacing
        )

        geometry_text = (

            f"Shape: {candidate.shape}\n"

            f"Original: {candidate.original_orientation}\n"

            "Display: RAS\n"

            f"Spacing: {spacing_text} mm\n"

            "Grid QC: PASS\n"

            f"Oblique: {candidate.oblique}"
        )

        self.geometry_label.setText(
            geometry_text
        )

        for viewer in self.viewers:

            viewer.configure(

                candidate.shape,

                candidate.spacing
            )

        for button in self.modality_buttons.values():

            button.setEnabled(True)

        self.change_modality(

            "NCCT",

            reset_view=True
        )

    # --------------------------------------------------------
    # 영상 종류 변경
    # --------------------------------------------------------

    def change_modality(
        self,
        modality,
        reset_view=False
    ):

        if self.patient is None:

            return

        QApplication.setOverrideCursor(
            Qt.CursorShape.WaitCursor
        )

        try:

            volume = self.patient.load_volume(
                modality
            )

        except Exception as e:

            QMessageBox.critical(
                self,
                "영상 전환 오류",
                str(e)
            )

            self.update_modality_buttons()

            return

        finally:

            QApplication.restoreOverrideCursor()

        self.volume = volume

        self.update_modality_buttons()

        self.levels = self.get_display_levels(
            modality
        )

        self.lut = self.get_colormap(
            modality
        )

        self.refresh_views(
            reset_view=reset_view
        )

        warning = ""

        if self.patient.oblique:

            warning += " | Oblique voxel planes"

        if modality in [
            "CBF", "CBV", "MTT", "Tmax"
        ]:

            warning += " | 상대 표시 범위"

        self.statusBar().showMessage(

            f"{self.patient.subject}"

            f" | {modality}"

            f" | Grid QC PASS"

            f" | Invalid voxels: "

            f"{self.patient.invalid_count:,}"

            + warning
        )

    def update_modality_buttons(self):

        current = self.patient.current_modality

        for name, button in (
            self.modality_buttons.items()
        ):

            button.setChecked(
                name == current
            )

    # --------------------------------------------------------
    # 표시 밝기 및 컬러맵
    # --------------------------------------------------------

    def get_display_levels(
        self,
        modality
    ):

        if modality == "NCCT":

            # 뇌 CT 표시용 초기 밝기 범위
            # 임상적 병변 판정 기준으로 사용하지 않음

            return (0.0, 80.0)

        sample = self.volume[
            ::3, ::3, ::2
        ]

        finite = sample[
            np.isfinite(sample)
        ]

        if finite.size == 0:

            return (0.0, 1.0)

        low, high = np.percentile(

            finite,

            [2, 98]
        )

        if high <= low:

            high = low + 1.0

        return (
            float(low),
            float(high)
        )

    def get_colormap(
        self,
        modality
    ):

        if modality in [
            "NCCT", "CTA"
        ]:

            # 흑백 표시

            return None

        # 관류 영상 표시용 색상.
        # 위험도 확률이나 임상적 임계값이 아니다.

        positions = np.array([
            0.0,
            0.25,
            0.50,
            0.75,
            1.0
        ])

        colors = np.array([

            [0, 0, 35],

            [28, 68, 180],

            [35, 195, 200],

            [245, 215, 65],

            [225, 35, 35]
        ], dtype=np.ubyte)

        cmap = pg.ColorMap(
            positions,
            colors
        )

        return cmap.getLookupTable(
            0.0,
            1.0,
            256
        )

    # --------------------------------------------------------
    # 3개 단면 좌표 동기화
    # --------------------------------------------------------

    def update_coordinates(
        self,
        changed
    ):

        if self.patient is None:

            return

        for axis, value in changed.items():

            self.coordinates[axis] = int(

                np.clip(

                    value,

                    0,

                    self.patient.shape[axis] - 1
                )
            )

        self.refresh_views()

    def refresh_views(
        self,
        reset_view=False
    ):

        if self.volume is None:

            return

        for viewer in self.viewers:

            viewer.update_slice(

                self.volume,

                self.coordinates,

                self.levels,

                self.lut,

                reset_view=reset_view
            )

        x, y, z = self.coordinates

        world = nib.affines.apply_affine(

            self.patient.affine,

            [x, y, z]
        )

        value = self.volume[x, y, z]

        value_text = (

            f"{float(value):.3f}"

            if np.isfinite(value)

            else "평가 불가"
        )

        self.cursor_label.setText(

            f"Voxel: {x}, {y}, {z}\n"

            f"RAS mm:\n"

            f"{world[0]:.2f}, "

            f"{world[1]:.2f}, "

            f"{world[2]:.2f}\n"

            f"Value: {value_text}"
        )

    def reset_view(self):

        if self.patient is None:

            return

        self.coordinates = [

            size // 2

            for size in self.patient.shape
        ]

        self.refresh_views(
            reset_view=True
        )


# ============================================================
# 7. 프로그램 실행
# ============================================================

if __name__ == "__main__":

    app = QApplication(sys.argv)

    try:

        window = MainWindow()

        window.showMaximized()

    except Exception as error:

        QMessageBox.critical(

            None,

            "VIABRAIN 실행 오류",

            str(error)
        )

        sys.exit(1)

    sys.exit(app.exec())
