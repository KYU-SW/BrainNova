import os
import sys
import csv
import json

from pathlib import Path

os.environ["QT_API"] = "pyside6"

import numpy as np
import nibabel as nib
import pyvista as pv
import pyqtgraph as pg

from skimage.measure import marching_cubes
from pyvistaqt import QtInteractor

from PySide6.QtCore import Qt, QRectF

from PySide6.QtWidgets import (
    QApplication,
    QLabel,
    QPushButton,
    QComboBox,
    QCheckBox,
    QSlider,
    QVBoxLayout,
    QHBoxLayout,
    QFrame,
    QMessageBox,
    QTableWidgetItem,
    QHeaderView,
    QAbstractItemView,
    QScrollArea
)

# 기존 정상 작동 코드 재사용
from main_ui04_backup import (
    MainWindow as BaseMainWindow,
    BASE_ROOT
)


# ============================================================
# UI-05 ~ UI-07
# 실제 3D 뇌 지도 및 AI 예측 결과 통합
# ============================================================

BRAIN_ROOT = (
    BASE_ROOT
    / "27_90B_1_brain_domain_reconstruction_full_20261201_154050_295369"
    / "brain_domain_candidates"
)

PREDICTION_ROOT = (
    BASE_ROOT
    / "27_98_resenc_image_baseline_20261203_182424_044160"
)

OOF_ROOT = (
    PREDICTION_ROOT
    / "oof_predictions"
)

UI_ROOT = Path(__file__).resolve().parent

ROI_NAME_FILE = (
    UI_ROOT
    / "config"
    / "roi_label_names.csv"
)

ATLAS_FILES = {

    "Arterial Atlas":
        "arterial_affine_space-ncct.nii.gz",

    "Brainnetome Atlas":
        "brainnetome_affine_space-ncct.nii.gz"
}

ATLAS_COLORS = [

    "#56B4E9",
    "#E69F00",
    "#009E73",
    "#CC79A7",
    "#F0E442",
    "#0072B2",
    "#D55E00",
    "#8D8AE8",
    "#7DCBC4",
    "#D598B2",
    "#9FCB72",
    "#E8B87D"
]


# ============================================================
# 1. 공통 검증
# ============================================================

def require(condition, message):

    if not condition:

        raise RuntimeError(message)


def read_json(path):

    return json.loads(

        Path(path).read_text(
            encoding="utf-8-sig"
        )
    )


def verify_prediction_source():

    summary_path = (

        PREDICTION_ROOT

        / "26_최종검증요약.json"
    )

    require(

        summary_path.is_file(),

        "27-98 최종 검증 요약 파일이 없습니다."
    )

    summary = read_json(
        summary_path
    )

    require(

        summary["STEP"] == "27-98"

        and summary["OOF환자수"] == 71

        and summary["완료OuterFold"] == 5

        and summary["보관군접근수"] == 0

        and summary["기술적조건충족"],

        "27-98 개발군 OOF 결과 확인 실패"
    )

    print(
        "[PASS] 27-98 개발군 OOF 결과 확인"
    )

    return summary


# ============================================================
# 2. 실제 영상 및 마스크 공간 검증
# ============================================================

def load_aligned_volume(
    path,
    patient,
    kind="binary"
):

    path = Path(path)

    require(

        path.is_file(),

        f"파일이 없습니다:\n{path}"
    )

    image = nib.load(str(path))

    reference = patient.images["NCCT"]

    require(

        image.shape == reference.shape,

        f"영상 Shape 불일치:\n{path.name}"
    )

    require(

        np.isfinite(image.affine).all(),

        f"Affine 비유한값:\n{path.name}"
    )

    require(

        np.allclose(

            image.affine,

            reference.affine,

            atol=1e-4,

            rtol=0
        ),

        f"NCCT와 Affine 불일치:\n{path.name}"
    )

    require(

        image.header.get_xyzt_units()[0] == "mm",

        f"공간 단위 검증 실패:\n{path.name}"
    )

    data = image.get_fdata(

        dtype=np.float32,

        caching="unchanged"
    )

    require(

        np.isfinite(data).all(),

        f"마스크 비유한값 발견:\n{path.name}"
    )

    if kind == "binary":

        require(

            np.all(

                (data == 0)

                | (data == 1)
            ),

            f"이진 마스크 값 오류:\n{path.name}"
        )

        data = data.astype(
            np.uint8
        )

    elif kind == "atlas":

        require(

            np.all(data >= 0)

            and np.max(data) <= 100000

            and np.all(

                data == np.rint(data)
            ),

            f"Atlas Label 값 오류:\n{path.name}"
        )

        data = data.astype(
            np.int32
        )

    # 기존 2D 영상과 동일한 방향 변환
    # 새로운 보간이나 리샘플링은 수행하지 않음

    data = nib.orientations.apply_orientation(

        data,

        patient.orientation_transform
    )

    require(

        data.shape == patient.shape,

        f"RAS 변환 후 Shape 불일치:\n{path.name}"
    )

    data = np.ascontiguousarray(data)

    print(

        f"[PASS] {path.name}"

        f" | Shape={data.shape}"
    )

    return data


# ============================================================
# 3. 실제 3D Mesh 생성
# ============================================================

def mask_to_mesh(mask, affine):

    binary = np.asarray(
        mask,
        dtype=bool
    )

    if not binary.any():

        return None

    # 실제 마스크 Bounding Box만 추출하여
    # 전체 영상의 불필요한 연산을 줄인다.

    occupied = [

        np.flatnonzero(

            binary.any(

                axis=tuple(

                    j for j in range(3)

                    if j != i
                )
            )
        )

        for i in range(3)
    ]

    low = np.array([

        values[0]

        for values in occupied
    ])

    high = np.array([

        values[-1] + 1

        for values in occupied
    ])

    slices = tuple(

        slice(int(a), int(b))

        for a, b in zip(low, high)
    )

    cropped = binary[slices]

    # 가장자리에서도 닫힌 표면을 생성하도록
    # 0으로 Padding

    padded = np.pad(

        cropped.astype(np.uint8),

        pad_width=1,

        mode="constant",

        constant_values=0
    )

    vertices, faces, _, _ = marching_cubes(

        padded,

        level=0.5,

        step_size=1,

        allow_degenerate=False
    )

    # Padding 및 Crop 좌표를
    # 원본 RAS 배열 좌표로 복원

    vertices = (

        vertices.astype(np.float64)

        + low

        - 1.0
    )

    # 실제 환자의 물리적 공간 좌표(mm)
    # Voxel 간격과 Oblique Affine까지 반영

    world_vertices = nib.affines.apply_affine(

        affine,

        vertices
    )

    vtk_faces = np.column_stack([

        np.full(

            len(faces),

            3,

            dtype=np.int64
        ),

        faces.astype(np.int64)

    ]).ravel()

    mesh = pv.PolyData(

        world_vertices,

        vtk_faces
    )

    # 정량적 부피는 Mesh가 아닌
    # 실제 원본 voxel에서 계산한다.
    #
    # 임의 smoothing 또는 병변 제거는 하지 않는다.

    return mesh


# ============================================================
# 4. 검증된 ROI 이름 정보
# ============================================================

def load_roi_names():

    mapping = {}

    if not ROI_NAME_FILE.is_file():

        print(
            "[INFO] ROI 이름 매핑 파일 없음."
            " 실제 Atlas Label ID로 표시합니다."
        )

        return mapping

    with ROI_NAME_FILE.open(

        "r",

        encoding="utf-8-sig",

        newline=""
    ) as f:

        reader = csv.DictReader(f)

        require(

            {

                "atlas",

                "label",

                "name"

            }.issubset(reader.fieldnames or []),

            "ROI 이름 매핑 CSV 스키마 오류"
        )

        for row in reader:

            key = (

                row["atlas"].strip(),

                int(row["label"])
            )

            require(

                key not in mapping,

                "ROI 이름 중복"
            )

            mapping[key] = row["name"].strip()

    return mapping


# ============================================================
# 5. ROI 정량 분석
# ============================================================

def calculate_roi_statistics(

    atlas,

    brain,

    prediction,

    domain,

    voxel_ml
):

    # 분모:
    # Atlas와 환자 뇌 마스크의 교집합
    #
    # 손상률:
    # 추론 가능한 ROI 중 예측 양성 비율
    #
    # Coverage:
    # 전체 ROI 후보 중 추론 가능한 비율

    valid_roi = (

        (atlas > 0)

        & brain
    )

    labels = atlas[valid_roi]

    if labels.size == 0:

        return []

    total_count = np.bincount(
        labels
    )

    evaluable_count = np.bincount(

        atlas[

            valid_roi

            & domain
        ],

        minlength=len(total_count)
    )

    lesion_count = np.bincount(

        atlas[

            valid_roi

            & domain

            & prediction
        ],

        minlength=len(total_count)
    )

    results = []

    for label in np.flatnonzero(total_count):

        if label == 0:

            continue

        total = int(
            total_count[label]
        )

        evaluable = int(
            evaluable_count[label]
        )

        lesion = int(
            lesion_count[label]
        )

        require(

            0 <= lesion <= evaluable <= total,

            "ROI voxel 집계 오류"
        )

        results.append({

            "label": int(label),

            "total_voxels": total,

            "evaluable_voxels": evaluable,

            "lesion_voxels": lesion,

            "ROI_volume_mL":

                total * voxel_ml,

            "predicted_lesion_mL":

                lesion * voxel_ml,

            "predicted_damage_pct":

                100.0 * lesion / evaluable

                if evaluable > 0

                else None,

            "coverage_pct":

                100.0 * evaluable / total
        })

    return results


# ============================================================
# 6. 기존 프로그램 확장
# ============================================================

class MainWindow(BaseMainWindow):

    def __init__(self):

        super().__init__()

        self.setWindowTitle(

            "VIABRAIN | 3D Cerebral Tissue Fate Analysis"
        )

        self.prediction_summary = (
            verify_prediction_source()
        )

        self.roi_names = load_roi_names()

        self.statusBar().showMessage(

            "UI-05~07 | 환자 영상을 선택하세요."
        )

    # --------------------------------------------------------
    # 전체 글씨 및 좌우 패널 개선
    # --------------------------------------------------------

    def styles(self):

        return super().styles() + """

            QLabel {
                font-size: 13px;
            }

            QLabel#heading {
                font-size: 14px;
            }

            QLabel#viewerTitle {
                font-size: 14px;
            }

            QLabel#value {
                font-size: 25px;
            }

            QLabel#brand {
                font-size: 31px;
            }

            QPushButton {
                font-size: 13px;
                padding: 7px;
            }

            QCheckBox {
                spacing: 5px;
                font-size: 12px;
            }

            QScrollArea {
                border: none;
                background-color: #131D29;
            }
        """

    def scroll_panel(
        self,
        widget,
        minimum_width,
        maximum_width
    ):

        widget.setMaximumWidth(
            16777215
        )

        scroll = QScrollArea()

        scroll.setWidgetResizable(True)

        scroll.setWidget(widget)

        scroll.setMinimumWidth(
            minimum_width
        )

        scroll.setMaximumWidth(
            maximum_width
        )

        scroll.setHorizontalScrollBarPolicy(

            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )

        return scroll

    def build_left_panel(self):

        panel = super().build_left_panel()

        return self.scroll_panel(

            panel,

            230,

            340
        )

    # --------------------------------------------------------
    # 중앙 2D + 3D 화면
    # --------------------------------------------------------

    def build_viewers(self):

        widget = super().build_viewers()

        grid = widget.layout()

        # 기존 3D Placeholder 제거

        old_item = grid.itemAtPosition(

            1, 1
        )

        old_widget = old_item.widget()

        grid.removeWidget(old_widget)

        old_widget.deleteLater()

        # 분석 데이터 초기 상태

        self.brain_mask = None

        self.prediction_mask = None

        self.prediction_domain = None

        self.atlas = None

        self.roi_rows = []

        self.analysis_ready = False

        self.loading_analysis = False

        self.plotter = None

        self.brain_actor = None

        self.lesion_actor = None

        self.cursor_actor = None

        self.roi_actors = []

        self.picking_enabled = False

        # 기존 2D 뷰어에 Overlay 레이어 추가

        self.overlay_items = {}

        for viewer in self.viewers:

            overlay = pg.ImageItem(

                axisOrder="row-major"
            )

            overlay.setZValue(2)

            viewer.plot.addItem(overlay)

            overlay.hide()

            self.overlay_items[

                viewer.axis

            ] = overlay

        # 새로운 3D 패널

        self.brain_panel = QFrame()

        self.brain_panel.setObjectName(

            "viewer"
        )

        layout = QVBoxLayout(

            self.brain_panel
        )

        layout.setContentsMargins(

            6, 6, 6, 6
        )

        layout.setSpacing(4)

        title_row = QHBoxLayout()

        title_row.addWidget(

            self.heading("3D BRAIN MAP")
        )

        title_row.addStretch()

        self.load_3d_button = QPushButton(

            "3D / AI 결과 열기"
        )

        self.load_3d_button.setEnabled(False)

        self.load_3d_button.clicked.connect(

            self.load_analysis
        )

        title_row.addWidget(

            self.load_3d_button
        )

        layout.addLayout(title_row)

        # Atlas 선택

        controls = QHBoxLayout()

        self.atlas_combo = QComboBox()

        self.atlas_combo.addItems(

            list(ATLAS_FILES.keys())
        )

        self.atlas_combo.setEnabled(False)

        self.atlas_combo.currentTextChanged.connect(

            self.change_atlas
        )

        controls.addWidget(

            self.atlas_combo,

            stretch=1
        )

        self.roi_combo = QComboBox()

        self.roi_combo.addItem(

            "영역 선택", 0
        )

        self.roi_combo.setEnabled(False)

        self.roi_combo.currentIndexChanged.connect(

            self.show_selected_roi
        )

        controls.addWidget(

            self.roi_combo,

            stretch=1
        )

        layout.addLayout(controls)

        # 3D 화면 영역

        self.render_frame = QFrame()

        self.render_layout = QVBoxLayout(

            self.render_frame
        )

        self.render_layout.setContentsMargins(

            0, 0, 0, 0
        )

        self.render_placeholder = QLabel(

            "환자를 불러온 후\n\n"

            "'3D / AI 결과 열기'를 선택하세요."
        )

        self.render_placeholder.setAlignment(

            Qt.AlignmentFlag.AlignCenter
        )

        self.render_placeholder.setStyleSheet(

            "color: #829BB1;"
        )

        self.render_layout.addWidget(

            self.render_placeholder
        )

        layout.addWidget(

            self.render_frame,

            stretch=1
        )

        # 병변 표시 및 뇌 투명도

        bottom = QHBoxLayout()

        self.overlay_check = QCheckBox(

            "AI 병변"
        )

        self.overlay_check.setChecked(True)

        self.overlay_check.setEnabled(False)

        self.overlay_check.toggled.connect(

            self.toggle_prediction
        )

        bottom.addWidget(

            self.overlay_check
        )

        bottom.addWidget(

            QLabel("뇌 투명도")
        )

        self.brain_opacity = QSlider(

            Qt.Orientation.Horizontal
        )

        self.brain_opacity.setRange(

            5, 100
        )

        self.brain_opacity.setValue(25)

        self.brain_opacity.valueChanged.connect(

            self.update_brain_opacity
        )

        bottom.addWidget(

            self.brain_opacity,

            stretch=1
        )

        self.opacity_label = QLabel("25%")

        bottom.addWidget(

            self.opacity_label
        )

        reset_3d = QPushButton(

            "3D 초기화"
        )

        reset_3d.clicked.connect(

            self.reset_3d_camera
        )

        bottom.addWidget(reset_3d)

        layout.addLayout(bottom)

        self.brain_status = QLabel(

            "3D 데이터 연결 대기"
        )

        self.brain_status.setWordWrap(True)

        self.brain_status.setStyleSheet(

            "color: #8CA5BC; font-size: 11px;"
        )

        layout.addWidget(

            self.brain_status
        )

        grid.addWidget(

            self.brain_panel,

            1, 1
        )

        return widget

    # --------------------------------------------------------
    # 우측 ROI 분석 패널 확장
    # --------------------------------------------------------

    def build_right_panel(self):

        frame = super().build_right_panel()

        self.volume_label = frame.findChild(

            QLabel,

            "value"
        )

        self.model_status_label = None

        for label in frame.findChildren(QLabel):

            if label.text().startswith(

                "Not connected"
            ):

                self.model_status_label = label

        self.roi_table.clear()

        self.roi_table.setRowCount(0)

        self.roi_table.setColumnCount(4)

        self.roi_table.setHorizontalHeaderLabels([

            "영역",

            "병변 mL",

            "손상률",

            "Coverage"
        ])

        self.roi_table.setSelectionBehavior(

            QAbstractItemView.SelectionBehavior.SelectRows
        )

        self.roi_table.setSelectionMode(

            QAbstractItemView.SelectionMode.SingleSelection
        )

        self.roi_table.horizontalHeader().setSectionResizeMode(

            QHeaderView.ResizeMode.ResizeToContents
        )

        self.roi_table.horizontalHeader().setSectionResizeMode(

            0,

            QHeaderView.ResizeMode.Stretch
        )

        self.roi_table.setMinimumHeight(230)

        self.roi_table.cellClicked.connect(

            self.select_roi_from_table
        )

        return self.scroll_panel(

            frame,

            310,

            430
        )

    # --------------------------------------------------------
    # 환자 변경 시 이전 분석 결과 초기화
    # --------------------------------------------------------

    def clear_analysis(self):

        self.analysis_ready = False

        self.brain_mask = None

        self.prediction_mask = None

        self.prediction_domain = None

        self.atlas = None

        self.roi_rows = []

        self.brain_actor = None

        self.lesion_actor = None

        self.cursor_actor = None

        self.roi_actors = []

        for item in self.overlay_items.values():

            item.hide()

        self.atlas_combo.setEnabled(False)

        self.roi_combo.setEnabled(False)

        self.overlay_check.setEnabled(False)

        self.roi_combo.blockSignals(True)

        self.roi_combo.clear()

        self.roi_combo.addItem(

            "영역 선택", 0
        )

        self.roi_combo.blockSignals(False)

        self.roi_table.setRowCount(0)

        if self.volume_label is not None:

            self.volume_label.setText("— mL")

        if self.model_status_label is not None:

            self.model_status_label.setText(

                "Not connected"
            )

        self.brain_status.setText(

            "3D 데이터 연결 대기"
        )

        if self.plotter is not None:

            if self.picking_enabled:

                self.plotter.disable_picking()

                self.picking_enabled = False

            self.plotter.clear()

            self.plotter.render()

    def open_patient(self):

        previous_patient = self.patient

        self.clear_analysis()

        super().open_patient()

        # 기존 환자 로딩 성공 여부 확인

        if (

            self.patient is not None

            and self.patient is not previous_patient
        ):

            self.load_3d_button.setEnabled(True)

            self.brain_status.setText(

                "환자 영상 준비 완료 | 3D 분석 가능"
            )

        else:

            self.load_3d_button.setEnabled(

                self.patient is not None
            )

    # --------------------------------------------------------
    # 실제 3D 렌더링 환경 생성
    # --------------------------------------------------------

    def ensure_plotter(self):

        if self.plotter is not None:

            return

        self.plotter = QtInteractor(

            self.render_frame,

            auto_update=False,

            multi_samples=0
        )

        self.render_placeholder.hide()

        self.render_layout.addWidget(

            self.plotter.interactor
        )

        self.plotter.set_background(

            "#030609"
        )

        self.plotter.enable_trackball_style()

    # --------------------------------------------------------
    # 기존 OOF 예측 및 실제 뇌 마스크 로딩
    # --------------------------------------------------------

    def load_analysis(self):

        if (

            self.patient is None

            or self.loading_analysis
        ):

            return

        subject = self.patient.subject

        require(

            subject in self.allowed_subjects,

            "개발군 외 환자 접근 금지"
        )

        self.loading_analysis = True

        self.load_3d_button.setEnabled(False)

        QApplication.setOverrideCursor(

            Qt.CursorShape.WaitCursor
        )

        self.statusBar().showMessage(

            f"{subject} 3D 분석 준비 중..."
        )

        try:

            self.clear_analysis()

            brain_path = (

                BRAIN_ROOT

                / subject

                / "hdctbet_brain_domain_candidate.nii.gz"
            )

            prediction_path = (

                OOF_ROOT

                / subject

                / "prediction_mask.nii.gz"
            )

            domain_path = (

                OOF_ROOT

                / subject

                / "prediction_domain.nii.gz"
            )

            self.brain_mask = load_aligned_volume(

                brain_path,

                self.patient,

                "binary"

            ).astype(bool)

            self.prediction_mask = load_aligned_volume(

                prediction_path,

                self.patient,

                "binary"

            ).astype(bool)

            self.prediction_domain = load_aligned_volume(

                domain_path,

                self.patient,

                "binary"

            ).astype(bool)

            require(

                self.brain_mask.any(),

                "뇌 마스크가 비어 있습니다."
            )

            require(

                self.prediction_domain.any(),

                "추론 영역이 비어 있습니다."
            )

            require(

                not np.any(

                    self.prediction_mask

                    & ~self.prediction_domain
                ),

                "추론 영역 외부에 예측 병변 발견"
            )

            # 실제 물리적 voxel 부피
            # mm³ -> mL

            self.voxel_ml = (

                abs(

                    np.linalg.det(

                        self.patient.affine[:3, :3]
                    )
                )

                / 1000.0
            )

            require(

                np.isfinite(self.voxel_ml)

                and self.voxel_ml > 0,

                "Voxel 부피 계산 오류"
            )

            predicted_volume = (

                int(self.prediction_mask.sum())

                * self.voxel_ml
            )

            outside_brain_volume = (

                int(

                    np.count_nonzero(

                        self.prediction_mask

                        & ~self.brain_mask
                    )
                )

                * self.voxel_ml
            )

            if self.volume_label is not None:

                self.volume_label.setText(

                    f"{predicted_volume:.2f} mL"
                )

            if self.model_status_label is not None:

                self.model_status_label.setText(

                    "27-98 | Development OOF\n"

                    "Residual Encoder U-Net\n"

                    "저장된 실제 예측 결과\n"

                    "실시간 추론 아님"
                )

            # 실제 3D 표면 생성

            self.ensure_plotter()

            brain_mesh = mask_to_mesh(

                self.brain_mask,

                self.patient.affine
            )

            require(

                brain_mesh is not None,

                "3D 뇌 Mesh 생성 실패"
            )

            self.brain_actor = self.plotter.add_mesh(

                brain_mesh,

                name="brain_surface",

                color="#C7D3DD",

                opacity=(

                    self.brain_opacity.value()

                    / 100.0
                ),

                smooth_shading=False,

                pickable=True
            )

            lesion_mesh = mask_to_mesh(

                self.prediction_mask,

                self.patient.affine
            )

            if lesion_mesh is not None:

                self.lesion_actor = (

                    self.plotter.add_mesh(

                        lesion_mesh,

                        name="predicted_lesion",

                        color="#FF4949",

                        opacity=0.90,

                        smooth_shading=False,

                        pickable=True
                    )
                )

            # 2D와 연동되는 실제 RAS 좌표 표시

            marker = pv.Sphere(

                radius=1.8,

                center=(0, 0, 0),

                theta_resolution=12,

                phi_resolution=12
            )

            self.cursor_actor = self.plotter.add_mesh(

                marker,

                name="cursor_marker",

                color="#55E2E7",

                pickable=False
            )

            self.plotter.add_axes()

            self.plotter.view_isometric()

            self.plotter.reset_camera()

            self.analysis_ready = True

            self.overlay_check.setEnabled(True)

            self.overlay_check.setChecked(True)

            self.atlas_combo.setEnabled(True)

            self.roi_combo.setEnabled(True)

            # 3D Surface 선택 -> 2D 좌표 연동

            self.plotter.enable_surface_point_picking(

                callback=self.on_3d_pick,

                show_message=False,

                show_point=False,

                left_clicking=False,

                picker="cell"
            )

            self.picking_enabled = True

            self.change_atlas(

                self.atlas_combo.currentText()
            )

            self.toggle_prediction(True)

            self.refresh_views()

            self.brain_status.setText(

                "회전: 드래그 | 확대: 휠 | 위치 선택: 우클릭\n"

                "회색: 뇌 마스크 | 빨강: AI 예측"

                f" | 뇌 마스크 외 예측: "

                f"{outside_brain_volume:.2f} mL"
            )

            self.statusBar().showMessage(

                f"{subject} | 3D 및 27-98 OOF 결과 연결 완료"
            )

            print(

                "[PASS] 실제 3D 뇌 Mesh 생성"

                f" | {subject}"
            )

            print(

                "[RESULT] 예측 병변 부피:",

                f"{predicted_volume:.4f} mL"
            )

            print(

                "[RESULT] 뇌 마스크 외 예측 부피:",

                f"{outside_brain_volume:.4f} mL"
            )

        except Exception as error:

            self.clear_analysis()

            QMessageBox.critical(

                self,

                "3D 분석 오류",

                str(error)
            )

            self.statusBar().showMessage(

                "3D 분석 연결 실패"
            )

        finally:

            QApplication.restoreOverrideCursor()

            self.loading_analysis = False

            self.load_3d_button.setEnabled(

                self.patient is not None
            )

    # --------------------------------------------------------
    # Atlas 선택 및 ROI 정량 분석
    # --------------------------------------------------------

    def roi_name(self, label):

        key = (

            self.atlas_combo.currentText(),

            int(label)
        )

        return self.roi_names.get(

            key,

            f"ROI {label}"
        )

    def remove_roi_actors(self):

        if self.plotter is None:

            return

        for name in self.roi_actors:

            self.plotter.remove_actor(

                name,

                reset_camera=False,

                render=False
            )

        self.roi_actors = []

    def change_atlas(self, atlas_name):

        if not self.analysis_ready:

            return

        self.remove_roi_actors()

        self.atlas = None

        self.roi_rows = []

        self.roi_table.setRowCount(0)

        self.roi_combo.blockSignals(True)

        self.roi_combo.clear()

        self.roi_combo.addItem(

            "영역 선택", 0
        )

        self.roi_combo.blockSignals(False)

        try:

            path = (

                BASE_ROOT

                / self.patient.subject

                / ATLAS_FILES[atlas_name]
            )

            self.atlas = load_aligned_volume(

                path,

                self.patient,

                "atlas"
            )

            self.roi_rows = calculate_roi_statistics(

                self.atlas,

                self.brain_mask,

                self.prediction_mask,

                self.prediction_domain,

                self.voxel_ml
            )

            # 병변 부피 순으로 표시

            self.roi_rows.sort(

                key=lambda r:

                    r["predicted_lesion_mL"],

                reverse=True
            )

            self.roi_combo.blockSignals(True)

            self.roi_combo.clear()

            self.roi_combo.addItem(

                "영역 선택", 0
            )

            # 동맥 Atlas는 영역 수가 적을 때만
            # 전체 색상 구분 기능 제공

            if (

                atlas_name == "Arterial Atlas"

                and 0 < len(self.roi_rows) <= 24
            ):

                self.roi_combo.addItem(

                    "전체 동맥 영역", -1
                )

            self.roi_table.setRowCount(

                len(self.roi_rows)
            )

            for row, record in enumerate(

                self.roi_rows
            ):

                label = record["label"]

                name = self.roi_name(label)

                self.roi_combo.addItem(

                    name,

                    label
                )

                damage = (

                    f'{record["predicted_damage_pct"]:.2f}%'

                    if record["predicted_damage_pct"]

                    is not None

                    else "N/A"
                )

                values = [

                    name,

                    f'{record["predicted_lesion_mL"]:.2f}',

                    damage,

                    f'{record["coverage_pct"]:.1f}%'
                ]

                for column, value in enumerate(

                    values
                ):

                    item = QTableWidgetItem(

                        value
                    )

                    item.setData(

                        Qt.ItemDataRole.UserRole,

                        label
                    )

                    item.setToolTip(

                        f"Atlas Label: {label}\n"

                        f'ROI 부피: '

                        f'{record["ROI_volume_mL"]:.2f} mL\n'

                        "손상률은 추론 가능한 ROI 내\n"

                        "예측 양성 voxel 비율입니다."
                    )

                    self.roi_table.setItem(

                        row,

                        column,

                        item
                    )

            self.roi_combo.blockSignals(False)

            self.plotter.render()

            print(

                f"[PASS] {atlas_name}"

                f" | ROI {len(self.roi_rows)}개 분석"
            )

        except Exception as error:

            self.roi_combo.blockSignals(False)

            self.atlas = None

            self.roi_rows = []

            self.roi_table.setRowCount(0)

            self.roi_combo.clear()

            self.roi_combo.addItem(

                "영역 선택", 0
            )

            self.plotter.render()

            QMessageBox.warning(

                self,

                "Atlas 연결 오류",

                str(error)
            )

    # --------------------------------------------------------
    # 3D 영역 선택 및 표시
    # --------------------------------------------------------

    def show_selected_roi(self, index=None):

        if (

            not self.analysis_ready

            or self.atlas is None

            or self.plotter is None
        ):

            return

        self.remove_roi_actors()

        selected = self.roi_combo.currentData()

        if selected is None or selected == 0:

            self.plotter.render()

            return

        if selected == -1:

            labels = [

                row["label"]

                for row in self.roi_rows
            ]

        else:

            labels = [int(selected)]

        QApplication.setOverrideCursor(

            Qt.CursorShape.WaitCursor
        )

        try:

            for label in labels:

                region_mask = (

                    (self.atlas == label)

                    & self.brain_mask
                )

                mesh = mask_to_mesh(

                    region_mask,

                    self.patient.affine
                )

                if mesh is None:

                    continue

                color = ATLAS_COLORS[

                    label % len(ATLAS_COLORS)
                ]

                name = f"roi_{label}"

                self.plotter.add_mesh(

                    mesh,

                    name=name,

                    color=color,

                    opacity=0.42,

                    smooth_shading=False,

                    reset_camera=False,

                    pickable=True,

                    render=False
                )

                self.roi_actors.append(name)

            self.plotter.render()

        except Exception as error:

            self.remove_roi_actors()

            self.plotter.render()

            QMessageBox.warning(

                self,

                "ROI 시각화 오류",

                str(error)
            )

        finally:

            QApplication.restoreOverrideCursor()

    def select_roi_from_table(
        self,
        row,
        column
    ):

        item = self.roi_table.item(

            row,

            0
        )

        if item is None:

            return

        label = item.data(

            Qt.ItemDataRole.UserRole
        )

        index = self.roi_combo.findData(

            label
        )

        if index >= 0:

            self.roi_combo.setCurrentIndex(

                index
            )

    # --------------------------------------------------------
    # 2D 병변 Overlay
    # --------------------------------------------------------

    def refresh_views(
        self,
        reset_view=False
    ):

        super().refresh_views(

            reset_view=reset_view
        )

        if not self.analysis_ready:

            return

        self.refresh_prediction_overlay()

        self.update_3d_cursor()

    def refresh_prediction_overlay(self):

        if self.prediction_mask is None:

            return

        x, y, z = self.coordinates

        for viewer in self.viewers:

            overlay = self.overlay_items[

                viewer.axis
            ]

            if not self.overlay_check.isChecked():

                overlay.hide()

                continue

            if viewer.axis == 2:

                mask_slice = (

                    self.prediction_mask[:, :, z].T
                )

            elif viewer.axis == 1:

                mask_slice = (

                    self.prediction_mask[:, y, :].T
                )

            else:

                mask_slice = (

                    self.prediction_mask[x, :, :].T
                )

            rgba = np.zeros(

                mask_slice.shape + (4,),

                dtype=np.uint8
            )

            rgba[mask_slice] = [

                255,

                50,

                50,

                135
            ]

            overlay.setImage(

                rgba,

                autoLevels=False,

                levels=None
            )

            width = (

                mask_slice.shape[1]

                * self.patient.spacing[

                    viewer.horizontal_axis
                ]
            )

            height = (

                mask_slice.shape[0]

                * self.patient.spacing[

                    viewer.vertical_axis
                ]
            )

            overlay.setRect(

                QRectF(

                    0,

                    0,

                    width,

                    height
                )
            )

            overlay.show()

    def toggle_prediction(self, checked):

        if self.lesion_actor is not None:

            self.lesion_actor.SetVisibility(

                bool(checked)
            )

        self.refresh_prediction_overlay()

        if self.plotter is not None:

            self.plotter.render()

    # --------------------------------------------------------
    # 2D / 3D 실제 공간 좌표 연동
    # --------------------------------------------------------

    def update_3d_cursor(self):

        if self.cursor_actor is None:

            return

        world = nib.affines.apply_affine(

            self.patient.affine,

            self.coordinates
        )

        self.cursor_actor.SetPosition(

            float(world[0]),

            float(world[1]),

            float(world[2])
        )

        self.plotter.render()

    def on_3d_pick(self, point):

        if (

            not self.analysis_ready

            or point is None
        ):

            return

        point = np.asarray(

            point,

            dtype=np.float64
        )

        if (

            point.shape != (3,)

            or not np.isfinite(point).all()
        ):

            return

        inverse_affine = np.linalg.inv(

            self.patient.affine
        )

        voxel = nib.affines.apply_affine(

            inverse_affine,

            point
        )

        voxel = np.rint(

            voxel
        ).astype(int)

        shape = np.asarray(

            self.patient.shape
        )

        if (

            np.any(voxel < 0)

            or np.any(voxel >= shape)
        ):

            return

        self.update_coordinates({

            0: int(voxel[0]),

            1: int(voxel[1]),

            2: int(voxel[2])
        })

    # --------------------------------------------------------
    # 3D 투명도 / 카메라
    # --------------------------------------------------------

    def update_brain_opacity(self, value):

        self.opacity_label.setText(

            f"{value}%"
        )

        if self.brain_actor is not None:

            self.brain_actor.GetProperty().SetOpacity(

                value / 100.0
            )

            self.plotter.render()

    def reset_3d_camera(self):

        if self.plotter is None:

            return

        self.plotter.view_isometric()

        self.plotter.reset_camera()

        self.plotter.render()

    # --------------------------------------------------------
    # 프로그램 종료
    # --------------------------------------------------------

    def closeEvent(self, event):

        if self.plotter is not None:

            self.plotter.close()

        super().closeEvent(event)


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
