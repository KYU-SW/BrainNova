import os
import sys
import traceback

os.environ["QT_API"] = "pyside6"

import numpy as np
import pyqtgraph as pg

from scipy.ndimage import binary_erosion

from PySide6.QtCore import (
    Qt,
    QRectF,
    QTimer
)

from PySide6.QtWidgets import (
    QApplication,
    QLabel,
    QPushButton,
    QComboBox,
    QFrame,
    QVBoxLayout,
    QHBoxLayout,
    QButtonGroup,
    QTableWidgetItem,
    QHeaderView,
    QMessageBox
)

from main_ui07_v2_backup import (
    MainWindow as PreviousMainWindow,
    ORIGINAL_MESH_FUNCTION
)


# ============================================================
# UI-05~07 FINAL
# 실제 의료영상 중심 분석 인터페이스 개선
#
# 1. 불필요한 AI 색상 선택 제거
# 2. AI 예측 / 실제 병변 / 비교 분석 모드
# 3. TP / FP / FN 고정 색상 적용
# 4. ROI 필터 및 정렬 기능
# 5. 3D 렌더링 및 기존 기능 유지
# ============================================================


# ============================================================
# 1. 고정 색상 설정
# ============================================================

COLORS = {

    "AI": (255, 73, 96),

    "REFERENCE": (64, 191, 255),

    "TP": (66, 211, 146),

    "FP": (255, 73, 96),

    "FN": (64, 191, 255)
}

COLORS_HEX = {

    "AI": "#FF4960",

    "REFERENCE": "#40BFFF",

    "TP": "#42D392",

    "FP": "#FF4960",

    "FN": "#40BFFF"
}


# ============================================================
# 2. 메인 프로그램
# ============================================================

class MainWindow(PreviousMainWindow):

    def __init__(self):

        # 기존 초기화 과정에서 호출되는
        # 메서드에 필요한 변수를 먼저 선언한다.

        self.display_mode = "AI"

        self.comparison_actors = {}

        self.comparison_masks = {}

        self.comparison_mesh_ready = False

        self.mode_switching = False

        self.roi_controls_ready = False

        self.mode_buttons_ready = False

        self.legend_labels = {}

        super().__init__()

        self.setWindowTitle(

            "VIABRAIN | Cerebral Tissue Fate Workstation"
        )

        self.overlay_rgb = COLORS["AI"]

        self.remove_color_controls()

        self.build_comparison_controls()

        self.build_roi_controls()

        self.update_mode_controls()

        self.update_legend()

        self.statusBar().showMessage(

            "VIABRAIN | 환자 의료영상 선택 대기"
        )


    # ========================================================
    # 3. 전체 UI 디자인 개선
    # ========================================================

    def styles(self):

        return super().styles() + """

            QLabel#brand {
                font-size: 34px;
                font-weight: bold;
                color: #72BDE8;
            }

            QLabel#heading {
                font-size: 15px;
                font-weight: bold;
            }

            QLabel#viewerTitle {
                font-size: 15px;
                font-weight: bold;
                color: #A7CDE9;
            }

            QLabel#value {
                font-size: 28px;
                font-weight: bold;
                color: #72BDE8;
            }

            QLabel#comparisonValue {
                font-size: 15px;
                font-weight: bold;
            }

            QPushButton#modeButton {
                background-color: #182838;
                border: 1px solid #354B60;
                border-radius: 4px;
                color: #DCE7F0;
                padding: 9px;
                font-size: 13px;
            }

            QPushButton#modeButton:checked {
                background-color: #246B9E;
                border-color: #72BDE8;
                color: white;
                font-weight: bold;
            }

            QPushButton#modeButton:disabled {
                background-color: #131B25;
                color: #617184;
                border-color: #202D3B;
            }

            QLabel#legendText {
                font-size: 12px;
            }

            QTableWidget {
                font-size: 13px;
                alternate-background-color: #172331;
            }

            QHeaderView::section {
                padding: 7px;
                font-size: 12px;
                font-weight: bold;
            }

            QComboBox {
                padding: 6px;
                font-size: 13px;
            }
        """


    # ========================================================
    # 4. 기존 색상 선택 기능 제거
    # ========================================================

    def remove_color_controls(self):

        if hasattr(self, "overlay_color_combo"):

            combo = self.overlay_color_combo

            combo.blockSignals(True)

            try:

                combo.currentTextChanged.disconnect(

                    self.change_overlay_color
                )

            except Exception:

                pass

            combo.hide()

            # 이전 클래스가 currentText()를 호출하므로
            # 객체 자체는 유지하고 화면에서만 제거한다.

        for label in self.brain_panel.findChildren(QLabel):

            if label.text().strip() == "AI 색상":

                label.hide()

        # 기존 표시 체크박스 대신
        # 하나의 분석 모드로 제어한다.

        self.overlay_check.hide()

        self.reference_check.hide()

        self.overlay_rgb = COLORS["AI"]


    # ========================================================
    # 5. AI / 실제 병변 / 비교 분석 버튼
    # ========================================================

    def build_comparison_controls(self):

        self.mode_group = QButtonGroup(self)

        self.mode_group.setExclusive(True)

        controls = QFrame()

        layout = QVBoxLayout(controls)

        layout.setContentsMargins(

            2, 2, 2, 2
        )

        layout.setSpacing(5)

        title = QLabel("LESION DISPLAY MODE")

        title.setStyleSheet(

            "color: #A7BED2;"
            "font-weight: bold;"
            "font-size: 12px;"
        )

        layout.addWidget(title)

        button_layout = QHBoxLayout()

        self.mode_buttons = {}

        for key, title in [

            ("AI", "AI 예측"),

            ("REFERENCE", "실제 병변"),

            ("COMPARE", "비교 분석")
        ]:

            button = QPushButton(title)

            button.setObjectName("modeButton")

            button.setCheckable(True)

            button.clicked.connect(

                lambda checked=False, mode=key:

                    self.set_display_mode(mode)
            )

            self.mode_group.addButton(button)

            self.mode_buttons[key] = button

            button_layout.addWidget(button)

        self.mode_buttons["AI"].setChecked(True)

        layout.addLayout(button_layout)

        # 고정 색상 범례

        legend_layout = QVBoxLayout()

        for key in [

            "AI",

            "REFERENCE",

            "FP",

            "FN",

            "TP"
        ]:

            label = QLabel()

            label.setObjectName("legendText")

            label.setStyleSheet(

                f"color: {COLORS_HEX[key]};"
            )

            self.legend_labels[key] = label

            legend_layout.addWidget(label)

        layout.addLayout(legend_layout)

        self.brain_panel.layout().addWidget(

            controls
        )

        self.mode_buttons_ready = True


    # ========================================================
    # 6. 표시 모드 버튼 상태
    # ========================================================

    def update_mode_controls(self):

        if not self.mode_buttons_ready:

            return

        ready = bool(self.analysis_ready)

        reference_available = (

            self.reference_mask is not None
        )

        self.mode_buttons["AI"].setEnabled(

            ready
        )

        # 개발군의 정답 비교 기능을 유지한다.
        # 실제 병변이 로딩되지 않았으면
        # 클릭 시 기존 DWI 비교 기능을 실행한다.

        self.mode_buttons["REFERENCE"].setEnabled(

            ready
        )

        self.mode_buttons["COMPARE"].setEnabled(

            ready
        )

        for mode, button in self.mode_buttons.items():

            button.blockSignals(True)

            button.setChecked(

                mode == self.display_mode
            )

            button.blockSignals(False)

        if ready and not reference_available:

            self.mode_buttons["COMPARE"].setToolTip(

                "개발군 실제 DWI 정답을 불러온 후 비교"
            )

        else:

            self.mode_buttons["COMPARE"].setToolTip(

                "위양성, 누락 병변, 일치 영역 비교"
            )


    # ========================================================
    # 7. 고정 범례 표시
    # ========================================================

    def update_legend(self):

        if not self.mode_buttons_ready:

            return

        for label in self.legend_labels.values():

            label.hide()

        if self.display_mode == "AI":

            label = self.legend_labels["AI"]

            label.setText(

                "■ AI 예측 경색 영역"
            )

            label.show()

        elif self.display_mode == "REFERENCE":

            label = self.legend_labels["REFERENCE"]

            label.setText(

                "■ 실제 DWI 정답 병변"
            )

            label.show()

        elif self.display_mode == "COMPARE":

            descriptions = {

                "FP": "■ FP : AI만 예측한 영역",

                "FN": "■ FN : 놓친 실제 병변",

                "TP": "■ TP : 실제 병변과 일치"
            }

            for key, description in descriptions.items():

                label = self.legend_labels[key]

                label.setText(description)

                label.show()


    # ========================================================
    # 8. 실제 병변 / 예측 병변 분리
    # ========================================================

    def make_comparison_masks(self):

        if (

            self.prediction_mask is None

            or self.reference_mask is None
        ):

            return False

        pred = np.asarray(

            self.prediction_mask,

            dtype=bool
        )

        ref = np.asarray(

            self.reference_mask,

            dtype=bool
        )

        if pred.shape != ref.shape:

            raise RuntimeError(

                "예측 및 실제 병변 Shape 불일치"
            )

        # 원본 Mask를 변경하지 않고
        # 비교용 Mask를 별도로 생성한다.

        tp = pred & ref

        fp = pred & ~ref

        fn = ~pred & ref

        # 서로 중복되는 영역이 없어야 한다.

        if (

            np.any(tp & fp)

            or np.any(tp & fn)

            or np.any(fp & fn)
        ):

            raise RuntimeError(

                "TP / FP / FN 영역 중복 오류"
            )

        # 기존 예측 및 실제 정답이
        # 정확하게 보존됐는지 확인한다.

        if not np.array_equal(

            tp | fp,

            pred
        ):

            raise RuntimeError(

                "AI 예측 마스크 보존 검증 실패"
            )

        if not np.array_equal(

            tp | fn,

            ref
        ):

            raise RuntimeError(

                "실제 정답 마스크 보존 검증 실패"
            )

        self.comparison_masks = {

            "TP": tp,

            "FP": fp,

            "FN": fn
        }

        # 기존 비교 지표와 교차 검증

        if self.comparison_result is not None:

            for key, mask in self.comparison_masks.items():

                actual = int(

                    np.count_nonzero(mask)
                )

                expected = int(

                    self.comparison_result[key]
                )

                if actual != expected:

                    raise RuntimeError(

                        f"{key} voxel 집계 불일치"
                    )

        print(

            "[PASS] TP / FP / FN 원본 보존 검증"
        )

        for key, mask in self.comparison_masks.items():

            volume = (

                np.count_nonzero(mask)

                * self.voxel_ml
            )

            print(

                f"[RESULT] {key}: "

                f"{volume:.4f} mL"
            )

        return True


    # ========================================================
    # 9. 비교 분석용 실제 3D Mesh
    # ========================================================

    def ensure_comparison_meshes(self):

        if self.comparison_mesh_ready:

            return True

        if self.plotter is None:

            return False

        if not self.comparison_masks:

            if not self.make_comparison_masks():

                return False

        QApplication.setOverrideCursor(

            Qt.CursorShape.WaitCursor
        )

        created = {}

        try:

            for key in ["FP", "FN", "TP"]:

                mask = self.comparison_masks[key]

                if not mask.any():

                    created[key] = None

                    continue

                # 실제 연결성분과 중첩 구조 보존을 위해
                # TP/FP/FN에는 별도 smoothing을 적용하지 않는다.

                mesh = ORIGINAL_MESH_FUNCTION(

                    mask,

                    self.patient.affine
                )

                if mesh is None:

                    created[key] = None

                    continue

                actor = self.plotter.add_mesh(

                    mesh,

                    name=f"comparison_{key}",

                    color=COLORS_HEX[key],

                    opacity=0.95,

                    smooth_shading=False,

                    reset_camera=False,

                    pickable=True,

                    render=False
                )

                actor.SetVisibility(False)

                created[key] = actor

            self.comparison_actors = created

            self.comparison_mesh_ready = True

            print(

                "[PASS] 실제 3D 병변 비교 Mesh 생성"
            )

            return True

        except Exception:

            for key, actor in created.items():

                if actor is not None:

                    self.plotter.remove_actor(

                        f"comparison_{key}",

                        reset_camera=False,

                        render=False
                    )

            self.comparison_actors = {}

            self.comparison_mesh_ready = False

            raise

        finally:

            QApplication.restoreOverrideCursor()


    # ========================================================
    # 10. 병변 분석 모드 변경
    # ========================================================

    def set_display_mode(self, mode):

        if not self.analysis_ready:

            self.update_mode_controls()

            return

        if self.mode_switching:

            return

        if mode not in [

            "AI",

            "REFERENCE",

            "COMPARE"
        ]:

            return

        old_mode = self.display_mode

        self.mode_switching = True

        try:

            if mode in [

                "REFERENCE",

                "COMPARE"
            ]:

                if self.reference_mask is None:

                    super().load_reference_comparison()

                if self.reference_mask is None:

                    self.display_mode = old_mode

                    return

            if mode == "COMPARE":

                if not self.ensure_comparison_meshes():

                    self.display_mode = old_mode

                    return

            self.display_mode = mode

            self.apply_display_mode()

        except Exception as error:

            self.display_mode = old_mode

            QMessageBox.warning(

                self,

                "병변 비교 오류",

                str(error)
            )

            self.apply_display_mode()

        finally:

            self.mode_switching = False

            self.update_mode_controls()


    # ========================================================
    # 11. 2D / 3D 표시 상태 동기화
    # ========================================================

    def apply_display_mode(self):

        if not self.analysis_ready:

            return

        mode = self.display_mode

        # 기존 전체 AI 병변 Actor

        if self.lesion_actor is not None:

            rgb = tuple(

                x / 255.0

                for x in COLORS["AI"]
            )

            self.lesion_actor.GetProperty().SetColor(

                *rgb
            )

            self.lesion_actor.SetVisibility(

                mode == "AI"
            )

        # 기존 실제 DWI 병변 Actor

        if self.reference_actor is not None:

            rgb = tuple(

                x / 255.0

                for x in COLORS["REFERENCE"]
            )

            self.reference_actor.GetProperty().SetColor(

                *rgb
            )

            self.reference_actor.SetVisibility(

                mode == "REFERENCE"
            )

        # 비교 모드 전용 TP / FP / FN Actor

        for actor in self.comparison_actors.values():

            if actor is not None:

                actor.SetVisibility(

                    mode == "COMPARE"
                )

        self.refresh_prediction_overlay()

        self.update_legend()

        self.update_mode_controls()

        if self.plotter is not None:

            self.plotter.render()

        self.update_brain_status()

        self.update_comparison_note()


    # ========================================================
    # 12. 3D 안내 문구 변경
    # ========================================================

    def update_brain_status(self):

        if not self.analysis_ready:

            return

        text = (

            "드래그: 회전 | 휠: 확대·축소 | "

            "우클릭: 위치 선택\n"
        )

        if self.display_mode == "AI":

            text += "빨간색: AI 예측 경색 영역"

        elif self.display_mode == "REFERENCE":

            text += "하늘색: 실제 DWI 정답 병변"

        else:

            text += (

                "빨강: 위양성 | "

                "하늘색: 미탐지 | "

                "초록: 일치 영역"
            )

        outside_brain = (

            np.count_nonzero(

                self.prediction_mask

                & ~self.brain_mask
            )

            * self.voxel_ml
        )

        text += (

            f"\n뇌 마스크 외 예측: "

            f"{outside_brain:.2f} mL"
        )

        self.brain_status.setText(text)


    # ========================================================
    # 13. 실제 병변 비교 결과 안내
    # ========================================================

    def update_comparison_note(self):

        if not hasattr(self, "comparison_note"):

            return

        if self.comparison_result is None:

            self.comparison_note.setText(

                "개발군 DWI 정답 비교 전용\n"

                "새로운 환자에서는 실제 정답 필요"
            )

            return

        tp_ml = (

            self.comparison_result["TP"]

            * self.voxel_ml
        )

        fp_ml = (

            self.comparison_result["FP"]

            * self.voxel_ml
        )

        fn_ml = (

            self.comparison_result["FN"]

            * self.voxel_ml
        )

        self.comparison_note.setText(

            f"일치 병변(TP): {tp_ml:.2f} mL\n"

            f"위양성(FP): {fp_ml:.2f} mL\n"

            f"누락 병변(FN): {fn_ml:.2f} mL\n"

            "개발군 OOF 평가 결과"
        )


    # ========================================================
    # 14. 3D 및 2D 공통 표시 Mask
    # ========================================================

    def get_active_masks(self):

        if self.display_mode == "AI":

            if self.prediction_mask is None:

                return []

            return [

                (

                    self.prediction_mask,

                    COLORS["AI"]
                )
            ]

        if self.display_mode == "REFERENCE":

            if self.reference_mask is None:

                return []

            return [

                (

                    self.reference_mask,

                    COLORS["REFERENCE"]
                )
            ]

        if self.display_mode == "COMPARE":

            return [

                (

                    self.comparison_masks[key],

                    COLORS[key]
                )

                for key in ["FP", "FN", "TP"]

                if key in self.comparison_masks
            ]

        return []


    # ========================================================
    # 15. 의료영상 Slice 추출
    # ========================================================

    def extract_slice(self, mask, axis):

        x, y, z = self.coordinates

        if axis == 2:

            return mask[:, :, z].T

        elif axis == 1:

            return mask[:, y, :].T

        return mask[x, :, :].T


    # ========================================================
    # 16. 실제 2D 병변 Overlay
    # ========================================================

    def refresh_prediction_overlay(self):

        if not getattr(self, "analysis_ready", False):

            return

        if self.patient is None:

            return

        active_masks = self.get_active_masks()

        modality = self.patient.current_modality

        perfusion_mode = modality in [

            "CBF",

            "CBV",

            "MTT",

            "Tmax"
        ]

        for viewer in self.viewers:

            overlay = self.overlay_items[viewer.axis]

            if not active_masks:

                overlay.hide()

                continue

            first_mask = self.extract_slice(

                active_masks[0][0],

                viewer.axis
            )

            rgba = np.zeros(

                first_mask.shape + (4,),

                dtype=np.uint8
            )

            for mask, color in active_masks:

                mask_slice = self.extract_slice(

                    mask,

                    viewer.axis
                ).astype(bool)

                if perfusion_mode:

                    # 관류 컬러맵을 가리지 않도록
                    # 병변 윤곽선만 표시한다.

                    eroded = binary_erosion(

                        mask_slice,

                        iterations=1,

                        border_value=0
                    )

                    boundary = (

                        mask_slice & ~eroded
                    )

                    rgba[boundary] = [

                        *color,

                        255
                    ]

                else:

                    # 일반 NCCT 및 CTA에서는
                    # 반투명 병변 영역을 표시한다.

                    rgba[mask_slice] = [

                        *color,

                        155
                    ]

            overlay.setImage(

                rgba,

                autoLevels=False,

                levels=None
            )

            width = (

                rgba.shape[1]

                * self.patient.spacing[

                    viewer.horizontal_axis
                ]
            )

            height = (

                rgba.shape[0]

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

        # 기존 별도 reference Overlay가
        # 중복 표시되지 않도록 숨긴다.

        for overlay in self.reference_overlays.values():

            overlay.hide()


    # ========================================================
    # 17. 기존 Overlay 관련 메서드 재정의
    # ========================================================

    def refresh_reference_overlay(self):

        for overlay in self.reference_overlays.values():

            overlay.hide()

        if getattr(self, "analysis_ready", False):

            self.refresh_prediction_overlay()

    def toggle_prediction(self, checked):

        if not getattr(self, "analysis_ready", False):

            return

        self.apply_display_mode()

    def toggle_reference(self, checked):

        if not getattr(self, "analysis_ready", False):

            return

        if self.mode_switching:

            return

        if self.display_mode == "REFERENCE":

            self.apply_display_mode()

    def change_overlay_color(self, name=None):

        # 사용자 선택과 관계없이 고정된 색상 사용

        self.overlay_rgb = COLORS["AI"]

        if getattr(self, "analysis_ready", False):

            self.apply_display_mode()


    # ========================================================
    # 18. 실제 병변 비교 버튼 연결
    # ========================================================

    def load_reference_comparison(self):

        if not self.analysis_ready:

            return

        self.set_display_mode("COMPARE")


    # ========================================================
    # 19. ROI 표시 옵션
    # ========================================================

    def build_roi_controls(self):

        parent = self.roi_table.parentWidget()

        layout = parent.layout()

        table_index = layout.indexOf(

            self.roi_table
        )

        controls = QFrame()

        box = QVBoxLayout(controls)

        box.setContentsMargins(

            0, 0, 0, 0
        )

        box.setSpacing(4)

        # 표시 영역 선택

        self.roi_filter = QComboBox()

        self.roi_filter.addItems([

            "병변 존재 영역",

            "전체 영역"
        ])

        self.roi_filter.currentIndexChanged.connect(

            self.refresh_roi_table
        )

        box.addWidget(

            self.roi_filter
        )

        # ROI 정렬 방식 선택

        self.roi_sort = QComboBox()

        self.roi_sort.addItems([

            "예측 병변 부피순",

            "예측 손상률순",

            "영역 번호순"
        ])

        self.roi_sort.currentIndexChanged.connect(

            self.refresh_roi_table
        )

        box.addWidget(

            self.roi_sort
        )

        self.roi_summary_label = QLabel(

            "ROI 분석 대기"
        )

        self.roi_summary_label.setWordWrap(

            True
        )

        self.roi_summary_label.setStyleSheet(

            "color: #9DB4C9;"

            "font-size: 12px;"
        )

        box.addWidget(

            self.roi_summary_label
        )

        if table_index >= 0:

            layout.insertWidget(

                table_index,

                controls
            )

        else:

            layout.addWidget(controls)

        self.roi_table.setAlternatingRowColors(

            True
        )

        self.roi_table.setHorizontalHeaderLabels([

            "뇌 영역",

            "병변 mL",

            "예측 손상률",

            "추론 포함률"
        ])

        self.roi_table.horizontalHeader().setSectionResizeMode(

            QHeaderView.ResizeMode.ResizeToContents
        )

        self.roi_table.horizontalHeader().setSectionResizeMode(

            0,

            QHeaderView.ResizeMode.Stretch
        )

        self.roi_controls_ready = True


    # ========================================================
    # 20. ROI 필터 및 정렬
    # ========================================================

    def refresh_roi_table(self, index=None):

        if not self.roi_controls_ready:

            return

        if not self.roi_rows:

            self.roi_table.setRowCount(0)

            self.roi_summary_label.setText(

                "ROI 분석 대기"
            )

            return

        # 기존 전체 ROI 자료를 보존한 채
        # 화면 표시 대상만 변경한다.

        all_rows = list(self.roi_rows)

        positive_rows = [

            row for row in all_rows

            if row["lesion_voxels"] > 0
        ]

        if self.roi_filter.currentIndex() == 0:

            visible = positive_rows.copy()

        else:

            visible = all_rows.copy()

        sort_mode = self.roi_sort.currentIndex()

        if sort_mode == 0:

            visible.sort(

                key=lambda row:

                    row["predicted_lesion_mL"],

                reverse=True
            )

        elif sort_mode == 1:

            visible.sort(

                key=lambda row:

                    row["predicted_damage_pct"]

                    if row["predicted_damage_pct"]

                    is not None

                    else -1,

                reverse=True
            )

        else:

            visible.sort(

                key=lambda row:

                    row["label"]
            )

        self.roi_table.setRowCount(

            len(visible)
        )

        for row_number, record in enumerate(visible):

            label_id = record["label"]

            region_name = self.roi_name(label_id)

            damage = record["predicted_damage_pct"]

            damage_text = (

                f"{damage:.2f}%"

                if damage is not None

                else "N/A"
            )

            values = [

                region_name,

                f'{record["predicted_lesion_mL"]:.2f}',

                damage_text,

                f'{record["coverage_pct"]:.1f}%'
            ]

            for column, value in enumerate(values):

                item = QTableWidgetItem(value)

                item.setData(

                    Qt.ItemDataRole.UserRole,

                    label_id
                )

                if column > 0:

                    item.setTextAlignment(

                        Qt.AlignmentFlag.AlignCenter
                    )

                if column == 2:

                    if damage is not None:

                        if record["lesion_voxels"] > 0:

                            item.setForeground(

                                pg.mkBrush(

                                    "#FF8994"
                                )
                            )

                item.setToolTip(

                    f"Atlas ID: {label_id}\n"

                    f'ROI 부피: '

                    f'{record["ROI_volume_mL"]:.2f} mL\n'

                    "예측 손상률은 해당 ROI 내 "

                    "예측 양성 voxel 비율입니다.\n"

                    "추론 포함률은 정확도가 아닙니다."
                )

                self.roi_table.setItem(

                    row_number,

                    column,

                    item
                )

        self.roi_table.scrollToTop()

        self.roi_summary_label.setText(

            f"병변 존재 영역: "

            f"{len(positive_rows)} / {len(all_rows)}개\n"

            f"현재 표시: {len(visible)}개"
        )

        if not visible:

            self.roi_summary_label.setText(

                f"병변 존재 영역: "

                f"{len(positive_rows)} / {len(all_rows)}개\n"

                "선택 조건에 해당하는 ROI 없음"
            )


    # ========================================================
    # 21. Atlas 변경 시 ROI 화면 갱신
    # ========================================================

    def change_atlas(self, atlas_name):

        super().change_atlas(atlas_name)

        if self.roi_controls_ready:

            self.refresh_roi_table()


    # ========================================================
    # 22. 환자 변경 시 이전 비교 결과 제거
    # ========================================================

    def clear_analysis(self):

        self.display_mode = "AI"

        self.comparison_actors = {}

        self.comparison_masks = {}

        self.comparison_mesh_ready = False

        super().clear_analysis()

        if self.mode_buttons_ready:

            self.update_mode_controls()

            self.update_legend()

        if self.roi_controls_ready:

            self.roi_summary_label.setText(

                "ROI 분석 대기"
            )


    # ========================================================
    # 23. 기존 3D 분석 기능 유지
    # ========================================================

    def load_analysis(self):

        self.display_mode = "AI"

        super().load_analysis()

        if not self.analysis_ready:

            self.update_mode_controls()

            return

        self.apply_display_mode()

        self.refresh_roi_table()

        self.update_mode_controls()

        self.update_brain_status()

        self.update_comparison_note()

        QTimer.singleShot(

            250,

            self.reset_3d_camera
        )

        print(

            "[PASS] 고정 색상 의료영상 분석 준비 완료"
        )


    # ========================================================
    # 24. 3D 뇌 화면 크기 확대
    # ========================================================

    def reset_3d_camera(self):

        if self.plotter is None:

            return

        if self.brain_actor is None:

            return

        try:

            bounds = self.brain_actor.GetBounds()

            self.plotter.view_isometric(

                render=False
            )

            self.plotter.reset_camera(

                bounds=bounds,

                render=False
            )

            # 뇌가 너무 작게 표시되지 않도록
            # 환자별 뇌 크기 기준으로 확대한다.

            self.plotter.camera.zoom(1.25)

            self.plotter.renderer.ResetCameraClippingRange()

            self.plotter.render()

        except Exception as error:

            print(

                "[WARNING] 3D camera:",

                error
            )

            super().reset_3d_camera()


    # ========================================================
    # 25. 관류 영상 변경 시 안내 갱신
    # ========================================================

    def change_modality(

        self,

        modality,

        reset_view=False
    ):

        super().change_modality(

            modality,

            reset_view=reset_view
        )

        if not self.analysis_ready:

            return

        if self.patient.current_modality != modality:

            return

        self.refresh_prediction_overlay()

        if modality in [

            "CBF",

            "CBV",

            "MTT",

            "Tmax"
        ]:

            self.colorbar_note.setText(

                "상대 관류 표시 범위\n"

                "병변은 고정색 윤곽선으로 표시\n"

                "관류색 자체는 병변 판정이 아님"
            )


# ============================================================
# 26. 프로그램 실행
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
