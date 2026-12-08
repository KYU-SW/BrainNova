import sys
import csv
import math
import traceback

from pathlib import Path

from PySide6.QtCore import Qt, QTimer

from PySide6.QtWidgets import (
    QApplication,
    QWidget,
    QDockWidget,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QSlider,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
    QGroupBox,
    QScrollArea,
    QMessageBox,
    QAbstractItemView
)

import pyqtgraph as pg

from main import MainWindow as PreviousMainWindow
from main import BASE_ROOT


# ============================================================
# UI-09-1. Reperfusion Time Analysis
# ============================================================

CONDITION_FILE = (
    BASE_ROOT
    / "27_102_v2_time_conditioned_architecture_20261204_212711_734280"
    / "02_개발군_임상시간조건.csv"
)

REGIONS = [
    "MCA 영역",
    "기저핵",
    "두정엽",
    "측두엽",
    "후두엽"
]

TIME_OFFSETS = [
    -60, -30, 0, 30, 60, 90, 120
]


# ============================================================
# 1. 시간 조건 분석 패널
# ============================================================

class TimeAnalysisPanel(QWidget):

    def __init__(self, parent_window):

        super().__init__()

        self.parent_window = parent_window

        self.subject = None

        self.baseline_time = None

        self.condition_data = {}

        self.model_ready = False

        self.load_condition_metadata()

        self.build_ui()

        self.sync_patient()


    # --------------------------------------------------------
    # 개발군 시간 조건 정보만 로딩
    # --------------------------------------------------------

    def load_condition_metadata(self):

        if not CONDITION_FILE.is_file():

            print(
                "[WARNING] 시간 조건 파일 없음:",
                CONDITION_FILE
            )

            return

        with CONDITION_FILE.open(
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as file:

            reader = csv.DictReader(file)

            required = {
                "subject",
                "time_minutes"
            }

            if not required.issubset(
                set(reader.fieldnames or [])
            ):

                raise RuntimeError(
                    "시간 조건 CSV 컬럼 불일치"
                )

            for row in reader:

                subject = row["subject"]

                if subject not in (
                    self.parent_window.allowed_subjects
                ):

                    raise PermissionError(
                        "개발군 외 시간 조건 자료 발견"
                    )

                if subject in self.condition_data:

                    raise RuntimeError(
                        "중복 환자 시간 정보"
                    )

                try:

                    value = float(
                        row["time_minutes"]
                    )

                except (
                    ValueError,
                    TypeError
                ):

                    continue

                if (
                    math.isfinite(value)
                    and value > 0
                ):

                    self.condition_data[
                        subject
                    ] = value

        print(
            "[PASS] 개발군 시간 조건:",
            len(self.condition_data)
        )


    # --------------------------------------------------------
    # 공통 카드
    # --------------------------------------------------------

    def create_card(
        self,
        title_text,
        value_text="--"
    ):

        widget = QWidget()

        widget.setStyleSheet(
            "QWidget {"
            "background-color: #172638;"
            "border-radius: 5px;"
            "}"
        )

        layout = QVBoxLayout(widget)

        layout.setContentsMargins(
            10, 10, 10, 10
        )

        title = QLabel(title_text)

        title.setStyleSheet(
            "color: #9DB5CC;"
            "font-size: 11px;"
        )

        title.setWordWrap(True)

        value = QLabel(value_text)

        value.setStyleSheet(
            "font-size: 21px;"
            "font-weight: bold;"
            "color: #E1EDF8;"
        )

        layout.addWidget(title)
        layout.addWidget(value)

        return widget, value


    # --------------------------------------------------------
    # 2. 전체 UI 구성
    # --------------------------------------------------------

    def build_ui(self):

        outer = QVBoxLayout(self)

        outer.setContentsMargins(
            0, 0, 0, 0
        )

        scroll = QScrollArea()

        scroll.setWidgetResizable(True)

        outer.addWidget(scroll)

        content = QWidget()

        scroll.setWidget(content)

        root = QVBoxLayout(content)

        root.setContentsMargins(
            10, 10, 10, 10
        )

        root.setSpacing(12)

        # ====================================================
        # 제목 및 상태
        # ====================================================

        title = QLabel(
            "REPERFUSION TIME ANALYSIS"
        )

        title.setStyleSheet(
            "font-size: 19px;"
            "font-weight: bold;"
            "color: #72BDE8;"
        )

        root.addWidget(title)

        subtitle = QLabel(
            "시간 조건부 뇌 조직 운명 예측"
        )

        subtitle.setStyleSheet(
            "color: #A0B7CB;"
            "font-size: 12px;"
        )

        root.addWidget(subtitle)

        self.model_status = QLabel(
            "MODEL STATUS | 검증된 모델 연동 대기"
        )

        self.model_status.setWordWrap(True)

        self.model_status.setStyleSheet(
            "background-color: #352D20;"
            "color: #E7BD78;"
            "padding: 9px;"
            "border-radius: 4px;"
        )

        root.addWidget(
            self.model_status
        )

        self.patient_label = QLabel(
            "PATIENT | 환자 선택 대기"
        )

        self.patient_label.setWordWrap(True)

        root.addWidget(
            self.patient_label
        )

        # ====================================================
        # 시간 정보
        # ====================================================

        time_group = QGroupBox(
            "TIME CONDITION"
        )

        time_layout = QVBoxLayout(
            time_group
        )

        time_cards = QGridLayout()

        card, self.baseline_label = (
            self.create_card(
                "기준 시간",
                "-- min"
            )
        )

        time_cards.addWidget(
            card, 0, 0
        )

        card, self.scenario_label = (
            self.create_card(
                "변경 시간",
                "-- min"
            )
        )

        time_cards.addWidget(
            card, 0, 1
        )

        card, self.delta_label = (
            self.create_card(
                "시간 차이",
                "0 min"
            )
        )

        time_cards.addWidget(
            card, 1, 0, 1, 2
        )

        time_layout.addLayout(
            time_cards
        )

        self.time_source_label = QLabel(
            "기준: 초기 영상 촬영부터 기록된 "
            "재관류 관련 시점까지의 시간 대리 지표"
        )

        self.time_source_label.setWordWrap(True)

        self.time_source_label.setStyleSheet(
            "font-size: 11px;"
            "color: #8DA6BC;"
        )

        time_layout.addWidget(
            self.time_source_label
        )

        # ====================================================
        # 시간 슬라이더
        # ====================================================

        self.slider = QSlider(
            Qt.Orientation.Horizontal
        )

        self.slider.setRange(
            -60, 120
        )

        self.slider.setSingleStep(5)

        self.slider.setPageStep(30)

        self.slider.setTickInterval(30)

        self.slider.setTickPosition(
            QSlider.TickPosition.TicksBelow
        )

        self.slider.setValue(0)

        self.slider.valueChanged.connect(
            self.on_time_changed
        )

        time_layout.addWidget(
            self.slider
        )

        tick_layout = QHBoxLayout()

        for text in [
            "-60",
            "0",
            "+60",
            "+120 min"
        ]:

            label = QLabel(text)

            label.setAlignment(
                Qt.AlignmentFlag.AlignCenter
            )

            tick_layout.addWidget(
                label, 1
            )

        time_layout.addLayout(
            tick_layout
        )

        # ====================================================
        # 빠른 시간 선택 버튼
        # ====================================================

        buttons = QGridLayout()

        self.time_buttons = {}

        for index, offset in enumerate(
            TIME_OFFSETS
        ):

            text = (
                "기준"
                if offset == 0
                else f"{offset:+d}분"
            )

            button = QPushButton(text)

            button.setCheckable(True)

            button.clicked.connect(
                lambda checked=False, v=offset:
                    self.slider.setValue(v)
            )

            buttons.addWidget(
                button,
                index // 4,
                index % 4
            )

            self.time_buttons[
                offset
            ] = button

        time_layout.addLayout(
            buttons
        )

        self.scenario_status = QLabel(
            "환자를 선택하세요."
        )

        self.scenario_status.setWordWrap(True)

        time_layout.addWidget(
            self.scenario_status
        )

        root.addWidget(time_group)

        # ====================================================
        # 분석 실행 버튼
        # ====================================================

        self.run_button = QPushButton(
            "시간 조건 분석 실행"
        )

        self.run_button.setMinimumHeight(38)

        self.run_button.setEnabled(False)

        self.run_button.setToolTip(
            "검증된 D 모델 연동 이후 활성화됩니다."
        )

        root.addWidget(
            self.run_button
        )

        # ====================================================
        # 예측 결과 요약
        # ====================================================

        result_group = QGroupBox(
            "PREDICTED TISSUE OUTCOME"
        )

        result_layout = QVBoxLayout(
            result_group
        )

        self.result_labels = {}

        for key, name in [

            (
                "baseline",
                "기준 시간 예측 경색 부피"
            ),

            (
                "scenario",
                "변경 시간 예측 경색 부피"
            ),

            (
                "difference",
                "예측 경색 부피 차이"
            ),

            (
                "lower_risk",
                "위험 감소 예측 영역"
            ),

            (
                "higher_risk",
                "위험 증가 예측 영역"
            )

        ]:

            card, label = (
                self.create_card(
                    name,
                    "-- mL"
                )
            )

            self.result_labels[key] = label

            result_layout.addWidget(card)

        root.addWidget(result_group)

        # ====================================================
        # 조직별 분석
        # ====================================================

        region_group = QGroupBox(
            "REGIONAL TISSUE ANALYSIS"
        )

        region_layout = QVBoxLayout(
            region_group
        )

        self.region_table = QTableWidget(
            len(REGIONS),
            4
        )

        self.region_table.setHorizontalHeaderLabels([
            "뇌 영역",
            "기준 mL",
            "변경 mL",
            "차이 mL"
        ])

        self.region_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )

        self.region_table.verticalHeader().hide()

        header = (
            self.region_table.horizontalHeader()
        )

        header.setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )

        self.region_table.setMinimumHeight(
            205
        )

        for row, region in enumerate(
            REGIONS
        ):

            self.region_table.setItem(
                row, 0,
                QTableWidgetItem(region)
            )

            for column in range(1, 4):

                item = QTableWidgetItem("--")

                item.setTextAlignment(
                    Qt.AlignmentFlag.AlignCenter
                )

                self.region_table.setItem(
                    row,
                    column,
                    item
                )

        region_layout.addWidget(
            self.region_table
        )

        root.addWidget(region_group)

        # ====================================================
        # 시간별 경색 부피 변화 그래프
        # ====================================================

        plot_group = QGroupBox(
            "TIME RESPONSE CURVE"
        )

        plot_layout = QVBoxLayout(
            plot_group
        )

        self.plot = pg.PlotWidget()

        self.plot.setBackground(
            "#0C1522"
        )

        self.plot.setMinimumHeight(210)

        self.plot.setLabel(
            "bottom",
            "시간 변화",
            units="min"
        )

        self.plot.setLabel(
            "left",
            "예측 경색 부피",
            units="mL"
        )

        self.plot.showGrid(
            x=True,
            y=True,
            alpha=0.2
        )

        self.plot.setXRange(
            -60, 120,
            padding=0
        )

        self.plot.setMouseEnabled(
            x=False,
            y=False
        )

        # 가상의 예측 데이터는 추가하지 않음

        self.plot_status = QLabel(
            "검증된 모델의 시간별 예측 결과 연동 대기"
        )

        self.plot_status.setWordWrap(True)

        self.plot_status.setStyleSheet(
            "color: #8DA6BC;"
            "font-size: 11px;"
        )

        plot_layout.addWidget(
            self.plot
        )

        plot_layout.addWidget(
            self.plot_status
        )

        root.addWidget(plot_group)

        # ====================================================
        # 시간 조건 지도 선택
        # ====================================================

        map_group = QGroupBox(
            "TIME-CONDITIONED TISSUE MAP"
        )

        map_layout = QVBoxLayout(
            map_group
        )

        for name in [

            "기준 시간 예측 지도",

            "변경 시간 예측 지도",

            "위험 변화 비교 지도"

        ]:

            button = QPushButton(name)

            button.setEnabled(False)

            map_layout.addWidget(
                button
            )

        root.addWidget(map_group)

        # ====================================================
        # 연구용 안내
        # ====================================================

        note = QLabel(
            "RESEARCH USE ONLY\n\n"
            "시간 조건부 예측은 실제 치료 효과나 "
            "조직 회복량을 의미하지 않습니다.\n\n"
            "실제 예측은 모델 검증 이후 활성화됩니다."
        )

        note.setWordWrap(True)

        note.setStyleSheet(
            "color: #C9AB7D;"
            "font-size: 11px;"
        )

        root.addWidget(note)

        root.addStretch()

        self.on_time_changed(0)


    # --------------------------------------------------------
    # 3. 환자 연동
    # --------------------------------------------------------

    def sync_patient(self):

        patient = getattr(
            self.parent_window,
            "patient",
            None
        )

        subject = getattr(
            patient,
            "subject",
            None
        )

        allowed = (
            self.parent_window.allowed_subjects
        )

        if (
            subject is not None
            and subject not in allowed
        ):

            subject = None

        if subject == self.subject:

            return

        self.subject = subject

        self.baseline_time = (
            self.condition_data.get(subject)
        )

        if subject is None:

            self.patient_label.setText(
                "PATIENT | 환자 선택 대기"
            )

        else:

            self.patient_label.setText(
                f"PATIENT | {subject}"
            )

        self.slider.setValue(0)

        self.on_time_changed(0)

        self.clear_results()


    # --------------------------------------------------------
    # 4. 시간 변경 이벤트
    # --------------------------------------------------------

    def on_time_changed(self, offset):

        for value, button in (
            self.time_buttons.items()
        ):

            button.setChecked(
                value == offset
            )

        self.delta_label.setText(
            f"{offset:+d} min"
        )

        if self.baseline_time is None:

            self.baseline_label.setText(
                "-- min"
            )

            self.scenario_label.setText(
                "-- min"
            )

            self.scenario_status.setText(
                "기준 시간 정보가 확인된 "
                "개발군 환자를 선택하세요."
            )

            return

        self.baseline_label.setText(
            f"{self.baseline_time:.1f} min"
        )

        scenario = (
            self.baseline_time + offset
        )

        if scenario <= 0:

            self.scenario_label.setText(
                "범위 오류"
            )

            self.scenario_status.setText(
                "변경 시간이 0분 이하입니다. "
                "다른 시간 조건을 선택하세요."
            )

            return

        self.scenario_label.setText(
            f"{scenario:.1f} min"
        )

        self.scenario_status.setText(
            "시간 조건 설정 완료. "
            "Fold별 학습 시간 범위 검증 및 "
            "실제 모델 연동 대기 중입니다."
        )

        self.clear_results()


    # --------------------------------------------------------
    # 5. 예측 결과 초기화
    # --------------------------------------------------------

    def clear_results(self):

        for label in (
            self.result_labels.values()
        ):

            label.setText("-- mL")

        for row in range(
            self.region_table.rowCount()
        ):

            for column in range(1, 4):

                self.region_table.item(
                    row,
                    column
                ).setText("--")


# ============================================================
# 6. 기존 메인 UI 확장
# ============================================================

class MainWindow(PreviousMainWindow):

    def __init__(self):

        super().__init__()

        self.setWindowTitle(
            "VIABRAIN | Advanced Stroke Workstation"
        )

        self.install_time_analysis()

        self.statusBar().showMessage(
            "UI-09-1 | 시간 조건 분석 준비"
        )


    def install_time_analysis(self):

        self.time_panel = TimeAnalysisPanel(
            self
        )

        self.time_dock = QDockWidget(
            "TIME ANALYSIS",
            self
        )

        self.time_dock.setObjectName(
            "TimeAnalysisDock"
        )

        self.time_dock.setWidget(
            self.time_panel
        )

        self.time_dock.setAllowedAreas(
            Qt.DockWidgetArea.LeftDockWidgetArea
            | Qt.DockWidgetArea.RightDockWidgetArea
        )

        self.time_dock.setFeatures(

            QDockWidget.DockWidgetFeature.DockWidgetClosable

            | QDockWidget.DockWidgetFeature.DockWidgetMovable

            | QDockWidget.DockWidgetFeature.DockWidgetFloatable

        )

        self.addDockWidget(
            Qt.DockWidgetArea.RightDockWidgetArea,
            self.time_dock
        )

        # 기존 UI 초기 화면을 유지하기 위해
        # 시간 패널은 처음에 숨김 처리

        self.time_dock.hide()

        target = getattr(
            self,
            "external_button",
            None
        )

        if target is None:

            raise RuntimeError(
                "기존 신규 환자 입력 버튼 확인 실패"
            )

        toolbar = (
            self.centralWidget()
            .layout()
            .itemAt(1)
        )

        toolbar_layout = toolbar.layout()

        if toolbar_layout is None:

            raise RuntimeError(
                "기존 상단 메뉴 구조 확인 실패"
            )

        self.time_button = QPushButton(
            "시간 조건 분석"
        )

        self.time_button.setCheckable(True)

        self.time_button.clicked.connect(
            self.toggle_time_analysis
        )

        toolbar_layout.insertWidget(
            2,
            self.time_button
        )

        self.time_dock.visibilityChanged.connect(
            self.time_button.setChecked
        )

        # 기존 환자 선택 로직을 수정하지 않고
        # 현재 환자 ID 변경만 확인

        self.time_patient_timer = QTimer(
            self
        )

        self.time_patient_timer.setInterval(
            500
        )

        self.time_patient_timer.timeout.connect(
            self.time_panel.sync_patient
        )

        self.time_patient_timer.start()

        print(
            "[PASS] UI-09 시간 조건 분석 패널 추가"
        )

        print(
            "[PASS] 기존 2D/3D UI 유지"
        )

        print(
            "[PASS] 실제 AI 추론 비활성화"
        )


    def toggle_time_analysis(self, checked):

        if checked:

            self.time_panel.sync_patient()

            self.time_dock.show()

            self.resizeDocks(

                [self.time_dock],

                [420],

                Qt.Orientation.Horizontal

            )

        else:

            self.time_dock.hide()


# ============================================================
# 7. 프로그램 실행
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

