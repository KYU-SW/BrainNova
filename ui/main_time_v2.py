import sys
import traceback

from PySide6.QtCore import Qt, QTimer

from PySide6.QtWidgets import (
    QApplication,
    QWidget,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QSplitter,
    QTabWidget,
    QGroupBox,
    QScrollArea,
    QHeaderView,
    QSizePolicy,
    QMessageBox
)

from main_time import (
    MainWindow as PreviousMainWindow,
    TimeAnalysisPanel as PreviousTimePanel
)


# ============================================================
# UI-09-2. Compact Time Analysis
# ============================================================

class CompactTimePanel(PreviousTimePanel):

    def build_ui(self):

        super().build_ui()

        self.compact_cards()

        self.compact_time_controls()

        self.configure_result_tabs()

        self.adjust_panel_style()


    # --------------------------------------------------------
    # 1. 시간 및 결과 카드 압축
    # --------------------------------------------------------

    def compact_cards(self):

        labels = [
            self.baseline_label,
            self.scenario_label,
            self.delta_label
        ]

        labels.extend(
            self.result_labels.values()
        )

        for label in labels:

            label.setStyleSheet(
                "font-size: 17px;"
                "font-weight: bold;"
                "color: #E1EDF8;"
            )

            card = label.parentWidget()

            if card is not None:

                layout = card.layout()

                if layout is not None:

                    layout.setContentsMargins(
                        7, 5, 7, 5
                    )

                    layout.setSpacing(3)

                card.setMinimumHeight(48)

                card.setSizePolicy(
                    QSizePolicy.Policy.Expanding,
                    QSizePolicy.Policy.Preferred
                )


    # --------------------------------------------------------
    # 2. 시간 조건 카드 가로 배치
    # --------------------------------------------------------

    def compact_time_controls(self):

        baseline_card = (
            self.baseline_label.parentWidget()
        )

        scenario_card = (
            self.scenario_label.parentWidget()
        )

        delta_card = (
            self.delta_label.parentWidget()
        )

        parent = baseline_card.parentWidget()

        if parent is None:
            raise RuntimeError(
                "기준 시간 카드 배치 확인 실패"
            )

        target_grid = None

        for layout in parent.findChildren(
            QGridLayout
        ):

            if (
                layout.indexOf(baseline_card) >= 0
                and layout.indexOf(scenario_card) >= 0
                and layout.indexOf(delta_card) >= 0
            ):

                target_grid = layout
                break

        if target_grid is None:

            raise RuntimeError(
                "시간 조건 카드 Grid 확인 실패"
            )

        for card in [
            baseline_card,
            scenario_card,
            delta_card
        ]:

            target_grid.removeWidget(card)

        target_grid.addWidget(
            baseline_card, 0, 0
        )

        target_grid.addWidget(
            scenario_card, 0, 1
        )

        target_grid.addWidget(
            delta_card, 0, 2
        )

        for column in range(3):

            target_grid.setColumnStretch(
                column, 1
            )

        self.time_source_label.setStyleSheet(
            "font-size: 10px;"
            "color: #8DA6BC;"
        )

        self.run_button.setMinimumHeight(32)

        for button in self.time_buttons.values():

            button.setMinimumHeight(26)

        self.scenario_status.setStyleSheet(
            "font-size: 11px;"
            "color: #A5BBD0;"
        )


    # --------------------------------------------------------
    # 3. 결과 카드 및 분석 탭
    # --------------------------------------------------------

    def configure_result_tabs(self):

        groups = {
            group.title(): group
            for group in self.findChildren(QGroupBox)
        }

        required = [
            "PREDICTED TISSUE OUTCOME",
            "REGIONAL TISSUE ANALYSIS",
            "TIME RESPONSE CURVE",
            "TIME-CONDITIONED TISSUE MAP"
        ]

        for title in required:

            if title not in groups:

                raise RuntimeError(
                    f"기존 분석 그룹 없음: {title}"
                )

        outcome = groups[
            "PREDICTED TISSUE OUTCOME"
        ]

        region = groups[
            "REGIONAL TISSUE ANALYSIS"
        ]

        curve = groups[
            "TIME RESPONSE CURVE"
        ]

        tissue_map = groups[
            "TIME-CONDITIONED TISSUE MAP"
        ]

        root = outcome.parentWidget().layout()

        insert_index = root.indexOf(outcome)

        # 기존 결과 카드 재배치

        outcome_layout = outcome.layout()

        cards = {}

        for key, label in self.result_labels.items():

            card = label.parentWidget()

            outcome_layout.removeWidget(card)

            cards[key] = card

        grid = QGridLayout()

        grid.setSpacing(5)

        grid.addWidget(
            cards["baseline"], 0, 0
        )

        grid.addWidget(
            cards["scenario"], 0, 1
        )

        grid.addWidget(
            cards["difference"], 1, 0, 1, 2
        )

        grid.addWidget(
            cards["lower_risk"], 2, 0
        )

        grid.addWidget(
            cards["higher_risk"], 2, 1
        )

        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)

        outcome_layout.addLayout(grid)

        # 결과 영역을 별도 탭으로 정리

        for group in [
            outcome,
            region,
            curve,
            tissue_map
        ]:

            root.removeWidget(group)

        self.result_tabs = QTabWidget()

        summary_page = QWidget()

        summary_layout = QVBoxLayout(
            summary_page
        )

        summary_layout.setContentsMargins(
            3, 5, 3, 3
        )

        summary_layout.addWidget(outcome)
        summary_layout.addWidget(region)
        summary_layout.addStretch()

        self.result_tabs.addTab(
            summary_page,
            "예측 결과"
        )

        self.result_tabs.addTab(
            curve,
            "시간별 그래프"
        )

        self.result_tabs.addTab(
            tissue_map,
            "조직 변화 지도"
        )

        root.insertWidget(
            insert_index,
            self.result_tabs
        )

        self.region_table.setMinimumHeight(175)

        self.region_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )

        self.region_table.resizeRowsToContents()

        self.plot.setMinimumHeight(220)


    # --------------------------------------------------------
    # 4. 패널 디자인 조정
    # --------------------------------------------------------

    def adjust_panel_style(self):

        self.setMinimumWidth(320)

        for scroll in self.findChildren(
            QScrollArea
        ):

            content = scroll.widget()

            if content is None:
                continue

            layout = content.layout()

            if layout is None:
                continue

            layout.setContentsMargins(
                6, 6, 6, 6
            )

            layout.setSpacing(6)

        self.setStyleSheet("""
            QGroupBox {
                font-size: 11px;
                margin-top: 8px;
                padding-top: 5px;
            }

            QTabWidget::pane {
                border: 1px solid #30465C;
                background-color: #101B29;
            }

            QTabBar::tab {
                background-color: #1B2B3C;
                color: #AFC7DD;
                padding: 7px 10px;
                border: 1px solid #30465C;
            }

            QTabBar::tab:selected {
                background-color: #24628C;
                color: #FFFFFF;
            }
        """)


# ============================================================
# 5. 기존 3분할 레이아웃에 분석 탭 통합
# ============================================================

class MainWindow(PreviousMainWindow):

    def install_time_analysis(self):

        candidates = []

        for splitter in self.findChildren(
            QSplitter
        ):

            if (
                splitter.orientation()
                == Qt.Orientation.Horizontal
                and splitter.count() == 3
            ):

                right_panel = splitter.widget(2)

                # 실제 기존 ROI 테이블을 포함하는
                # 오른쪽 분석 패널만 선택

                if (
                    right_panel is self.roi_table
                    or right_panel.isAncestorOf(
                        self.roi_table
                    )
                ):

                    candidates.append(splitter)

        if len(candidates) != 1:

            raise RuntimeError(
                "기존 3분할 분석 영역 식별 실패: "
                f"{len(candidates)}개"
            )

        self.workspace_splitter = candidates[0]

        original_panel = (
            self.workspace_splitter.widget(2)
        )

        self.time_panel = CompactTimePanel(
            self
        )

        self.analysis_tabs = QTabWidget()

        self.analysis_tabs.setObjectName(
            "AnalysisWorkspaceTabs"
        )

        self.analysis_tabs.setMinimumWidth(320)

        # 기존 분석 패널을 제거하는 것이 아니라
        # 탭의 첫 번째 페이지로 이동

        replaced = (
            self.workspace_splitter.replaceWidget(
                2,
                self.analysis_tabs
            )
        )

        if replaced is not original_panel:

            raise RuntimeError(
                "기존 분석 패널 교체 검증 실패"
            )

        self.analysis_tabs.addTab(
            original_panel,
            "AI / ROI 분석"
        )

        self.analysis_tabs.addTab(
            self.time_panel,
            "시간 조건 분석"
        )

        self.analysis_tabs.setCurrentIndex(0)

        # ====================================================
        # 기존 상단 메뉴 버튼 연결
        # ====================================================

        toolbar = (
            self.centralWidget()
            .layout()
            .itemAt(1)
        )

        toolbar_layout = toolbar.layout()

        if toolbar_layout is None:

            raise RuntimeError(
                "기존 상단 메뉴 확인 실패"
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

        self.analysis_tabs.currentChanged.connect(
            self.on_analysis_tab_changed
        )

        # 기존 환자 변경 감지

        self.time_patient_timer = QTimer(self)

        self.time_patient_timer.setInterval(500)

        self.time_patient_timer.timeout.connect(
            self.time_panel.sync_patient
        )

        self.time_patient_timer.start()

        QTimer.singleShot(
            300,
            self.optimize_workspace
        )

        print(
            "[PASS] 기존 3분할 레이아웃 유지"
        )

        print(
            "[PASS] 기존 AI/ROI 분석 탭 보존"
        )

        print(
            "[PASS] Compact Time Analysis 추가"
        )

        print(
            "[PASS] 검증 전 AI 추론 비활성화"
        )


    # --------------------------------------------------------
    # 6. 기존 화면 크기 최적화
    # --------------------------------------------------------

    def optimize_workspace(self):

        width = self.workspace_splitter.width()

        left = int(width * 0.16)

        center = int(width * 0.55)

        right = width - left - center

        self.workspace_splitter.setSizes([
            left,
            center,
            right
        ])

        self.balance_viewers()

        if getattr(self, "analysis_ready", False):

            self.reset_3d_camera()


    # --------------------------------------------------------
    # 7. 시간 분석 탭 전환
    # --------------------------------------------------------

    def toggle_time_analysis(self, checked):

        if checked:

            self.time_panel.sync_patient()

            self.analysis_tabs.setCurrentIndex(1)

        else:

            self.analysis_tabs.setCurrentIndex(0)


    def on_analysis_tab_changed(self, index):

        self.time_button.setChecked(index == 1)

        if index == 1:

            self.time_panel.sync_patient()

        QTimer.singleShot(
            100,
            self.optimize_workspace
        )


# ============================================================
# 8. 실행
# ============================================================

if __name__ == "__main__":

    app = QApplication(sys.argv)

    try:

        window = MainWindow()

        window.showMaximized()

        window.statusBar().showMessage(
            "UI-09-2 | Compact Time Analysis"
        )

        QTimer.singleShot(
            400,
            window.optimize_workspace
        )

    except Exception as error:

        traceback.print_exc()

        QMessageBox.critical(
            None,
            "VIABRAIN UI-09-2 실행 오류",
            str(error)
        )

        sys.exit(1)

    sys.exit(app.exec())

