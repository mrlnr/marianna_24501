from pathlib import Path

from PySide6.QtWidgets import (QMainWindow, QWidget, QPushButton, QLabel,
                             QVBoxLayout, QHBoxLayout, QFileDialog, QComboBox, QCheckBox, QListWidget, QListWidgetItem,
                             QSplitter, QScrollArea, QInputDialog)
from PySide6.QtGui import (QColor, QPixmap, QIcon)
from PySide6.QtCore import Qt
from las_classifier.las_io import load_las, get_curve, save_las
from las_classifier.classification import Region, crossplot_data, build_classes
import pyqtgraph as pg
import numpy as np


#константы: палитра и др
PALETTE = ["#e0a526", "#3f9b5b", "#3b7dd8", "#d6504a",
           "#8e5bc7", "#2fb3b3", "#c9709e", "#7c8a2b"]
GRAY = "#8f9aa5"
CURVE_COLORS = ["#2b6cb0", "#d9480f", "#2f855a", "#805ad5"]
MAX_CURVES = 4  # не больше графиков по глубине

def color_of(class_id):
    #0 - серый, остальные берутся из массива палитры
    return GRAY if class_id == 0 else PALETTE[(class_id - 1) % len(PALETTE)]


class MainWindow(QMainWindow):
    def __init__(self):
        #окно
        super().__init__()
        self.setWindowTitle("LAS Classifier")
        self.resize(1200, 800)

        self.las = None
        self.classes = None
        self.idx = None
        self.strip_plot = None
        self.strip_item = None  # полоса классов на графике глубины

        self.class_names = ["Класс 1"]
        self.poly = []      # вершины контура, который рисует пользователь
        self.regions = []   # все сохранённые полигоны (Region)
        self.rois = []      # редактируемые полигоны на графике

        self.create_widgets()
        self.create_layout()
        self.connect_signals()
        self.fill_class_list()

    def create_widgets(self):
        #кнопки
        self.open_button = QPushButton("Открыть LAS")
        self.save_button = QPushButton("Скачать LAS")
        self.info_label = QLabel(" ")
        self.info_label.setFixedHeight(60)

        #список кривых для графиков по глубине
        self.curve_list = QListWidget()
        self.curve_list.setMinimumHeight(180)

        #списки, выбор файла
        self.x_combo = QComboBox()
        self.y_combo = QComboBox()
        self.log_x = QCheckBox("лог. X")
        self.log_y = QCheckBox("лог. Y")

        #список классов
        self.class_list = QListWidget()
        self.class_list.setMaximumHeight(110)
        self.add_class_button = QPushButton("Добавить класс")

        #полигоны для выделения классво
        self.select_button = QPushButton("Выделять мышью")
        self.select_button.setCheckable(True)  # кнопка-переключатель: нажата / отжата
        self.region_list = QListWidget()
        self.region_list.setMaximumHeight(110)
        self.reassign_button = QPushButton("Назначить выбранный класс")
        self.delete_button = QPushButton("Удалить полигон")
        self.clear_button = QPushButton("Очистить всю разметку")

        #графики по глубине
        self.depth_widget = pg.GraphicsLayoutWidget()
        self.depth_widget.setBackground(None)

        #график + оси
        self.plot_widget = pg.PlotWidget()
        self.plot_widget.setBackground(None)
        self.plot_widget.getPlotItem().vb.setMenuEnabled(False)  # убираем меню по правому клику, чтобы не мешало при закрытии полигона

        #точки
        self.scatter = pg.ScatterPlotItem(size=3, pen=None, brush=pg.mkBrush(60, 110, 220, 40))
        self.plot_widget.addItem(self.scatter)

        self.poly_item = pg.PlotDataItem(pen=pg.mkPen("r", width=2),
                                         symbol="o", symbolSize=7, symbolBrush="r")
        self.plot_widget.addItem(self.poly_item)  # красная линия контура на графике

    def create_layout(self):
        #панель слева: файл, выбор кривых, кросс-плот и классы
        file_row = QHBoxLayout()
        file_row.addWidget(self.open_button)
        file_row.addWidget(self.save_button)

        controls = QVBoxLayout()
        controls.addLayout(file_row)
        controls.addWidget(self.info_label)
        controls.addWidget(QLabel(f"Кривые по глубине (не больше {MAX_CURVES})"))
        controls.addWidget(self.curve_list, 1)
        controls.addWidget(QLabel("Кросс-плот: ось X"))
        controls.addWidget(self.x_combo)
        controls.addWidget(self.log_x)
        controls.addWidget(QLabel("Ось Y"))
        controls.addWidget(self.y_combo)
        controls.addWidget(self.log_y)
        controls.addWidget(QLabel("Классы"))
        controls.addWidget(self.class_list)
        controls.addWidget(self.add_class_button)
        controls.addWidget(self.select_button)
        controls.addWidget(QLabel("Полигоны"))
        controls.addWidget(self.region_list)
        controls.addWidget(self.reassign_button)
        controls.addWidget(self.delete_button)
        controls.addWidget(self.clear_button)
        controls_widget = QWidget()
        controls_widget.setLayout(controls)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(controls_widget)

        #справа: сверху кривые по глубине, снизу кросс-плот
        plots = QSplitter(Qt.Orientation.Vertical)
        plots.addWidget(self.depth_widget)
        plots.addWidget(self.plot_widget)
        plots.setSizes([420, 380])

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(scroll)
        splitter.addWidget(plots)
        splitter.setSizes([320, 880])
        splitter.setStretchFactor(1, 1)
        splitter.setCollapsible(1, False)
        self.setCentralWidget(splitter)

    def connect_signals(self):
        #connect
        self.open_button.clicked.connect(self.on_open)
        self.save_button.clicked.connect(self.on_save)
        self.curve_list.itemChanged.connect(self.on_curve_checked)
        self.x_combo.currentTextChanged.connect(self.on_curves_changed)
        self.y_combo.currentTextChanged.connect(self.on_curves_changed)
        self.log_x.stateChanged.connect(self.on_curves_changed)
        self.log_y.stateChanged.connect(self.on_curves_changed)
        self.select_button.toggled.connect(self.on_select_mode)
        self.plot_widget.scene().sigMouseClicked.connect(self.on_plot_click)
        self.add_class_button.clicked.connect(self.on_add_class)
        self.class_list.itemDoubleClicked.connect(self.on_rename_class)
        self.region_list.itemClicked.connect(self.on_region_clicked)
        self.reassign_button.clicked.connect(self.on_reassign)
        self.delete_button.clicked.connect(self.on_delete_region)
        self.clear_button.clicked.connect(self.on_clear)

    #_____________________файл_____________________________
    def on_open(self):
        #открытие файла
        result = QFileDialog.getOpenFileName(self, "Открыть LAS", "", "LAS (*.las)")
        path = result[0]
        las = load_las(Path(path))
        self.las = las
        self.regions = []
        self.poly = []
        self.poly_item.setData([], [])

        self.info_label.setText(
            f"Кривых: {len(las.curves)}\n"
            f"Отсчётов: {las.data.shape[0]}\n"
            f"Глубина: {las.index.min()} - {las.index.max()}\n"
        )
        #нули по глубине
        self.update_classes()

        #список кривых: описание (мнемоника), первые две отмечены
        self.curve_list.blockSignals(True)
        self.curve_list.clear()
        for i, curve in enumerate(las.curves[1:]):
            item = QListWidgetItem(f"{curve.descr or curve.mnemonic} ({curve.mnemonic})")
            item.setData(Qt.ItemDataRole.UserRole, curve.mnemonic)
            item.setCheckState(Qt.CheckState.Checked if i < 2 else Qt.CheckState.Unchecked)
            self.curve_list.addItem(item)
        self.curve_list.blockSignals(False)
        self.refresh_depth_curves()

        #очистка
        self.x_combo.clear()
        self.y_combo.clear()
        #добавляем в список все кроме глубины
        self.x_combo.addItems(las.keys()[1:])
        self.y_combo.addItems(las.keys()[1:])
        self.y_combo.setCurrentIndex(1)

    def on_save(self):
        result = QFileDialog.getSaveFileName(self, "Сохранить LAS", "classified.las", "LAS (*.las)")
        save_las(self.las, self.classes, result[0], self.class_names)

    #_________________графики кривых_____________________
    def checked_curves(self):
        items = [self.curve_list.item(i) for i in range(self.curve_list.count())]
        return [it.data(Qt.ItemDataRole.UserRole) for it in items
                if it.checkState() == Qt.CheckState.Checked]

    def on_curve_checked(self, item):
        if len(self.checked_curves()) > MAX_CURVES:
            item.setCheckState(Qt.CheckState.Unchecked)  # лишнюю галочку снимаем
            return
        self.refresh_depth_curves()

    def refresh_depth_curves(self):
        # рисует выбранные кривые вдоль глубины, каждую в своей колонке
        self.depth_widget.clear()
        self.strip_item = None
        depth = np.asarray(self.las.index, dtype=float)
        k = max(1, len(depth) // 15000)                 # прореживание, чтобы не тормозило
        first = None
        for name, color in zip(self.checked_curves(), CURVE_COLORS):
            plot = self.depth_widget.addPlot(title=name)
            plot.plot(get_curve(self.las, name)[::k], depth[::k],
                      pen=pg.mkPen(color, width=1.5), connect="finite")
            plot.showGrid(x=True, y=True, alpha=0.3)
            plot.setMouseEnabled(x=False, y=True)
            if first is None:
                first = plot
                plot.invertY(True)  # глубина растёт вниз
                plot.setLabel("left", "Глубина, м")
                plot.setYRange(depth.min(), depth.max(), padding=0.01)
            else:
                plot.invertY(True)
                plot.setYLink(first)

        #колонка классов
        self.strip_plot = self.depth_widget.addPlot(title="Класс")
        self.strip_plot.setFixedWidth(90)
        self.strip_plot.invertY(True)
        self.strip_plot.hideAxis("bottom")
        self.strip_plot.setXRange(0, 1, padding=0)
        self.strip_plot.setMouseEnabled(x=False, y=True)
        if first is None:
            self.strip_plot.setYRange(depth.min(), depth.max(), padding=0.01)
        else:
            self.strip_plot.setYLink(first)
        self.refresh_strip()

    def refresh_strip(self):
        # полоса классов справа: подряд идущие глубины одного класса сливаются в один прямоугольник
        if self.strip_plot is None:
            return
        if self.strip_item is not None:
            self.strip_plot.removeItem(self.strip_item)
            self.strip_item = None
        if not self.classes.any():
            return
        depth = np.asarray(self.las.index, dtype=float)
        c = self.classes
        change = np.flatnonzero(np.diff(c)) + 1         # где класс меняется
        starts = np.r_[0, change]                       # начала участков
        ends = np.r_[change, len(c)]                    # концы участков
        keep = c[starts] > 0                            # рисуем только размеченные
        y0 = depth[starts][keep]
        y1 = depth[np.minimum(ends, len(depth) - 1)][keep]
        brushes = [pg.mkBrush(color_of(int(v))) for v in c[starts][keep]]
        n = len(y0)
        self.strip_item = pg.BarGraphItem(x0=np.zeros(n), x1=np.ones(n),
                                          y0=y0, y1=y1, brushes=brushes, pen=pg.mkPen(None))
        self.strip_plot.addItem(self.strip_item)

    #_____________________кросс-плот_____________________________
    def current_axes(self):
        return (self.x_combo.currentText(), self.y_combo.currentText(),
                self.log_x.isChecked(), self.log_y.isChecked())

    def on_curves_changed(self):
        x_name, y_name, log_x, log_y = self.current_axes()
        if self.las is None or not x_name or not y_name:
            return

        self.idx, self.px, self.py = crossplot_data(self.las, x_name, y_name, log_x, log_y)
        step = max(1, len(self.idx) // 20000)  # рисуем не больше 20 000 точек
        self.view_sel = np.arange(0, len(self.idx), step)

        self.poly = []  # незаконченный контур относится к старым осям
        self.poly_item.setData([], [])
        self.refresh_points()
        self.refresh_rois()
        self.plot_widget.autoRange()
        self.plot_widget.setLabel("bottom", f"log10 {x_name}" if log_x else x_name)
        self.plot_widget.setLabel("left", f"log10 {y_name}" if log_y else y_name)

    def refresh_points(self):
        # перекрашивает точки кросс-плота по текущим классам
        if self.idx is None or len(self.idx) == 0:
            self.scatter.setData([], []) #сли пустые ничего не рисует
            return
        sel = self.view_sel
        cls = self.classes[self.idx[sel]]
        pens, brushes = {}, {}
        for c in np.unique(cls):  # по одному перу и кисти на класс
            c = int(c)
            col = pg.mkColor(color_of(c))
            col.setAlpha(110 if c == 0 else 220)
            pens[c] = pg.mkPen(col)
            brushes[c] = pg.mkBrush(col)
        self.scatter.setData(x=self.px[sel], y=self.py[sel],
                             pen=[pens[int(c)] for c in cls],
                             brush=[brushes[int(c)] for c in cls])

    #______________________выделение классов______________________________
    #блокировка перемещения графика при выделении
    def on_select_mode(self, on):
        vb = self.plot_widget.getPlotItem().vb
        vb.setMouseEnabled(x=not on, y=not on)

    #функция построение полигона левой кнопкой мыши и завершение правой
    def on_plot_click(self, ev):
        if not self.select_button.isChecked():
            return
        vb = self.plot_widget.getPlotItem().vb
        if ev.button() == Qt.MouseButton.LeftButton:
            p = vb.mapSceneToView(ev.scenePos())
            self.poly.append((p.x(), p.y()))
            self.poly_item.setData([q[0] for q in self.poly], [q[1] for q in self.poly])
        elif ev.button() == Qt.MouseButton.RightButton:
            self.apply_polygon()

    def apply_polygon(self):
        if len(self.poly) < 3:  # из двух точек полигон не построить
            return
        self.regions.append(Region(self.active_class(), self.poly, *self.current_axes()))
        self.poly = []
        self.poly_item.setData([], [])
        self.select_button.setChecked(False)  # дальше можно редактировать
        self.refresh_rois()
        self.update_classes()

    # убирает грани полигона при переключении осей и рисует подходящие
    def refresh_rois(self):
        # показывает редактируемые полигоны, построенные на текущих осях
        for roi in self.rois:
            self.plot_widget.removeItem(roi)
        self.rois = []
        for region in self.regions:
            if region.axes != self.current_axes():
                continue
            roi = pg.PolyLineROI(region.points, closed=True,
                                 pen=pg.mkPen(color_of(region.class_id), width=2))

            def when_changed(roi, region=region):
                self.on_roi_changed(roi, region)

            roi.sigRegionChangeFinished.connect(when_changed)  # без скобок!
            self.plot_widget.addItem(roi)
            self.rois.append(roi)

    def on_roi_changed(self, roi, region):
        # сохраняем новые вершины в dataclass и пересчитываем классы
        points = [roi.mapToParent(pos) for _, pos in roi.getLocalHandlePositions()] # берём вершины контура и переводим в координаты графика
        region.points = [(p.x(), p.y()) for p in points]
        self.update_classes()

    def update_classes(self):
        self.classes = build_classes(self.las, self.regions)
        self.refresh_points()
        self.refresh_strip()
        self.refresh_counts()
        self.refresh_region_list()

    #_____________________список полигонов_____________________
    def refresh_region_list(self):
        row = self.region_list.currentRow()
        self.region_list.clear()
        for i, r in enumerate(self.regions, start=1):
            name = self.class_names[r.class_id - 1] if r.class_id else "NoClass"
            self.region_list.addItem(QListWidgetItem(
                self.make_icon(color_of(r.class_id)), f"{i}. {name}: {r.x_name} / {r.y_name}"))
        self.region_list.setCurrentRow(row)

    def on_region_clicked(self):
        # переключаем оси на те, где построен полигон, чтобы его редактировать
        region = self.regions[self.region_list.currentRow()]
        self.x_combo.setCurrentText(region.x_name)
        self.y_combo.setCurrentText(region.y_name)
        self.log_x.setChecked(region.log_x)
        self.log_y.setChecked(region.log_y)

    def on_reassign(self):
        row = self.region_list.currentRow()
        if row < 0:
            return
        self.regions[row].class_id = self.active_class()
        self.refresh_rois()
        self.update_classes()

    def on_delete_region(self):
        row = self.region_list.currentRow()
        if row < 0:
            return
        del self.regions[row]
        self.refresh_rois()
        self.update_classes()

    def on_clear(self):
        self.regions = []
        self.refresh_rois()
        self.update_classes()

    # интерфейс классов________
    #добавление нового класса
    def on_add_class(self):
        name, ok = QInputDialog.getText(self, "Новый класс", "Описание класса:")
        if ok and name:
            self.class_names.append(name)
            self.fill_class_list(select=len(self.class_names))     # выбираем только что добавленный

    #переименование класса двойным кликом по списку
    def on_rename_class(self, item):
        class_id = int(item.data(Qt.ItemDataRole.UserRole))
        if class_id == 0:
            return
        name, ok = QInputDialog.getText(self, "Описание класса", "Описание класса:",
                                        text=self.class_names[class_id - 1])
        if ok and name:
            self.class_names[class_id - 1] = name
            self.fill_class_list(select=class_id)
            self.refresh_region_list()

    #добавление классов в интерфейс
    def fill_class_list(self, select = 1):
        self.class_list.clear()

        item = QListWidgetItem(self.make_icon(color_of(0)), "NoClass (ластик)") #очистка
        item.setData(Qt.ItemDataRole.UserRole, 0)
        self.class_list.addItem(item)

        for i, name in enumerate(self.class_names, start=1):
            item = QListWidgetItem(self.make_icon(color_of(i)), name)
            item.setData(Qt.ItemDataRole.UserRole, i)
            self.class_list.addItem(item)

        self.class_list.setCurrentRow(select)  # по умолчанию выбран «Класс 1»
        self.refresh_counts()

    def refresh_counts(self):
        # количество точек каждого класса
        if self.classes is None:
            return
        names = ["NoClass"] + self.class_names
        for i, name in enumerate(names):
            count = np.count_nonzero(self.classes == i)
            self.class_list.item(i).setText(f"{i}: {name} — {count} точек")

    # квадратики с цветом класса
    def make_icon(self, color):
        pm = QPixmap(16, 16)
        pm.fill(QColor(color))
        return QIcon(pm)

    # получение номера текущего класса при выделении на графике
    def active_class(self):
        # номер выбранного класса: 0 = ластик, 1, 2, 3 = классы
        item = self.class_list.currentItem()
        if item is None:
            return 1
        return int(item.data(Qt.ItemDataRole.UserRole))