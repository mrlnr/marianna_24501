from dataclasses import dataclass

import numpy as np
from las_classifier.las_io import get_curve
from las_classifier.selection import points_in_polygon


@dataclass
class Region:
    # полигон на кросс-плоте: вершины + на каких осях он построен
    class_id: int          # 0 = ластик
    points: list           # [(x, y), ...] в координатах графика
    x_name: str
    y_name: str
    log_x: bool
    log_y: bool

    @property
    def axes(self):
        return (self.x_name, self.y_name, self.log_x, self.log_y)


def crossplot_data(las, x_name, y_name, log_x, log_y):
    # индексы подходящих точек и их координаты на кросс-плоте
    x = get_curve(las, x_name)
    y = get_curve(las, y_name)

    mask = np.isfinite(x) & np.isfinite(y)
    if log_x:
        mask &= (x > 0)
    if log_y:
        mask &= (y > 0)

    #запоминаем все подходящие точки, для выделения
    idx = np.flatnonzero(mask)
    px = x[idx]
    py = y[idx]
    if log_x:
        px = np.log10(px)
    if log_y:
        py = np.log10(py)
    return idx, px, py


def build_classes(las, regions):
    # классы всегда пересчитываются из полигонов по порядку: поздний перекрывает ранний
    classes = np.zeros(len(las.index), dtype=np.int16)
    for r in regions:
        idx, px, py = crossplot_data(las, *r.axes)
        inside = points_in_polygon(px, py, r.points)   # True/False для каждой точки
        classes[idx[inside]] = r.class_id              # записываем класс ВСЕМ точкам внутри
    return classes
