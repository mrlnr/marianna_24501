#Выделение точек многоугольником
import numpy as np


def points_in_polygon(x, y, polygon):
    #Для каждой точки (x[i], y[i]) возвращает True, если она внутри polygon.

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    poly = np.asarray(polygon, dtype=float)
    inside = np.zeros(x.shape, dtype=bool)
    if len(poly) < 3:
        return inside

    xj, yj = poly[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        for xi, yi in poly:
            crosses = (yi > y) != (yj > y)
            x_cross = (xj - xi) * (y - yi) / (yj - yi) + xi
            inside ^= crosses & (x < x_cross)
            xj, yj = xi, yi
    return inside