import copy
import lasio
import numpy as np

#возвращение объекта из прочитанного файла
def load_las(path):
    las_file = lasio.read(path, encoding = "utf-8-sig")
    return las_file

def las_summary(las):
    result = []
    for c in las.curves:
        result.append({
            "name": c.mnemonic,
            "unit": c.unit,
            "nan_count": int(np.isnan(c.data).sum()),
            "min": float(np.nanmin(c.data)),
            "max": float(np.nanmax(c.data)),
        })
    return result

def print_summary(las):
    print(f"Кривых: {len(las.curves)}")
    print(f"Отсчётов: {las.data.shape[0]}")
    print(f"Глубина: {las.index.min()} - {las.index.max()}")
    for row in las_summary(las):
        print(row)

def get_curve(las, name):
    data = las[name]
    return data


def save_las(las, classes, path, class_names):
    # новый LAS: все исходные кривые + кривая CLASS (0 = NoClass)
    legend = "0=NoClass; " + "; ".join(f"{i}={n}" for i, n in enumerate(class_names, start=1))
    out = copy.deepcopy(las)  # копия, чтобы не менять загруженные данные
    out.append_curve("CLASS", classes, descr=legend)
    with open(path, "w", encoding="utf-8") as f:
        out.write(f, version=2.0, fmt="%.6f")  # 6 знаков, чтобы не терять точность исходных кривых