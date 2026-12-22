import sys

from PySide6.QtWidgets import QApplication

from main_window1 import MainWindow

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
