"""Генерація URDF UR5e з офіційного репозиторію Universal Robots (xacro -> urdf).

Запуск:  python -I src/build_urdf.py
"""
from pathlib import Path

from xacrodoc import XacroDoc, packages

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "third_party" / "ur_description"
OUT = ROOT / "assets" / "ur5e.urdf"


def main():
    packages.update_package_cache({"ur_description": str(REPO)})
    doc = XacroDoc.from_file(
        str(REPO / "urdf" / "ur.urdf.xacro"),
        subargs={"ur_type": "ur5e", "name": "ur5e", "force_abs_paths": "true"},
    )
    text = doc.to_urdf_string()
    # PyBullet не розуміє префікс file://, тому прибираємо його
    text = text.replace("file://", "")
    # відносні шляхи до мешів, щоб папку можна було перенести на інший комп'ютер
    for prefix in (str(REPO), REPO.as_posix()):
        text = text.replace(prefix, "../third_party/ur_description")
    text = text.replace("\\", "/")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    print("saved", OUT, len(text), "bytes")


if __name__ == "__main__":
    main()
