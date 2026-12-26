"""Make the Chinese font of the figures: python community/font.py OUT.ttf   (setup.sh does this once)

conda-forge carries Noto Sans CJK only as a variable font, which matplotlib draws in its thinnest weight. This
fixes the regular weight and keeps the characters of Chinese, Latin and Greek text.
"""

import sys
from pathlib import Path

from fontTools import subset
from fontTools.ttLib import TTFont
from fontTools.varLib import instancer

NAME = "Soil Sans SC"
SOURCE = Path(sys.prefix) / "fonts" / "NotoSansCJKsc-VF.ttf"
KEPT = (
    range(0x20, 0x250),
    range(0x370, 0x400),
    range(0x2000, 0x2600),
    range(0x3000, 0x3040),
    range(0x3400, 0xA000),
    range(0xFF00, 0xFFF0),
)


def make(out: Path) -> None:
    font = TTFont(SOURCE)
    options = subset.Options(layout_features=[], hinting=False, notdef_outline=True, name_IDs=["*"])
    options.drop_tables += ["vhea", "vmtx", "VORG"]
    cut = subset.Subsetter(options)
    cut.populate(unicodes=[code for codes in KEPT for code in codes])
    cut.subset(font)
    font = instancer.instantiateVariableFont(font, {"wght": 400}, inplace=True)
    names = {1: NAME, 2: "Regular", 4: NAME, 6: "SoilSansSC-Regular", 16: NAME, 17: "Regular"}
    for record in font["name"].names:
        record.string = names.get(record.nameID, record.string)
    font["OS/2"].usWeightClass = 400
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_suffix(".part")
    font.save(part)
    part.replace(out)


if __name__ == "__main__":
    make(Path(sys.argv[1]))
