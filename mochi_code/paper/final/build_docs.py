#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Methods/Results 마크다운 템플릿의 {{표이름}} 을 tables_md/ 의 표로 치환하고 docx 로 만든다.

사용: python paper/final/build_docs.py
입력: paper/final/src/methods_results_en.md, methods_results_ko.md
출력: paper/final/MOCHI_Methods_Results_EN.md/.docx, MOCHI_Methods_Results_KO.md/.docx
"""
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MD = HERE / "tables_md"
FIG = HERE / "figures"


def fill(text):
    def rep(m):
        name = m.group(1)
        p = MD / f"{name}.md"
        if not p.exists():
            return f"*(table {name} not available)*"
        return p.read_text(encoding="utf-8")
    text = re.sub(r"\{\{(\w+)\}\}", rep, text)
    return text


def main():
    for lang in ("en", "ko"):
        src = HERE / "src" / f"methods_results_{lang}.md"
        if not src.exists():
            print("없음:", src)
            continue
        out_md = HERE / f"MOCHI_Methods_Results_{lang.upper()}.md"
        out_docx = HERE / f"MOCHI_Methods_Results_{lang.upper()}.docx"
        out_md.write_text(fill(src.read_text(encoding="utf-8")), encoding="utf-8")
        subprocess.run([sys.executable, str(HERE.parent / "md_to_docx.py"), str(out_md), str(out_docx)], check=True)
        print("저장:", out_md.name, out_docx.name)


if __name__ == "__main__":
    main()
