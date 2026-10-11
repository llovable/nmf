# MOCHI

TCGA 다중 오믹스의 **칸 결측**과 **블록 결측**을 한 모형(NMF-Transformer)으로 채우는 연구 코드.
세 암종(BRCA, LUAD, KIRC)에서 공식 MIMIR·OmicsNMF·OmiTrans 와 고전 기준선을 같은 분할·같은 마스크 위에서 비교한다.

```
mochi_code/     코드, 스크립트, 원고 (여기만 수정)
baselines/      공식 비교군 클론 (gitignore, mochi_code/scripts/fetch_baselines.sh 로 받음)
raw_data/       Xena 원자료 (gitignore, mochi_code/scripts/fetch_xena_cohort.sh 로 받음)
```

## 시작

```bash
git clone https://github.com/llovable/nmf.git && cd nmf
python3 -m venv .nmf && source .nmf/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu121    # NVIDIA GPU 에서만
pip install -r requirements.txt
cd mochi_code
python tests/test_patches.py              # "모든 검증 통과"
bash scripts/reproduce_all.sh             # 데이터 → 학습 → 평가 → 표·원고
```

단계별 설명과 각 표가 어느 스크립트에서 나오는지는 `mochi_code/RUNBOOK_final.md` 에 있다.
학습은 NVIDIA GPU 가 필요하다. 평가는 CPU 로도 돌지만 느리다.

## 결과물

- `mochi_code/paper/final/MOCHI_results_tables.xlsx` — 표 0–9, S1–S7 (README 시트에 본문 표 번호 ↔ 시트명)
- `mochi_code/paper/final/MOCHI_Methods_Results_{EN,KO}.docx` — Methods·Results 원고
- `mochi_code/paper/final/01_design_review_and_checklist.md` — 설계 검토, 실험 체크리스트, MIMIR 누수 기록
