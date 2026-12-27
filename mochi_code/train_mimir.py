#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""공식 MIMIR(Noble-Lab) phase1+2 를 우리 고정 train/val/test 분할에서 학습한다.

최종 표의 MIMIR 는 이 스크립트의 기본값(시드 0, phase1 70 에폭, phase2 120 에폭,
검증 손실로 조기 종료)으로 세 암종을 학습한 `results/current/mimir_fixed/<coh>/`
이다. 분할은 표본 ID 로 대응시키므로 test 는 학습·선택 어디에도 들어가지 않는다
(mimir_wrap.train_mimir 의 assertion 이 이를 보장한다).

    python train_mimir.py --cohort brca --gpu 0
"""

import argparse
import random
from pathlib import Path

import numpy as np
import torch

from mimir_wrap import train_mimir

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default="brca", help="brca | luad | kirc (data_dir·save_dir 기본값을 정한다)")
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--save_dir", default=None)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--phase1_epochs", type=int, default=70)
    ap.add_argument("--phase2_epochs", type=int, default=120)
    args = ap.parse_args()

    data_dir = args.data_dir or str(HERE / "processed_data" / f"gate_{args.cohort}")
    save_dir = Path(args.save_dir or HERE / "results" / "current" / "mimir_fixed" / args.cohort)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    if not torch.cuda.is_available():
        print("!! CUDA 가 없어 CPU 로 돕니다. 느립니다.")
    print(f"device={device} data={data_dir} save={save_dir}")
    save_dir.mkdir(parents=True, exist_ok=True)
    # MIMIR 의 모달리티 드롭아웃은 파이썬 random 을 쓴다. 기존 세·다섯 암종의 체크포인트는
    # torch 만 시드를 준 실행이라 그대로 재현되지 않는다. 시드 반복(확장 실험)부터는 셋 다 준다.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    train_mimir(data_dir, save_dir, device,
                phase1_epochs=args.phase1_epochs, phase2_epochs=args.phase2_epochs)
    (save_dir / "LEAK_FIXED").write_text(
        "phase2 train/val indices are looked up by sample ID; test is never used.\n")


if __name__ == "__main__":
    main()
