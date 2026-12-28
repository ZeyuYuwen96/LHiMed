"""Apply the same LHiMed() API to the full 3,000-gene COVID analysis data."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from lhimed import LHiMed


def main():
    data_dir = ROOT / "data" / "real_data" / "covid"
    names = pd.read_csv(data_dir / "mediator_names.csv")["mediator"].tolist()
    fit = LHiMed(
        Y=np.load(data_dir / "Y.npy", allow_pickle=False),
        X=np.load(data_dir / "X.npy", allow_pickle=False),
        M=np.load(data_dir / "M.npy", allow_pickle=False),
        C=np.load(data_dir / "C.npy", allow_pickle=False),
        mediator_names=names,
        family="binary", seed=2, permutations=2000,
    )
    print("Temporal weights:", fit["temporal_weights"])
    print("Selected mediators:", fit["selected_mediators"])
    print("Number of discoveries:", len(fit["selected_indices"]))
    for k in fit["selected_indices"]:
        print(fit["mediator_names"][k],
              "alpha=", fit["alpha_weighted"][k],
              "beta=", fit["beta"][k],
              "raw p=", fit["p_indirect"][k],
              "BH p=", fit["p_indirect_adjusted"][k])


if __name__ == "__main__":
    main()
