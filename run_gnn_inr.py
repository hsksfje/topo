"""GNN-INR reproduction entry point."""
from pathlib import Path
import sys

import gnn_inr_model

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from graph_reproduction.run import main

if __name__ == '__main__':
    main(gnn_inr_model)
