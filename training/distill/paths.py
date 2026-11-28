"""Machine-specific locations, read from the environment."""
import os
from pathlib import Path

WORK = Path(os.environ.get("WORK_DIR", Path(__file__).resolve().parents[1] / "work"))
CORPUS = Path(os.environ.get("CORPUS_DIR", Path.home() / "pokemon-datasets"))
CARDCORPUS_REPO = Path(os.environ.get("CARDCORPUS_REPO", Path.home() / "cardcorpus-scanner" / "repo"))
CARDCORPUS_WEIGHTS = Path(os.environ.get("CARDCORPUS_WEIGHTS", Path.home() / "cardcorpus-scanner" / "weights"))
EMBEDDER_DIR = Path(os.environ.get("EMBEDDER_DIR", Path.home() / "embedder"))
SCANBENCH_DSN = os.environ.get("SCANBENCH_DSN", "")
