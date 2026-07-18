import os
from pathlib import Path

os.environ["HF_HOME"] = str(Path("hf_cache").resolve())

from transformers import EsmModel, EsmTokenizer

name = "facebook/esm2_t33_650M_UR50D"
tok = EsmTokenizer.from_pretrained(name, local_files_only=True)
model = EsmModel.from_pretrained(name, local_files_only=True)
print("loaded", model.config.hidden_size)
