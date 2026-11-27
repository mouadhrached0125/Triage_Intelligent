
import json
from pathlib import Path

source_files = [
    "src/02_eda.py",
    "src/03_train_baseline.py",
    "src/04_analyse_errors.py",
    "src/05_compare_models.py",
    "src/06_tune_linearsvc.py",
]

output_dir = Path("notebooks")
output_dir.mkdir(exist_ok=True)

for file in source_files:
    path = Path(file)

    if not path.exists():
        print(f"Fichier introuvable : {file}")
        continue

    source = path.read_text(encoding="utf-8")
    
    # Découpage selon les marqueurs # %%
    parts = []
    current = []

    for line in source.splitlines():
        if line.strip().startswith("# %%"):
            if current and any(x.strip() for x in current):
                parts.append("\n".join(current))
            current = []
        else:
            current.append(line)

    if current and any(x.strip() for x in current):
        parts.append("\n".join(current))

    if not parts:
        parts = [source]

    cells = []
    for part in parts:
        if part.strip():
            cells.append({
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": part.splitlines(keepends=True)
            })

    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }

    output = output_dir / f"{path.stem}.ipynb"
    output.write_text(
        json.dumps(notebook, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print(f"Notebook créée : {output} ({len(cells)} cellules)")
