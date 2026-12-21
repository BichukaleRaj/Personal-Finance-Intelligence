# Setup & Usage Guide

## Prerequisites

- **Git** (2.29+ recommended — this repository uses the **SHA-256** object format)
- **Python** (3.10+ recommended)
- A virtual environment manager (`venv`, `conda`, or `uv`)

## 1. Clone the Repository

```cmd
git clone https://github.com/BichukaleRaj/Personal-Finance-Intelligence.git
cd Personal-Finance-Intelligence
```

> **Note:** If initializing locally instead of cloning, pass `--object-format=sha256` to `git init` to match the remote repository format (`fatal: mismatched algorithms: client sha1; server sha256` happens otherwise).

## 2. Create & Activate a Virtual Environment

**Using standard Python (`venv`) on Windows CMD:**
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

**Or using Conda (e.g., `finance_ml`):**
```cmd
conda create -n finance_ml python=3.12 -y
conda activate finance_ml
```

**Or using `uv`:**
```cmd
uv venv
.venv\Scripts\activate.bat
```

## 3. Install Dependencies

```cmd
pip install -r requirements.txt
```

*(With `uv`: `uv pip install -r requirements.txt`.)*

Verify core imports:
```cmd
python -c "import pandas, numpy, matplotlib, seaborn, sklearn, sqlalchemy, fastapi; print('Environment ready!')"
```

## 4. Running Notebooks & App

- **Exploratory Data Analysis & Experiments:**
  ```cmd
  jupyter lab
  ```
  Open notebooks inside `Notebooks/`.

- **Scripts & Web Dashboard:**
  *(Exact commands for running cleaning scripts, ML training, and the FastAPI/Uvicorn or Flask server will be added here as modules are built in `Src/`.)*

## 5. Git Workflow (Windows CMD)

Check status before staging anything:
```cmd
git status
```

Stage, commit, and push changes:
```cmd
git add .
git status
git commit -m "Describe your change clearly"
git push
```

## Troubleshooting

- **`error: remote origin already exists`:** use `git remote set-url origin <url>` or `git remote remove origin` before adding again.
- **`fatal: mismatched algorithms: client sha1; server sha256`:** re-initialize an empty local repo with `git init --object-format=sha256`.
- **`The system cannot find the file specified` on `type nul > folder\file`:** create the parent directory first (`mkdir folder`).
- **Unwanted files in `git status` (e.g., `.ipynb_checkpoints/`, `.venv/`):** confirm they are listed in `.gitignore`.
