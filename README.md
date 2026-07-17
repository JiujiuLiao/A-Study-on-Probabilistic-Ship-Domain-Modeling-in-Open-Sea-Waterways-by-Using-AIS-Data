# A-Study-on-Probabilistic-Ship-Domain-Modeling-in-Open-Sea-Waterways-by-Using-AIS-Data

This repository contains code and data processing scripts for probabilistic ship domain modeling using AIS data.

## Quick Start

1. Create a Python virtual environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Run the pipeline (extract → compute CSSD → filter → analyze):

```bash
bash run_pipeline.sh
```

## Notes

- Large generated files such as parquet outputs and the `output/` directory are excluded from the repository.
- Regenerate outputs locally using `run_pipeline.sh`.
- If you need to include large artifacts, consider Git LFS.

## Contact

Project author: Jiujiu Liao
