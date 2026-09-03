# Connecting Speech and Words Through Visual Grounding

This repository contains the code and processed datasets for our work on visually grounded speech from EUSIPCO 2026 and the submitted paper at IEEE/ACM TASLP.

NOTE: code will be updated soon.

## Papers

* **EUSIPCO 2026:** [Connecting Speech to Words Through Images](https://arxiv.org/abs/2606.16807)
* **IEEE/ACM TASLP (submitted):** [Mapping Written Words to Spoken Words Using Only Visual Grounding](https://arxiv.org/abs/2608.26925)

---

## Overview

<p align="center">
  <img src="figures/overview.png" width="900"/>
</p>

---

## Installation

Clone the repository:

```bash
git clone https://github.com/gabitza-tech/vgs-cl-vocab
cd vgs-cl-vocab
```

Create the environment:

```bash
conda create -n visual-grounding python=3.10
conda activate visual-grounding
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

---

## Repository Structure

```text
.
├── configs/
│   ├── feature_extraction.yaml
│   ├── alignment.yaml
│   └── evaluation.yaml
├── figures/
│   └── overview.png
├── src/
│   ├── extract_features.py
│   ├── align.py
│   └── evaluate.py
├── utils/
├── manifests/
|   ├── test_vocab.txt
│   ├── vad_hindi.json
│   └── PlacesHindi100k-test.json
├── requirements.txt
└── README.md
```

---


## Feature Extraction

For extracting continuous HuBERT features (for continous feature alignment):
```bash
python scripts/extract_hubert_features.py <input_json> <input_vad_file> <output_path>
```

For extracting HuBERT codes (for discrete feature alignment):

```
python scripts/extract_dusted_codes.py <input_json> <input_vad_file> <output_path>
```

---

## Alignment

```bash
python scripts/align.py --config configs/alignment.yaml
```

---

## Results & Evaluation

```bash
python scripts/evaluate.py --config configs/evaluation.yaml
```

Results will be saved in: (both results and retrieved spoken segments can be saved)

```text
results/
```

---


## Citation

If you find this work useful, please cite our papers:

```bibtex
@misc{pirlogeanu2026connectingspeechwordsimages,
      title={Connecting Speech to Words through Images}, 
      author={Gabriel Pirlogeanu and Dan Oneata and Horia Cucu and Herman Kamper},
      year={2026},
      eprint={2606.16807},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2606.16807}, 
}
```

```bibtex
@misc{pirlogeanu2026mappingwrittenwordsspoken,
      title={Mapping Written Words to Spoken Words in a Different Language Using Only Visual Grounding}, 
      author={Gabriel Pirlogeanu and Dan Oneata and Horia Cucu and Herman Kamper},
      year={2026},
      eprint={2608.26925},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2608.26925}, 
}
```
