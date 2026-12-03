# AbMEGD

![Overview](./assets/overview.jpg)

**Antibody Design and Optimization with Multi-scale Equivariant Graph Diffusion Models for Accurate Complex Antigen Binding**

## Install

### Environment

```bash
conda env create -f env.yaml -n AbMEGD
conda activate AbMEGD
```

The default `cudatoolkit` version is 11.3. You may change it in [`env.yaml`](./env.yaml) to match your CUDA environment.

## Datasets and Pretrained Weights

### SAbDab Dataset

Protein structures from the [SAbDab](https://opig.stats.ox.ac.uk/webapps/newsabdab/sabdab/archive/all/) database can be downloaded from the official archive. Extract `all_structures.zip` into the repository's `data` directory.

The `data` directory contains the `sabdab_summary_all.tsv` index snapshot used by this release. **For reproducing the reported experiments, use the provided index snapshot together with the corresponding structure files.** Replacing it with the latest SAbDab index may change the available entries and affect dataset construction and reproducibility. The latest index is available from the [SAbDab summary page](https://opig.stats.ox.ac.uk/webapps/newsabdab/sabdab/summary/all/) for users who intentionally want to update the dataset.

### Pretrained Weights

The pretrained checkpoints are available from [Google Drive](https://drive.google.com/drive/folders/1ZU2OLHDDU7SCLPgZ4doDkQIPVWzdx-Ae?usp=drive_link).

The released checkpoints are:

| Checkpoint | Description |
| --- | --- |
| `single_cho.pt` | Single-CDR co-design model using Chothia numbering. |
| `single_imgt.pt` | Single-CDR co-design model using IMGT numbering. |
| `multicdrs_cho.pt` | Multi-CDR co-design model using Chothia numbering. |
| `multicdrs_imgt.pt` | Multi-CDR co-design model using IMGT numbering. |
| `sequence_design.pt` | Sequence-design checkpoint. |
| `structure_prediction.pt` | Structure-prediction checkpoint. |
| `single_mean_pool.pt` | Mean-pooling ablation checkpoint for the single-CDR setting. |
| `single_painn.pt` | PaiNN-based atomic-encoder ablation checkpoint for the single-CDR setting. |
| `single_schnet.pt` | SchNet-based atomic-encoder ablation checkpoint for the single-CDR setting. |

Here, `CHO` denotes the **Chothia** antibody-numbering scheme, while `IMGT` denotes the **IMGT** numbering scheme. These schemes determine antibody residue numbering and CDR boundary definitions.

Download the checkpoint corresponding to the task and numbering scheme used in your experiment. The configuration used to run a checkpoint should match its training setting.

## Design and Optimize Antibodies

AbMEGD provides five design and optimization modes. Each mode corresponds to a configuration file in the `configs/test` directory:

| Config File | Description |
| --- | --- |
| `codesign_single.yml` | Jointly samples the **sequence** and **structure** of one CDR. |
| `codesign_multicdrs.yml` | Jointly samples the **sequence** and **structure** of all CDRs simultaneously. |
| `abopt_singlecdr.yml` | Optimizes the **sequence** and **structure** of one CDR. |
| `fixbb.yml` | Samples only the **sequence** of one CDR (fixed-backbone sequence design). |
| `strpred.yml` | Samples only the **structure** of one CDR (structure prediction). |

## Train

To train a model, run:

```bash
python train.py ./configs/train/<config-file-name>
```

Replace `<config-file-name>` with the training configuration to be used.

## Inference

### Antibody-Antigen Complex

AbMEGD provides `design_pdb.py` for antibody design and optimization on antibody-antigen complexes. It takes a PDB structure as input and generates the designed antibody regions according to the specified configuration.

The basic usage is:

```bash
python design_pdb.py \
    <path-to-pdb> \
    --heavy <heavy-chain-id> \
    --light <light-chain-id> \
    --config <path-to-config-file>
```

The `--heavy` and `--light` options are optional. If omitted, the script automatically identifies the antibody heavy and light chains using AbNumber and ANARCI.

The following example applies single-CDR co-design separately to the six CDRs of the `7DK2_AB_C` antibody-antigen complex:

```bash
python design_pdb.py ./data/examples/7DK2_AB_C.pdb \
    --config ./configs/test/codesign_single.yml
```

To use other design modes, specify the corresponding configuration file from `configs/test`. The full list of available options can be found in [`diffab/tools/runner/design_for_pdb.py`](diffab/tools/runner/design_for_pdb.py).

## License

AbMEGD is released under the [Apache License 2.0](./LICENSE).

This repository builds upon and adapts code from [DiffAb](https://github.com/luost26/diffab). Please also refer to the original DiffAb repository and retain the applicable upstream license and copyright notices.
