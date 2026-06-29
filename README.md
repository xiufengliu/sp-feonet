# SP-FEONet

Reference implementation of finite-element-sparse neural operators for parametric
PDEs, together with the experiment and analysis scripts.

Each layer of the operator is restricted to a graph-distance ball of a
finite-element (FE) mesh, and the layers are combined through a residual update.
The repository provides the FE assembly, the model and its baselines, and scripts
that measure inverse-decay rates, the locality floor, the predictive criterion,
and parameter/latency scaling.

## Installation

Python >= 3.10:

```bash
pip install -r requirements.txt
```

PyTorch uses the Apple Silicon (MPS) backend automatically when available, CUDA if
present, otherwise CPU.

## Repository layout

```
spfeonet/            core library
  fem.py             P1 finite-element assembly and operator families
  field_bench.py     SP-FEONet, baselines, and the benchmark runner
  mesh_utils.py      graph-distance masks and geometric edge features
experiments/         runnable scripts (below)
figures/             plotting scripts (read the CSVs written by experiments)
```

## Reproducing the analyses

Inverse-decay rates across operator families:

```bash
python experiments/decay_study.py
```

Locality floor and out-of-sample predictive criterion:

```bash
python experiments/criterion_oos.py
```

Trained model versus the architecture-free floor (one family per call):

```bash
python experiments/floor_confirm.py screened_c16
```

Parameter and inference-latency scaling:

```bash
python experiments/scale.py --Ns 1024 4096 16384
```

Large-N accuracy scaling (MPS / CUDA / CPU; lower `--bs` if memory is tight):

```bash
python experiments/scale_accuracy_mps.py --Ns 4096 16384 65536 --r 1 --L 6 --bs 8
```

Main benchmark across PDE families:

```bash
python -m spfeonet.field_bench
```

The three-dimensional proof of concept, the preconditioning study, and the
implicit time-stepping study are in `experiments/run3d.py`,
`experiments/precond.py`, and `experiments/timestep.py`.

## License

Released under the MIT License; see [LICENSE](LICENSE).
