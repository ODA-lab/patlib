# patlib

Simulation library for airborne ultrasound phased arrays (PATs). It computes the acoustic field of arbitrary arrays, the Gor'kov potential, acoustic radiation force, trap stiffness and the escape barrier of levitated particles, and visualizes them with PyVista.

This repository contains the code used in:

- H. Kawahara, *Measurement and Analysis of Airborne Ultrasound Fields for Non-Contact Droplet Manipulation*, Doctoral dissertation, Kagoshima University (Chapter 4).
- H. Kawahara, A. Tsuchimoto, K. Oda and T. Fuchida, "Escape barrier as a predictor of simulated droplet retention in horizontally opposed ultrasonic phased arrays," Acoustical Science and Technology (Acoustical Letter, submitted). See `examples/ast_letter/`.

## Requirements

- Python 3.12 or later
- numpy, scipy, jax, pydantic, pyvista, xarray, zarr, pyyaml

```bash
pip install -e ".[dev]"
pytest
```

## Contents

| Path | Contents |
|---|---|
| `src/patlib/models` | Arrays, transducers (MA40S4S directivity), medium, particles |
| `src/patlib/propagation` | Point-source and piston propagation |
| `src/patlib/physics` | Pressure, Gor'kov potential, radiation force, effective potential |
| `src/patlib/algorithms` | Phase design (focus, twin, vortex) |
| `src/patlib/analysis`, `engine`, `data` | Slices, regions, Zarr I/O |
| `src/patlib/visualization` | PyVista viewer |
| `src/patlib/cli` | Command-line interface (`patlib simulate project.yaml` etc.) |
| `examples/` | Example scripts and project files |
| `examples/ast_letter/` | Scripts and results that reproduce the AST Letter (`code/`, `results/`, `verification/`) |
| `docs/reference_ja.md` | Quick reference (Japanese) |

Internal units are SI. Comments are partly in Japanese.

## License

MIT License. See `LICENSE`.

---

## 日本語

空中超音波フェーズドアレイの音場，Gor'kov ポテンシャル，音響放射力，捕捉剛性，脱出障壁を計算・可視化する研究用ライブラリです。博士論文の第4章と，AST Acoustical Letter の計算に用いました。`examples/ast_letter/` に論文の数値と図を再現するスクリプトがあります。
