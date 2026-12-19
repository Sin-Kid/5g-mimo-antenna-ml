# ML-Assisted Analysis and Optimization of a 5G Sub-6-GHz MIMO Antenna

A two-element rectangular patch MIMO antenna for the 3.5 GHz (n78) 5G band, designed in Ansys HFSS, with a
multi-output Random Forest surrogate model that predicts the two-port S-parameters (S11, S22, S21, S12) from
patch length and frequency.

Project-based learning work for *Antennas and 5G Cellular Communication (EC372IA)*, RV College of Engineering, 2026-27. Guide: Dr. Jayanthi P N.

## Antenna and data set
- Two-element rectangular patch MIMO antenna on FR4, 95 × 50 × 1.6 mm.
- Simulated in Ansys HFSS from 3.0 to 4.2 GHz.
- 14 patch lengths (18.5–21.5 mm) × 25 frequencies = 350 records.

## Surrogate model
- Multi-output `RandomForestRegressor` (scikit-learn, 300 trees), inputs `[L_mm, f_GHz]`.
- Geometry-wise split: 4 complete patch lengths are held out, so the model is tested on unseen geometries.

| Output | R² | MAE (dB) |
|---|---|---|
| S11 | 0.8674 | 0.6455 |
| S22 | 0.8657 | 0.6558 |
| S21 | 0.9710 | 1.2091 |
| S12 | 0.9710 | 1.2091 |

## Result at 3.5 GHz
HFSS simulation shows that patch lengths of 20.0 mm and 19.9 mm both meet the −10 dB reflection reference, with
about −13 dB reflection and −21 dB coupling. An estimate from these S-parameters gives an envelope correlation
coefficient below 0.002 for the 20.0 mm design (assuming a lossless antenna).

## Repository layout
- `hfss/5G_2Element_MIMO.aedt` – main Ansys Electronics Desktop project (2025 R2).
- `hfss/5G_MIMO_Backup.aedt` – backup copy of the project.
- `src/surrogate_model.py` – reference implementation of the surrogate model. It expects the HFSS results
  exported to `s_parameters.csv` with columns `L_mm, f_GHz, S11, S22, S21, S12` (dB).

## Scope
Simulation only: fabrication, measurement, radiation pattern, gain and efficiency are outside the scope.
