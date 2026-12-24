# SIF

**Structural Identifiability of Flight and Impact Losses from Sparse Event Times with Unknown Sensor Latency**

SIF is a CPU-based implementation of event-time calibration for vertical rebounds with quadratic drag and speed-dependent restitution. It includes the flight model, drag estimators, measurement designs, bounded-error intervals, and experiment runners.

> [!NOTE]
> Different drag and restitution laws can produce the same sequence of passive impact times. Measuring the apex at selected flight durations separates the two effects. A common clock offset can be removed with two durations. Affine duration-dependent latency requires three durations on the model's stated operating range.

## Results at a glance

| Evaluation | Reference error | Apex-calibrated error |
| --- | ---: | ---: |
| Simulated six-flight arrival after quartering drag, across three speed-dependent restitution laws | 65.63 ms | **8.19 ms** |
| Simulated next flight under affine latency, designed versus random placement of twelve apex measurements | 2.70 ms | **1.56 ms** |
| Held-out interior heights in a 150 Hz table-tennis recording, against zero drag | 2.31 mm | **1.95 mm** |

The six-flight comparison uses an impact-only baseline that jointly estimates drag and a restitution spline. The paired improvement is **57.44 ms** (95% seed-block bootstrap interval 49.54–66.27 ms). The recording evaluation predicts height between known impacts. The changes in drag are evaluated in simulation.

## Quick start

Use **Python 3.12**. Run commands from the root of the GitHub checkout.

```sh
git clone https://github.com/TheQuantScientist/SIF.git
cd SIF
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` on Windows PowerShell or `source .venv/bin/activate` on macOS and Linux. Then install the pinned dependencies and run the main simulation.

```sh
python -m pip install -r requirements.txt
python src/study.py --workers 4
```

The main simulation writes `results/trials.csv` and `results/equivalence.csv`. The `--workers` setting controls the number of CPU processes. Adjust it to the machine's available memory.

## Source layout

| Module | Purpose |
| --- | --- |
| [`src/timing.py`](src/timing.py) | Closed-form flight and inversion, restitution fitting, and constant-offset identification |
| [`src/study.py`](src/study.py), [`src/latency.py`](src/latency.py) | Matched and perturbed simulations, including affine latency |
| [`src/bounds.py`](src/bounds.py), [`src/budget.py`](src/budget.py) | Independent numerical checks, bounded errors, and acquisition budgets |
| [`src/transfer.py`](src/transfer.py), [`src/frame_sampling.py`](src/frame_sampling.py) | Multi-flight transfer and camera timestamp quantization |
| [`src/recordings.py`](src/recordings.py), [`src/heck_recording.py`](src/heck_recording.py) | Event extraction and evaluations on public recordings |
| [`src/analyze.py`](src/analyze.py), [`src/analyze_latency.py`](src/analyze_latency.py), [`src/report_experiments.py`](src/report_experiments.py) | Summaries, paired bootstrap intervals, and plots |

## Reproduce the experiments

<details>
<summary><strong>Simulation pipeline</strong></summary>

Run these from the repository root. The first command creates `results/`. The fixed seeds for each experiment are defined in its runner.

```sh
python src/study.py --workers 4
python src/bounds.py
python src/budget.py --workers 4
python src/latency.py --workers 4
python src/transfer.py --workers 4
python src/frame_sampling.py --workers 4
python src/analyze.py
python src/report_experiments.py
```

`analyze.py` writes summary tables and plots. `report_experiments.py` writes the multi-flight and camera-quantization summaries and confidence intervals. Trial-level output stays in `results/`.

</details>

<details>
<summary><strong>Public recording inputs and analysis</strong></summary>

Create a `data/` directory at the repository root and download the original archives to the paths below. These checksums identify the inputs used in the experiments.

| Local path | Source | SHA-256 |
| --- | --- | --- |
| `data/wee_ball.trz` | [Wee's Tracker recording](https://www.compadre.org/Portal/items/detail.cfm?ID=11705) · [Download](https://www.compadre.org/osp/document/ServeFile.cfm?ID=11705&DocID=2583&TrackerSet=1) | `717a4e3f7b285937680fea1f740d0d4a135ac06adc474104195812b5f065a407` |
| `data/eeps_30_bounces.csv` | [Eeps Media bounce experiment](https://github.com/eepsmedia/ping-pong-bounce) · [Marked impact times](https://raw.githubusercontent.com/eepsmedia/ping-pong-bounce/master/data/30%20bounces.csv) | `d1965b75e4a3bbc02c4a3dc238a0e55ab3de4210ccb548f45cfdbf52b04204ce` |
| `data/heck_coach.zip` | [Heck et al. Coach archive](https://staff.fnwi.uva.nl/a.j.p.heck/Research/stuiterballen/Coach6Bestanden.zip) | `532f65f109284bfae83a8b8ae95b59356b880ed1ae29f19d3be0363c2ae9be7e` |

After the simulations, run:

```sh
python src/recordings.py
python src/heck_recording.py
python src/analyze_latency.py
```

The high-speed analysis reads the 150 Hz recording embedded in `opdracht26.cma` in the Coach archive. The recording scripts write event, trajectory, and validation results to `results/`.

</details>
