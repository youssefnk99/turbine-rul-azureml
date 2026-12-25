# Turbine remaining life on Azure Machine Learning

Predicts how many cycles a turbofan engine has left before failure, and covers the whole path to production: training, quality gate, model registry, step by step deployment, drift detection and removal.

The data is the public NASA C-MAPSS set: simulated engines, 21 sensors, run until failure.

## Result

| Official NASA test engines | RMSE (cycles) | Engines close to failure found | False alerts |
|---|---|---|---|
| First fleet, FD001 (100 engines) | 12.5 | 22 of 25 | 0 |
| New fleet, FD002 (259 engines), same model | 47.9 | **0 of 61** | 0 |
| New fleet after retraining on both | 13.8 | **59 of 61** | 4 |

"Close to failure" means 30 cycles or fewer left.

The second line is the reason for this project. The first model is good, then a fleet with other flight conditions arrives and it misses every engine at risk, without any error message. The drift check sees it: 16 signals out of 24 have moved. After retraining, the alarm stops.

![Predictions on the new fleet, before and after retraining](docs/new_fleet.png)

Retraining is not free: on the first fleet the new model finds 21 engines instead of 22.

## Proven on Azure

The whole cycle ran on a new Azure subscription on December 24 and 25, 2026, started from GitHub. Each line links to its public log.

| Step | Result |
|---|---|
| [First release](https://github.com/youssefnk99/turbine-rul-azureml/actions/runs/51718816170) | Trained, accepted by the gate, registered and live in 36 minutes |
| [Second fleet arrives](https://github.com/youssefnk99/turbine-rul-azureml/actions/runs/51723695166) | 16 signals moved, alarm raised, [issue opened](https://github.com/youssefnk99/turbine-rul-azureml/issues/1) |
| [Retraining on both fleets](https://github.com/youssefnk99/turbine-rul-azureml/actions/runs/51724527987) | Traffic moved to the new model at 10, 50, then 100 %, old model removed, 45 minutes |
| [Same check again](https://github.com/youssefnk99/turbine-rul-azureml/actions/runs/51730186836) | No signal moved, alarm off |

The endpoint was then deleted to stop the cost. One command brings it back.

Some problems only appeared on the real platform and are now covered by tests: Azure states returned under another name, job inputs changed in a way the library refuses, a package missing from the serving image, a storage address refused by the drift job, and a slot still occupied by a failed attempt.

## How it works

```mermaid
flowchart LR
  A[Data asset] --> B[Training job]
  B --> C{Quality gate}
  C -- refused --> X[Live model stays]
  C -- accepted --> D[Model registry]
  D --> E[Free slot, 0 % traffic]
  E --> F{Control request}
  F -- wrong --> X
  F -- right --> G[10, 50, then 100 %]
  G --> H[Weekly drift check]
  H -- drift --> I[Issue opened]
  I -- approved --> B
```

| Step | Where |
|---|---|
| Features, the same code in training and in the deployed model | `src/turbine_rul/features.py` |
| Five model families compared, then one test on the official engines | `src/turbine_rul/train.py` |
| Limits a model must respect, alone and against the live model | `src/turbine_rul/gate.py` |
| Blue and green deployment with automatic return | `src/turbine_rul/rollout.py` |
| Drift, compared at equal engine age | `src/turbine_rul/drift.py` |
| Training, release, drift, status, batch and removal commands | `src/turbine_rul/cloud.py` |
| Workspace with managed network, compute, registry, budget alert | `infra/` |
| Checks, release, weekly drift check, status, removal | `.github/workflows/` |

## Choices worth explaining

**Validation by engine.** Rows of one engine look alike. Mixing them between training and validation gives a flattering score. Here an engine is always entirely on one side.

| Model | RMSE in cross validation, FD001 |
|---|---|
| Always answer the average | 41.7 |
| Ridge regression | 17.9 |
| Nearest neighbours | 15.1 |
| Random forest | 13.6 |
| Support vector machine | 13.6 |
| **XGBoost** | **12.7** |

**Sensors are compared inside one flight condition.** Pressure and temperature change much more with altitude than with wear.

**Drift is measured at equal age.** A fleet in service is younger than a training fleet that ran until failure. A simple comparison raised an alarm on a fleet where the model works well. With equal ages, the largest change on that fleet is 0.07 for a limit of 0.25.

**Drift asks for a retraining, it does not start one.** New engines have not failed yet, so their true remaining life is unknown. A person decides once the failure dates exist.

**No password in GitHub.** GitHub signs in as a managed identity, with a short lived token tied to this repository. The identity lives in the subscription, so the project needs no right on the company directory.

**MLflow stays at 2.16.** Azure Machine Learning does not support the later versions yet.

## Run it locally

Python 3.11.

```bash
pip install -r requirements-dev.txt -e .
python -m turbine_rul.data             # download and verify the data
python -m turbine_rul.train            # about 2 minutes, writes release/
pytest
python scripts/study.py                # rebuild the table and the figure
```

## Run it on Azure

From Azure Cloud Shell, in a subscription where you are the owner:

```bash
gh auth login --scopes workflow
bash scripts/setup.sh <prefix> <owner/repository> <email>
```

The network can need up to 30 minutes on the Azure side. After that:

```bash
gh workflow run release -f fleets=FD001              # first model
gh workflow run drift -f fleet=FD002                 # the new fleet raises an alarm
gh workflow run release -f fleets="FD001 FD002"      # retrain and replace step by step
gh workflow run status                               # state, traffic and last log lines
gh workflow run teardown                             # delete the endpoint
```

The endpoint is billed as long as it exists, even without a request. The managed network requires a Premium image registry, about 1.70 USD per day. The training cluster goes down to zero. Everything fits in a new subscription, limited to 6 DSv2 cores and 4 DASv4 cores: 2 for the training machine and 4 for each slot, spare machine included. The two slots use different families for that reason.

To remove everything, run `az group delete --name rg-<prefix>` and the same for `rg-<prefix>-state`.

## Limits

* The engines are simulated. Nothing here is calibrated for a real turbine.
* Three engines close to failure out of 25 are missed on the first fleet. A real plant would keep its usual inspections.
* The live data of the drift check is replaced by the NASA test fleets.
* The tests use a fake workspace for the release logic. They do not prove that a given subscription has the quota or the rights.
* The batch command is written and its definition is checked, but it has not run on Azure yet.
