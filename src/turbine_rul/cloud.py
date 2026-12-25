"""Commands that talk to the Azure Machine Learning workspace.

python -m turbine_rul.cloud release --fleets FD001
python -m turbine_rul.cloud drift --fleet FD002
python -m turbine_rul.cloud batch --fleet FD001
python -m turbine_rul.cloud status
python -m turbine_rul.cloud teardown
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

from . import gate, rollout

ROOT = Path(__file__).resolve().parents[2]
SPECS = ROOT / "azureml"
MODEL = "turbine-rul"
# Azure limits the cores of each family of machines. During a replacement both slots
# run at once, so each one uses its own family and fits in a small subscription.
MACHINES = {"blue": "Standard_DS2_v2", "green": "Standard_D2as_v4"}


def connect():
    from azure.ai.ml import MLClient
    from azure.identity import DefaultAzureCredential

    return MLClient(
        DefaultAzureCredential(),
        os.environ["AZURE_SUBSCRIPTION_ID"],
        os.environ["AZURE_RESOURCE_GROUP"],
        os.environ["AZURE_ML_WORKSPACE"],
    )


def text(state) -> str:
    """Azure returns states as plain text or as enum members, depending on the object."""
    return str(getattr(state, "value", state))


def endpoint_name() -> str:
    # Endpoint names are unique inside an Azure region.
    return os.environ.get("ENDPOINT_NAME", "turbine-rul")


def prepare(client) -> None:
    """Check that the network is ready and create the training cluster if needed."""
    from azure.ai.ml import load_compute
    from azure.core.exceptions import ResourceNotFoundError

    network = client.workspaces.get(client.workspace_name).managed_network
    status = text(getattr(getattr(network, "status", None), "status", None))
    if status != "Active":
        raise SystemExit(f"managed network is {status}: wait for the setup to finish, then retry")
    compute = load_compute(SPECS / "compute.yml")
    try:
        client.compute.get(compute.name)
    except ResourceNotFoundError:
        client.compute.begin_create_or_update(compute).result()


def training_job(fleets: list[str]):
    from azure.ai.ml import load_job

    changes = {"inputs.fleets": " ".join(fleets)}
    return load_job(SPECS / "train-job.yml", params_override=[changes])


def drift_job(fleet: str, trained_by: str):
    from azure.ai.ml import load_job

    changes = {
        "inputs.file": f"test_{fleet}.txt",
        "inputs.reference.path": f"azureml://jobs/{trained_by}/outputs/release/paths/",
    }
    return load_job(SPECS / "drift-job.yml", params_override=[changes])


def run_job(client, job, output: str, folder: Path) -> tuple[str, Path]:
    """Run a job to the end and download one of its outputs."""
    name = client.jobs.create_or_update(job).name
    client.jobs.stream(name)
    status = text(client.jobs.get(name).status)
    if status != "Completed":
        raise RuntimeError(f"job {name} ended with status {status}")
    client.jobs.download(name, download_path=str(folder), output_name=output)
    return name, folder / "named-outputs" / output


def live_tags(client, endpoint: str) -> dict[str, str]:
    """Tags of the model that is serving now. Empty when nothing is deployed."""
    from azure.core.exceptions import ResourceNotFoundError

    try:
        slot = rollout.live_slot(client.online_endpoints.get(endpoint).traffic)
    except ResourceNotFoundError:
        return {}
    if slot is None:
        return {}
    model_id = client.online_deployments.get(name=slot, endpoint_name=endpoint).model
    # Either azureml:name:3 or a long id ending in /models/name/versions/3
    version = str(model_id).rstrip("/").split("/")[-1].split(":")[-1]
    return client.models.get(MODEL, version=version).tags or {}


def live_rmse(client, endpoint: str) -> dict[str, float]:
    tags = live_tags(client, endpoint)
    return {k.removeprefix("rmse_"): float(v) for k, v in tags.items() if k.startswith("rmse_")}


def ensure_endpoint(client, name: str, pause: float = 60) -> None:
    """Create the endpoint if needed. A failed creation is removed, then started again."""
    from azure.ai.ml import load_online_endpoint
    from azure.core.exceptions import HttpResponseError, ResourceNotFoundError

    try:
        endpoint = client.online_endpoints.get(name)
    except ResourceNotFoundError:
        endpoint = None
    if endpoint is not None:
        # An endpoint that serves traffic is never deleted here, whatever its state.
        if endpoint.traffic or text(endpoint.provisioning_state) != "Failed":
            return
        client.online_endpoints.begin_delete(name=name).result()
    spec = load_online_endpoint(SPECS / "online-endpoint.yml")
    spec.name = name
    for attempt in range(10):
        try:
            client.online_endpoints.begin_create_or_update(spec).result()
            return
        except HttpResponseError as error:
            # Azure takes a few minutes to free the identity of a deleted endpoint.
            if "Conflict" not in str(error) or attempt == 9:
                raise
            time.sleep(pause)


def release(client, fleets: list[str], pause: float = 60) -> str | None:
    """Train in the cloud, apply the gate, register the model and roll it out."""
    from azure.ai.ml import load_online_deployment
    from azure.ai.ml.constants import AssetTypes
    from azure.ai.ml.entities import Model

    prepare(client)
    job = training_job(fleets)
    with tempfile.TemporaryDirectory() as tmp:
        run, folder = run_job(client, job, "release", Path(tmp))
        evaluation = json.loads((folder / "evaluation.json").read_text())

    name = endpoint_name()
    reasons = gate.refusals(evaluation["test"], live_rmse(client, name))
    if reasons:
        print("refused:\n" + "\n".join(reasons))
        return None

    model = client.models.create_or_update(
        Model(
            name=MODEL,
            path=f"azureml://jobs/{run}/outputs/release/paths/model",
            type=AssetTypes.MLFLOW_MODEL,
            description=f"{evaluation['model']} trained on {' '.join(fleets)}",
            tags={
                "training_job": run,
                **{f"rmse_{f}": f"{r['rmse']:.3f}" for f, r in evaluation["test"].items()},
            },
        )
    )

    ensure_endpoint(client, name, pause)

    def make_deployment(slot: str):
        spec = load_online_deployment(SPECS / "online-deployment.yml")
        spec.name, spec.endpoint_name = slot, name
        spec.model = f"azureml:{MODEL}:{model.version}"
        spec.instance_type = MACHINES[slot]
        return spec

    slot = rollout.roll_out(
        client, name, make_deployment, SPECS / "sample-request.json", pause=pause
    )
    print(f"model {MODEL}:{model.version} is live in {slot}")
    return slot


def drift_check(client, fleet: str) -> bool:
    """Compare a fleet with the training data of the live model."""
    tags = live_tags(client, endpoint_name())
    if not tags:
        raise RuntimeError("no model is live: nothing to compare with")
    job = drift_job(fleet, tags["training_job"])
    with tempfile.TemporaryDirectory() as tmp:
        _, folder = run_job(client, job, "report", Path(tmp))
        result = json.loads((folder / "drift_report.json").read_text())
    print(json.dumps({k: v for k, v in result.items() if k != "signals"}, indent=2))
    return bool(result["drift"])


def batch_deployment(endpoint: str):
    from azure.ai.ml.constants import BatchDeploymentOutputAction
    from azure.ai.ml.entities import ModelBatchDeployment, ModelBatchDeploymentSettings

    return ModelBatchDeployment(
        name="fleet",
        endpoint_name=endpoint,
        model=f"azureml:{MODEL}@latest",
        compute="cpu-cluster",
        settings=ModelBatchDeploymentSettings(
            # One file holds complete engines, so a file is never split.
            mini_batch_size=1,
            instance_count=1,
            max_concurrency_per_instance=1,
            output_action=BatchDeploymentOutputAction.APPEND_ROW,
            output_file_name="predictions.csv",
            error_threshold=0,
        ),
    )


def batch(client, fleet: str) -> str:
    """Score a whole fleet at once, without a server that stays on."""
    from azure.ai.ml import Input, load_batch_endpoint

    endpoint = load_batch_endpoint(SPECS / "batch-endpoint.yml")
    endpoint.name = f"{endpoint_name()}-batch"
    client.batch_endpoints.begin_create_or_update(endpoint).result()
    client.batch_deployments.begin_create_or_update(batch_deployment(endpoint.name)).result()
    endpoint = client.batch_endpoints.get(endpoint.name)
    endpoint.defaults.deployment_name = "fleet"
    client.batch_endpoints.begin_create_or_update(endpoint).result()
    data = client.data.get(f"cmapss-batch-{fleet.lower()}", label="latest")
    job = client.batch_endpoints.invoke(
        endpoint_name=endpoint.name, inputs={"data": Input(type="uri_folder", path=data.id)}
    )
    print(f"batch job {job.name}")
    return job.name


def status(client) -> None:
    """Print the state of each slot, its share of the traffic and its last log lines."""
    name = endpoint_name()
    endpoint = client.online_endpoints.get(name)
    print(f"{name}: {text(endpoint.provisioning_state)}, traffic {endpoint.traffic}")
    for slot in client.online_deployments.list(endpoint_name=name):
        print(f"{slot.name}: {text(slot.provisioning_state)}, model {slot.model}")
        print(rollout.container_log(client, name, slot.name))


def teardown(client) -> None:
    """Delete the online endpoint, the main cost when nothing is running."""
    client.online_endpoints.begin_delete(name=endpoint_name()).result()
    print(f"{endpoint_name()} deleted")


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("release").add_argument("--fleets", nargs="+", default=["FD001"])
    commands.add_parser("drift").add_argument("--fleet", default="FD001")
    commands.add_parser("batch").add_argument("--fleet", default="FD001")
    commands.add_parser("status")
    commands.add_parser("teardown")
    args = parser.parse_args()

    client = connect()
    if args.command == "release":
        raise SystemExit(0 if release(client, args.fleets) else 1)
    if args.command == "drift":
        found = drift_check(client, args.fleet)
        if path := os.environ.get("GITHUB_OUTPUT"):
            with open(path, "a") as f:
                f.write(f"drift={str(found).lower()}\n")
    elif args.command == "batch":
        batch(client, args.fleet)
    elif args.command == "status":
        status(client)
    else:
        teardown(client)


if __name__ == "__main__":
    main()
