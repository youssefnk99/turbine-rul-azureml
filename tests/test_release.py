"""Release logic against a fake workspace. No Azure account is needed."""

import json
from enum import Enum
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from azure.core.exceptions import HttpResponseError, ResourceNotFoundError

from turbine_rul import cloud, gate, rollout

GOOD = [
    {"unit": 1, "cycle": 192, "rul": 3.0, "plan_maintenance": True},
    {"unit": 2, "cycle": 30, "rul": 121.0, "plan_maintenance": False},
]
WRONG = [{**GOOD[0], "plan_maintenance": False}, GOOD[1]]
PASSING = {"rmse": 12.5, "engines_due": 25, "due_found": 22}


class State(str, Enum):  # noqa: UP042, StrEnum prints differently
    """Same shape as the states returned by the Azure library."""

    ACTIVE = "Active"
    INACTIVE = "Inactive"
    SUCCEEDED = "Succeeded"
    FAILED = "Failed"


class Done:
    def __init__(self, value=None):
        self.value = value

    def result(self):
        return self.value


class FakeAzure:
    def __init__(self, traffic=None, answers=None, evaluation=None, live_tags=None):
        self.traffic = traffic
        self.answers = answers or {}
        self.evaluation = evaluation
        self.live_tags = live_tags or {}
        self.history, self.deployed, self.deleted, self.registered = [], [], [], []
        self.invocations = 0
        self.network = State.ACTIVE
        self.endpoint_state = State.SUCCEEDED
        self.conflicts = 0
        self.slots = set(traffic or {})
        self.clusters = []
        self.workspace_name = "mlw"
        self.workspaces = SimpleNamespace(get=self._workspace)
        self.compute = SimpleNamespace(
            get=self._cluster,
            begin_create_or_update=lambda c: (self.clusters.append(c.name), Done(c))[1],
        )
        self.jobs = SimpleNamespace(
            create_or_update=self._submit,
            stream=lambda name: None,
            get=lambda name: SimpleNamespace(status="Completed"),
            download=self._download,
        )
        self.models = SimpleNamespace(
            create_or_update=self._register,
            get=lambda name, version: SimpleNamespace(tags=self.live_tags),
        )
        self.online_endpoints = SimpleNamespace(
            get=self._endpoint,
            begin_create_or_update=self._save_endpoint,
            begin_delete=self._delete_endpoint,
            invoke=self._invoke,
        )
        self.online_deployments = SimpleNamespace(
            get=lambda name, endpoint_name: SimpleNamespace(model="azureml:turbine-rul:4"),
            begin_create_or_update=self._deploy,
            begin_delete=self._delete_slot,
            get_logs=lambda name, endpoint_name, lines: f"log of {name}",
            list=lambda endpoint_name: [
                SimpleNamespace(name=s, provisioning_state=State.SUCCEEDED, model="turbine-rul:4")
                for s in sorted(self.slots)
            ],
        )

    def _deploy(self, deployment):
        self.deployed.append(deployment)
        self.slots.add(deployment.name)
        return Done(deployment)

    def _delete_slot(self, name, endpoint_name):
        self.deleted.append(name)
        self.slots.remove(name)
        return Done()

    def _workspace(self, name):
        status = SimpleNamespace(status=self.network)
        return SimpleNamespace(managed_network=SimpleNamespace(status=status))

    def _cluster(self, name):
        if name not in self.clusters:
            raise ResourceNotFoundError("no cluster")

    def _submit(self, job):
        assert job._validate().passed  # same check as the real library before sending
        self.job = job
        return SimpleNamespace(name="job-1")

    def _download(self, name, download_path, output_name):
        folder = Path(download_path) / "named-outputs" / output_name
        folder.mkdir(parents=True)
        (folder / "evaluation.json").write_text(json.dumps(self.evaluation))

    def _register(self, model):
        self.registered.append(model)
        return SimpleNamespace(version="5")

    def _endpoint(self, name):
        if self.traffic is None:
            raise ResourceNotFoundError("no endpoint")
        return SimpleNamespace(
            name=name, traffic=dict(self.traffic), provisioning_state=self.endpoint_state
        )

    def _delete_endpoint(self, name):
        self.deleted.append(name)
        self.traffic = None
        return Done()

    def _save_endpoint(self, endpoint):
        if self.conflicts:
            self.conflicts -= 1
            raise HttpResponseError("(FailedIdentityOperation) Status: 'Conflict'")
        self.traffic = dict(endpoint.traffic or {})
        self.endpoint_state = State.SUCCEEDED
        self.history.append(self.traffic)
        return Done(endpoint)

    def _invoke(self, endpoint_name, deployment_name, request_file):
        self.invocations += 1
        answer = self.answers.get(self.invocations, GOOD)
        if isinstance(answer, Exception):
            raise answer
        return json.dumps(answer)


def roll(client):
    return rollout.roll_out(
        client, "rul", lambda slot: SimpleNamespace(name=slot), Path("r.json"), pause=0
    )


def test_first_deployment_takes_all_the_traffic():
    client = FakeAzure(traffic={})
    assert roll(client) == "blue"
    assert client.history == [{"blue": 100}] and client.deleted == []


def test_replacement_goes_step_by_step_then_removes_the_old_slot():
    client = FakeAzure(traffic={"blue": 100})
    assert roll(client) == "green"
    assert client.history == [{"green": 10, "blue": 90}, {"green": 50, "blue": 50}, {"green": 100}]
    assert client.deleted == ["blue"]


def test_wrong_decision_never_receives_traffic(capsys):
    client = FakeAzure(traffic={"green": 100}, answers={1: WRONG})
    with pytest.raises(rollout.RolloutError):
        roll(client)
    assert client.history == [{"green": 100}] and client.deleted == []
    assert "log of blue" in capsys.readouterr().out


def test_leftover_of_a_failed_attempt_is_removed_first():
    client = FakeAzure(traffic={"blue": 0})
    assert roll(client) == "blue"
    assert client.deleted == ["blue"] and client.traffic == {"blue": 100}


def test_interrupted_rollout_starts_again_from_the_old_model():
    client = FakeAzure(traffic={"blue": 90, "green": 10})
    assert roll(client) == "green"
    assert client.history[0] == {"blue": 100} and client.deleted == ["green", "blue"]


def test_failure_at_half_traffic_goes_back_to_the_old_model():
    client = FakeAzure(traffic={"blue": 100}, answers={3: ConnectionError("timeout")})
    with pytest.raises(rollout.RolloutError, match="traffic stays on blue"):
        roll(client)
    assert client.traffic == {"blue": 100} and client.deleted == []


def test_status_shows_each_slot(capsys):
    cloud.status(FakeAzure(traffic={"blue": 90, "green": 10}))
    shown = capsys.readouterr().out
    assert "blue: Succeeded, model turbine-rul:4" in shown and "log of green" in shown


def test_answer_encoded_twice_is_understood():
    rollout.check_answer(json.dumps(json.dumps(GOOD)))


def test_gate():
    assert gate.refusals({"FD001": PASSING}) == []
    assert gate.refusals({"FD001": {**PASSING, "rmse": 14.5}})
    assert gate.refusals({"FD001": {**PASSING, "due_found": 15}})
    assert gate.refusals({"FD001": PASSING}, live={"FD001": 11.0})
    assert gate.refusals({"FD001": PASSING}, live={"FD001": 12.4}) == []
    # A model that forgets a fleet it serves today must not replace the live one.
    assert gate.refusals({"FD001": PASSING}, live={"FD001": 12.5, "FD002": 13.0})
    assert gate.refusals({"FD009": PASSING})


def evaluation(**changes):
    return {"model": "xgboost", "test": {"FD001": {**PASSING, **changes}}}


def test_release_from_an_empty_workspace():
    client = FakeAzure(traffic=None, evaluation=evaluation())
    assert cloud.release(client, ["FD001"], pause=0) == "blue"
    model = client.registered[0]
    assert model.path == "azureml://jobs/job-1/outputs/release/paths/model"
    assert model.tags == {"training_job": "job-1", "rmse_FD001": "12.500"}
    assert client.traffic == {"blue": 100}
    assert client.clusters == ["cpu-cluster"]


def test_release_stops_when_the_network_is_not_ready():
    client = FakeAzure(traffic=None, evaluation=evaluation())
    client.network = State.INACTIVE
    with pytest.raises(SystemExit, match="network is Inactive"):
        cloud.release(client, ["FD001"], pause=0)
    assert client.clusters == [] and client.registered == []


def test_failed_endpoint_is_created_again_unless_it_serves_traffic():
    empty = FakeAzure(traffic={})
    empty.endpoint_state = State.FAILED
    empty.conflicts = 2
    cloud.ensure_endpoint(empty, "rul", pause=0)
    assert empty.deleted == ["rul"] and empty.traffic == {}

    serving = FakeAzure(traffic={"blue": 100})
    serving.endpoint_state = State.FAILED
    cloud.ensure_endpoint(serving, "rul")
    assert serving.deleted == [] and serving.traffic == {"blue": 100}


def test_jobs_receive_the_requested_fleets():
    train = cloud.training_job(["FD001", "FD002"])
    drift = cloud.drift_job("FD002", trained_by="job-7")
    assert train._validate().passed and drift._validate().passed
    assert str(train._build_inputs()["fleets"]) == "FD001 FD002"
    assert str(drift._build_inputs()["file"]) == "test_FD002.txt"
    reference = drift._build_inputs()["reference"].path
    assert reference == "azureml://datastores/workspaceblobstore/paths/azureml/job-7/release/"


def test_weekly_check_is_quiet_when_the_service_is_closed(capsys):
    assert cloud.drift_check(FakeAzure(traffic=None), "FD001") is False
    assert "no model is live" in capsys.readouterr().out


def test_refused_model_is_neither_registered_nor_deployed():
    client = FakeAzure(
        traffic={"blue": 100}, evaluation=evaluation(rmse=13.5), live_tags={"rmse_FD001": "12.5"}
    )
    assert cloud.release(client, ["FD001"], pause=0) is None
    assert client.registered == [] and client.deployed == [] and client.history == []


def test_azure_definitions_follow_the_official_schemas():
    from azure.ai.ml import (
        load_batch_endpoint,
        load_job,
        load_online_deployment,
        load_online_endpoint,
    )

    train = load_job("azureml/train-job.yml")
    assert "turbine_rul.train" in train.command
    assert load_job("azureml/drift-job.yml").outputs["report"].type == "uri_folder"
    assert load_online_endpoint("azureml/online-endpoint.yml").auth_mode == "aad_token"
    assert load_online_deployment("azureml/online-deployment.yml").instance_count == 1
    assert load_batch_endpoint("azureml/batch-endpoint.yml").name == "turbine-rul-batch"
    assert cloud.batch_deployment("rul-batch").settings.mini_batch_size == 1


def test_a_replacement_fits_in_a_small_subscription():
    """Core limits per family read on a new subscription."""
    from math import ceil

    from azure.ai.ml import load_compute, load_online_deployment

    limits = {"DSv2": 6, "DASv4": 4}
    sizes = {"Standard_DS2_v2": ("DSv2", 2), "Standard_D2as_v4": ("DASv4", 2)}
    training = load_compute("azureml/compute.yml")
    family, cores = sizes[training.size]
    used = {family: training.max_instances * cores}
    # Azure reserves 20 % more machines than requested for an online deployment.
    machines = ceil(1.2 * load_online_deployment("azureml/online-deployment.yml").instance_count)
    assert set(cloud.MACHINES) == set(rollout.SLOTS)
    for machine in cloud.MACHINES.values():
        family, cores = sizes[machine]
        used[family] = used.get(family, 0) + machines * cores
    assert all(used[family] <= limits[family] for family in used)


def test_cloud_and_local_use_the_same_packages():
    conda = yaml.safe_load(Path("azureml/conda.yml").read_text())["dependencies"][-1]["pip"]
    local = [
        line.strip()
        for line in Path("requirements.txt").read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]
    assert conda == local
