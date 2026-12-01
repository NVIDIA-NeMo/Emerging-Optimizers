# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Run the CI test action's and workflow's shell steps with a fake docker."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import yaml
from absl import flags
from absl.testing import absltest, parameterized


flags.DEFINE_enum("device", "cpu", ["cpu", "cuda"], "Device to run tests on")
flags.DEFINE_integer("seed", None, "Random seed for reproducible tests")

ROOT = Path(__file__).resolve().parents[1]
ACTION = yaml.safe_load((ROOT / ".github/actions/test-template/action.yml").read_text())
WORKFLOW = yaml.safe_load((ROOT / ".github/workflows/cicd-main.yml").read_text())
ACTION_SHELL = ["bash", "--noprofile", "--norc", "-e", "-o", "pipefail", "-c"]

RUN_ID = "46546823410"
IMAGE = "766267172432.dkr.ecr.us-east-1.amazonaws.com/emerging-optimizers:d67f9ff8d5b0bd74b21f2b039b743dc6fe068b52"
DATA_PATH = "/mnt/datadrive/TestData/nemo-fw/TestData"
REGISTRY = "766267172432.dkr.ecr.us-east-1.amazonaws.com"
MERGE_COMMIT_SHA = "e1c9ae33a4510397ca39f05cd94569ae1365969a"  # pragma: allowlist secret
HOSTILE = (
    "$(touch proof)",
    "`touch proof`",
    '";touch proof;#',
    "';touch proof;#",
    "x' \"$(touch proof)\" 'y",
    "a\ntouch proof",
)
BAD_TIMEOUTS = ("a[$(touch proof)]", "30 + a[$(touch proof)]", "1.5", "", "30s")

FAKE_DOCKER = """#!{python}
import json, os, subprocess, sys
args = sys.argv[1:]
with open(os.environ["FAKE_DOCKER_LOG"], "a") as log:
    log.write(json.dumps(args) + "\\n")
if args[:1] == ["exec"]:
    command = [arg for arg in args[1:] if arg != "-t"][1:]
    if command[:1] == ["bash"]:
        sys.exit(subprocess.run(command, cwd=os.environ["FAKE_CONTAINER"]).returncode)
"""


def substitute(text: str, expressions: dict[str, str]) -> str:
    """Replace each `${{ }}` expression with its test value."""
    return re.sub(r"\$\{\{\s*(.*?)\s*\}\}", lambda match: expressions[match[1]], text)


def find_step(steps: list[dict], key: str, value: str) -> dict:
    """Return the step whose `key` equals `value`."""
    return next(step for step in steps if step.get(key) == value)


def action_expressions(**overrides: str) -> dict[str, str]:
    """Return the action's inputs as one CI run passes them, with overrides."""
    inputs = {
        "script": "L0_Tests_CPU",
        "cpu-only": "true",
        "timeout": "30",
        "is_unit_test": "true",
        "is_optional": "false",
        "container-image": IMAGE,
        "test-data-path": DATA_PATH,
        **overrides,
    }
    expressions = {f"inputs.{name}": value for name, value in inputs.items()}
    expressions["github.run_id"] = RUN_ID
    expressions["inputs.is_unit_test == 'true' && 'ci'"] = "ci" if inputs["is_unit_test"] == "true" else "false"
    expressions["steps.create.outputs.coverage-prefix"] = "unit-test" if inputs["is_unit_test"] == "true" else "e2e"
    return expressions


class FakeRunner:
    """A host workspace and a container workspace with stubbed commands."""

    def __init__(self, root: Path) -> None:
        """Create the workspaces and put fake `docker`, `uv` and `uuidgen` on PATH."""
        self.host = root / "host"
        self.container = root / "container"
        self.log = root / "docker.log"
        self.output = root / "github-output"
        bin_dir = root / "bin"
        for directory in (self.host, self.container / "tests" / "ci", bin_dir):
            directory.mkdir(parents=True)
        self.log.touch()
        self.output.touch()
        stubs = {
            "docker": FAKE_DOCKER.format(python=sys.executable),
            "uv": "#!/bin/sh\nexit 0\n",
            "uuidgen": "#!/bin/sh\necho 00000000-0000-0000-0000-000000000000\n",
        }
        for name, body in stubs.items():
            (bin_dir / name).write_text(body)
            (bin_dir / name).chmod(0o755)
        self.env = {
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "FAKE_DOCKER_LOG": str(self.log),
            "FAKE_CONTAINER": str(self.container),
            "GITHUB_OUTPUT": str(self.output),
            "GITHUB_SHA": "1" * 40,
        }

    def run(
        self, step: dict, expressions: dict[str, str], shell: list[str] = ACTION_SHELL
    ) -> subprocess.CompletedProcess:
        """Run one step's `run:` script with its `env:` as the runner would."""
        env = {**self.env, **{key: substitute(str(value), expressions) for key, value in step.get("env", {}).items()}}
        script = substitute(step["run"], expressions)
        return subprocess.run([*shell, script], cwd=self.host, env=env, capture_output=True, text=True)

    def docker_calls(self) -> list[list[str]]:
        """Return the argument lists docker was called with."""
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def outputs(self) -> dict[str, str]:
        """Return the key-value pairs written to GITHUB_OUTPUT."""
        return dict(line.split("=", 1) for line in self.output.read_text().splitlines())

    def stub_test_script(self, script: str, exit_code: int) -> None:
        """Create the test script the container runs; it leaves a marker."""
        path = self.container / "tests" / "ci" / f"{script}.sh"
        path.write_text(f"touch executed.marker\nexit {exit_code}\n")

    def assert_no_proof(self, test: absltest.TestCase) -> None:
        """Fail if any injected `touch proof` ran on the host or in the container."""
        test.assertFalse((self.host / "proof").exists())
        test.assertFalse((self.container / "proof").exists())


def docker_run_args(host: Path, cpu_only: bool, sleep_seconds: int, image: str, data_path: str) -> list[str]:
    """Return the `docker run` arguments the action passes today."""
    return [
        "run",
        "--rm",
        "-d",
        "--name",
        f"nemo_container_{RUN_ID}",
        *([] if cpu_only else ["--runtime=nvidia", "--gpus", "all"]),
        "--shm-size=64g",
        "--env",
        "TRANSFORMERS_OFFLINE=0",
        "--env",
        "HF_HOME=/home/TestData/HF_HOME",
        "--env",
        f"RUN_ID={RUN_ID}",
        "--volume",
        f"{host}/Emerging-Optimizers:/workspace",
        "--volume",
        f"{data_path}:/home/TestData",
        image,
        "bash",
        "-c",
        f"sleep {sleep_seconds}",
    ]


class TestTemplateActionTest(parameterized.TestCase):
    """Run the composite action's container steps against a fake docker."""

    def setUp(self) -> None:
        """Create a fresh fake runner."""
        self.runner = FakeRunner(Path(self.create_tempdir().full_path).resolve())
        self.steps = ACTION["runs"]["steps"]

    def start_and_create(self, expressions: dict[str, str]) -> None:
        """Pull the image, start the container and write job.sh."""
        for name in ("Docker pull image", "Start container", "Create run-script"):
            result = self.runner.run(find_step(self.steps, "name", name), expressions)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    @parameterized.parameters(
        ("L0_Tests_GPU", "false", "30", 1860, 1800, 0),
        ("L0_Tests_CPU", "true", "30", 1860, 1800, 0),
        ("L1_Tests_GPU", "false", "60", 3660, 3600, 0),
        ("L0_Tests_CPU", "true", "30", 1860, 1800, 1),
    )
    def test_ci_inputs_generate_pinned_scripts(
        self, script: str, cpu_only: str, timeout: str, sleep_seconds: int, timeout_seconds: int, exit_code: int
    ) -> None:
        """The scripts and commands for the inputs CI passes today stay byte-identical."""
        expressions = action_expressions(script=script, **{"cpu-only": cpu_only, "timeout": timeout})
        self.runner.stub_test_script(script, exit_code)
        self.start_and_create(expressions)
        host = self.runner.host
        gpu_args = " " if cpu_only == "true" else " --runtime=nvidia --gpus all"
        self.assertEqual(
            (host / "retry_job.sh").read_text(),
            "#!/bin/bash\n"
            f"docker container rm -f nemo_container_{RUN_ID} || true\n"
            f"docker run   --rm   -d   --name nemo_container_{RUN_ID}{gpu_args}   --shm-size=64g"
            f"   --env TRANSFORMERS_OFFLINE=0   --env HF_HOME=/home/TestData/HF_HOME   --env RUN_ID={RUN_ID}"
            f"   --volume {host}/Emerging-Optimizers:/workspace   --volume {DATA_PATH}:/home/TestData"
            f'   {IMAGE}   bash -c "sleep {sleep_seconds}"\n',
        )
        self.assertEqual(
            (host / "job.sh").read_text(),
            "#!/bin/bash\n\n(\n  set -e\n\n"
            f"  docker exec -t nemo_container_{RUN_ID} bash -c '    uv pip install --no-deps -e . &&"
            f'     bash tests/ci/{script}.sh &&     echo "Finished successfully." || echo "Did not finish."\'\n'
            ") 2>&1 | tee err.log\n",
        )
        self.assertEqual(
            self.runner.outputs(), {"coverage-prefix": "unit-test", "timeout_in_seconds": str(timeout_seconds)}
        )
        calls = self.runner.docker_calls()
        self.assertEqual(calls[0], ["pull", IMAGE])
        self.assertEqual(calls[1], ["container", "rm", "-f", f"nemo_container_{RUN_ID}"])
        self.assertEqual(calls[2], docker_run_args(host, cpu_only == "true", sleep_seconds, IMAGE, DATA_PATH))

        job = subprocess.run(["/bin/bash", "job.sh"], cwd=host, env=self.runner.env, capture_output=True, text=True)
        self.assertEqual(job.returncode, 0, job.stderr)
        self.assertTrue((self.runner.container / "executed.marker").exists())
        expected_tail = "Finished successfully." if exit_code == 0 else "Did not finish."
        self.assertEqual((host / "err.log").read_text().splitlines()[-1], expected_tail)

        check = self.runner.run(find_step(self.steps, "id", "check"), expressions)
        self.assertEqual(check.returncode, exit_code, check.stdout + check.stderr)
        self.assertEqual(
            self.runner.outputs()["coverage_report"],
            f"coverage-unit-test-{RUN_ID}-00000000-0000-0000-0000-000000000000",
        )

    @parameterized.parameters(*HOSTILE)
    def test_hostile_inputs_stay_literal(self, value: str) -> None:
        """Shell syntax in any input reaches docker and the container as data."""
        script, image, data_path = f"L0_{value}", f"img{value}", f"/data/{value}"
        expressions = action_expressions(
            script=script,
            is_optional=value,
            **{"cpu-only": value, "container-image": image, "test-data-path": data_path},
        )
        self.runner.stub_test_script(script, 1)
        self.start_and_create(expressions)
        job = subprocess.run(
            ["/bin/bash", "job.sh"], cwd=self.runner.host, env=self.runner.env, capture_output=True, text=True
        )
        self.assertEqual(job.returncode, 0, job.stderr)
        check = self.runner.run(find_step(self.steps, "id", "check"), expressions)
        self.assertEqual(check.returncode, 1, check.stdout + check.stderr)

        self.runner.assert_no_proof(self)
        self.assertTrue((self.runner.container / "executed.marker").exists())
        calls = self.runner.docker_calls()
        self.assertEqual(calls[0], ["pull", image])
        self.assertEqual(calls[2], docker_run_args(self.runner.host, True, 1860, image, data_path))

    @parameterized.product(step_name=("Start container", "Create run-script"), timeout=BAD_TIMEOUTS)
    def test_non_integer_timeout_fails_before_docker(self, step_name: str, timeout: str) -> None:
        """A timeout that is not a plain integer stops the step before any arithmetic or docker call."""
        result = self.runner.run(find_step(self.steps, "name", step_name), action_expressions(timeout=timeout))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("timeout must be an integer", result.stdout)
        self.runner.assert_no_proof(self)
        self.assertEqual(self.runner.docker_calls(), [])
        self.assertFalse((self.runner.host / "retry_job.sh").exists())
        self.assertFalse((self.runner.host / "job.sh").exists())
        self.assertNotIn("timeout_in_seconds", self.runner.outputs())


class ContainerBuildStepsTest(parameterized.TestCase):
    """Run the container build job's shell steps from cicd-main.yml."""

    def setUp(self) -> None:
        """Create a fresh fake runner."""
        self.runner = FakeRunner(Path(self.create_tempdir().full_path).resolve())
        self.steps = WORKFLOW["jobs"]["cicd-container-build"]["steps"]

    @parameterized.parameters(
        ("", "main", "refs/heads/main", REGISTRY, "main"),
        ("347", "pull-request/347", "refs/heads/pull-request/347", REGISTRY, "347"),
        ("", "pull-request/1$(touch proof)", "refs/heads/pull-request/1", REGISTRY, "pull-request-1touchproof"),
        ("", "x`touch proof`", 'refs/heads/x";touch proof;#', REGISTRY, "xtouchproof"),
        ("12", "pull-request/12", "refs/heads/pull-request/12", "reg$(touch proof)", "12"),
    )
    def test_cache_keys(self, pr_number: str, ref_name: str, ref: str, registry: str, key: str) -> None:
        """The cache key and cache target follow the ref and PR number, and refs stay data."""
        expressions = {
            "fromJSON(steps.get-pr-info.outputs.pr-info || '{}').number": pr_number,
            "github.ref_name": ref_name,
            "github.ref": ref,
            "needs.pre-flight.outputs.registry": registry,
        }
        result = self.runner.run(find_step(self.steps, "id", "cache_keys"), expressions)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.runner.assert_no_proof(self)
        self.assertEqual(
            self.runner.outputs(),
            {"key": key, "cache-to": f"type=registry,ref={registry}/emerging-optimizers:{key}-buildcache,mode=max"},
        )

    @parameterized.parameters(
        ("true", MERGE_COMMIT_SHA, MERGE_COMMIT_SHA),
        ("false", "", "1" * 40),
        ("true", "abc$(touch proof)", "abc$(touch proof)"),
    )
    def test_merge_commit_sha(self, is_pr: str, merge_commit_sha: str, expected: str) -> None:
        """PR runs build the merge commit, other runs build the pushed commit."""
        expressions = {
            "startsWith(github.ref, 'refs/heads/pull-request/')": is_pr,
            "fromJSON(steps.get-pr-info.outputs.pr-info || '{}').merge_commit_sha": merge_commit_sha,
        }
        shell = ["bash", "-x", "-e", "-u", "-o", "pipefail", "-c"]
        result = self.runner.run(find_step(self.steps, "id", "sha"), expressions, shell)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.runner.assert_no_proof(self)
        self.assertEqual(self.runner.outputs(), {"main": expected})


if __name__ == "__main__":
    absltest.main()
