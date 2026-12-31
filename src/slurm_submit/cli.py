import os
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
import sys
import subprocess
import shlex
from typing import Optional
from omegaconf import OmegaConf
import math
import itertools
import yaml
import tempfile


class GPUType(Enum):
    A100 = "a100"
    V100 = "v100"


class MailType(Enum):
    BEGIN = "BEGIN"
    END = "END"
    FAIL = "FAIL"
    ALL = "ALL"
    TIME_LIMIT_90 = "TIME_LIMIT_90"
    TIME_LIMIT_80 = "TIME_LIMIT_80"
    TIME_LIMIT_50 = "TIME_LIMIT_50"
    ARRAY_TASKS = "ARRAY_TASKS"


class Partition(Enum):
    STANDARD = "standard"
    PRODUCTION = "production"
    RESEARCH = "research"
    DATAMOVER = "datamover"
    DATAMOVER_DEBUG = "datamover_debug"
    DEBUG = "debug"


@dataclass
class RunConfig:
    dry: bool = False
    script_with_args: str = "apps/train.py"
    memory: int = 32
    time: float = 3.0
    job_name: Optional[str] = None
    cpu_num: Optional[int] = None
    task_num: Optional[int] = None
    node_num: Optional[int] = None
    gpu: bool = True
    gpu_num: int = 1
    gpu_type: None | str = None
    # environment to activate instead of the .env's PYTHON_ENV
    env: Optional[str] = None
    cuda_version: str = "11.8.0"
    partition: Optional[str] = None
    exclude: Optional[str] = None
    # sbatch --dependency, raw Slurm syntax: afterok:123:124, afterany:123, singleton
    dependency: Optional[str] = None
    stdout: str = "slurm/slurm-%j.out"
    stderr: str = "slurm/slurm-%j.err"
    mail_type: Optional[str] = None


def parse_time(time_in_hours: float) -> str:
    
    hour = math.floor(time_in_hours)
    minutes = math.floor((time_in_hours - hour) * 60)
    
    return f"--time={hour:02d}:{minutes:02d}:00"


def parse_memory(memory_in_gb: int) -> str:
    
    return f"--mem={memory_in_gb}G"


def parse_gpu(gpu_num: int, gpu_type: None | str) -> str:
    
    if gpu_type is None:
        return f"--gres=gpu:" + str(gpu_num)
    
    gpu_type = GPUType(gpu_type).value
    return f"--gres=gpu:" + gpu_type + ":" + str(gpu_num)


def build_header(run_cfg: RunConfig) -> str:
    
    sbatch = "#SBATCH "
    header = ""
    header += sbatch + parse_time(run_cfg.time) + "\n"
    header += sbatch + parse_memory(run_cfg.memory) + "\n"
    if run_cfg.gpu:
        header += sbatch + parse_gpu(run_cfg.gpu_num, run_cfg.gpu_type) + "\n"
    
    if run_cfg.job_name is not None:
        header += sbatch + f"--job-name={run_cfg.job_name}" + "\n"

    if run_cfg.cpu_num is not None:
        header += sbatch + f"--cpus-per-task={int(run_cfg.cpu_num)}" + "\n"

    if run_cfg.task_num is not None:
        header += sbatch + f"--ntasks={int(run_cfg.task_num)}" + "\n"

    if run_cfg.node_num is not None:
        header += sbatch + f"--nodes={int(run_cfg.node_num)}" + "\n"
    
    stderr_flag = f"--error={run_cfg.stderr}"
    header += sbatch + stderr_flag + "\n"
    stdout_flag = f"--output={run_cfg.stdout}"
    header += sbatch + stdout_flag + "\n"
    if run_cfg.mail_type is not None:
        mailtype_flag = f"--mail-type={MailType(run_cfg.mail_type).value}"
        header += sbatch + mailtype_flag + "\n"
    
    if run_cfg.partition is not None:
        partition_flag = f"--partition={Partition(run_cfg.partition).value}"
        header += sbatch + partition_flag + "\n"

    if run_cfg.exclude is not None:
        header += sbatch + f"--exclude={run_cfg.exclude}" + "\n"

    if run_cfg.dependency is not None:
        header += sbatch + f"--dependency={run_cfg.dependency}" + "\n"
        # a parent that fails cancels this job, rather than leaving it pending
        # forever as DependencyNeverSatisfied
        header += sbatch + "--kill-on-invalid-dep=yes" + "\n"

    return header


def flatten_sweep(node: dict, prefix: str = "") -> dict:

    flat = {}
    for k, v in node.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            flat.update(flatten_sweep(v, key))
        else:
            flat[key] = v
    return flat


def parse_sweep(flag: str, source) -> list[str]:

    if isinstance(source, str):
        with open(source, "r") as f:
            values = yaml.safe_load(f)
    else:
        values = source

    if isinstance(values, dict):
        values = list(values.values())

    if not isinstance(values, list) or len(values) == 0:
        raise ValueError(f"sweep values for '{flag}' must be a non-empty list or dict")

    for v in values:
        if isinstance(v, (dict, list)):
            raise ValueError(f"sweep value {v!r} for '{flag}' must be a scalar, not a nested dict/list")

    return [f"{flag}={shlex.quote('null' if v is None else str(v))}" for v in values]


# one line per submitted job: job id, submit time, script with its args
LEDGER = "slurm/submitted.tsv"
# sacct states of a job that may still complete
UNFINISHED = {"PENDING", "RUNNING", "SUSPENDED", "COMPLETING", "REQUEUED", "RESIZING"}


def ledger(args: list[str]) -> None:

    if args == ["clear"]:
        if os.path.exists(LEDGER):
            os.remove(LEDGER)
        print(f"cleared {LEDGER}")
        return
    if args != ["print"] and not (args[:1] == ["remove"] and len(args) > 1):
        sys.exit("usage: submit ledger print | submit ledger remove <job id> ... | submit ledger clear")

    jobs = []
    if os.path.exists(LEDGER):
        with open(LEDGER, "r") as f:
            jobs = [line.rstrip("\n").split("\t", 2) for line in f if line.strip()]
    if not jobs:
        print("ledger is empty")
        return

    if args[0] == "remove":
        ids = set(args[1:])
        missing = ids - {j[0] for j in jobs}
        if missing:
            sys.exit(f"nothing removed, not in the ledger: {' '.join(sorted(missing))}")
        jobs = [j for j in jobs if j[0] not in ids]
        with open(LEDGER, "w") as f:
            f.writelines("\t".join(j) + "\n" for j in jobs)
        print(f"removed {len(ids)}, {len(jobs)} left in the ledger")
        return

    # -X: one row per job, no steps; -j alone searches the whole accounting history
    out = subprocess.run(
        ["sacct", "-X", "-n", "-P", "-o", "JobID,State,Elapsed", "-j", ",".join(j[0] for j in jobs)],
        check=True, stdout=subprocess.PIPE, text=True,
    ).stdout
    states = {}
    for line in out.splitlines():
        job_id, state, elapsed = line.split("|")
        states[job_id] = (state.split()[0], elapsed)  # "CANCELLED by 1234" -> CANCELLED

    completed, unfinished, bad = 0, 0, []
    for job_id, _, command in jobs:
        # a job sacct has no record of is listed, not assumed to be fine
        state, elapsed = states.get(job_id, ("UNKNOWN", ""))
        if state == "COMPLETED":
            completed += 1
        elif state in UNFINISHED:
            unfinished += 1
        else:
            bad.append((job_id, state, elapsed, command))

    print(f"{len(bad)} of {len(jobs)} jobs did not complete")
    for job_id, state, elapsed, command in bad:
        print(f"  {job_id}  {state:<13}  {elapsed:>10}  {command}")
    print(f"{completed} completed, {unfinished} pending or running")


def main():

    argv = sys.argv[1:]
    if argv[:1] == ["ledger"]:
        ledger(argv[1:])
        return

    if "--" in argv:
        i = argv.index("--")
        script_args, launcher_args = argv[:i], argv[i + 1:]
    else:
        script_args, launcher_args = argv, []

    default_cfg = OmegaConf.structured(RunConfig)
    cli_cfg = OmegaConf.from_cli(launcher_args)

    if hasattr(cli_cfg, "config"):
        file_cfg = OmegaConf.load(cli_cfg.config)
        del cli_cfg.config
    else:
        file_cfg = default_cfg

    sweeps = {}
    if hasattr(cli_cfg, "sweep"):
        if not OmegaConf.is_dict(cli_cfg.sweep):
            raise ValueError(
                "sweep expects sweep.<flag>=<values.yaml>, e.g. sweep.blood=biomarkers.yaml"
            )
        sweeps = flatten_sweep(OmegaConf.to_object(cli_cfg.sweep)) # type: ignore
        raw_keys = {
            a[len("sweep."):].split("=", 1)[0]
            for a in launcher_args
            if a.startswith("sweep.") and "=" in a
        }
        lost = raw_keys - set(sweeps)
        if lost:
            raise ValueError(
                f"conflicting sweep flags {sorted(lost)}: "
                "a sweep key cannot also be a prefix of another sweep key"
            )
        del cli_cfg.sweep

    cfg = OmegaConf.merge(default_cfg, file_cfg, cli_cfg) # type: ignore
    cfg: RunConfig = OmegaConf.to_object(cfg) # type: ignore

    if script_args:
        cfg.script_with_args = " ".join(script_args)
    
    header = build_header(cfg)

    payload = shlex.split(cfg.script_with_args)
    is_bash = bool(payload) and payload[0].endswith(".sh")

    if is_bash:
        if cfg.gpu and (cfg.gpu_num > 1):
            raise ValueError("gpu_num > 1 uses torchrun, which is python-only; a bash payload must manage its own parallelism")
        if sweeps:
            raise ValueError("sweeps emit key=value tokens, which a bash payload is not assumed to parse; pass trailing args after the .sh file instead")
        with open(payload[0], "r") as f:
            body = f.read()
        command = f"bash {cfg.script_with_args}"
        payload_args = payload[1:]
        # ponytail: .sh body is pasted verbatim under the header (assumed header-less)
        script_lines = [
            "#!/bin/bash\n",
            header + "\n",
            body,
        ]
    else:
        command = f"python {cfg.script_with_args}"
        if cfg.gpu and (cfg.gpu_num > 1):
            command = f"torchrun --standalone --nproc-per-node={cfg.gpu_num} {cfg.script_with_args}"
        payload_args = []
        script_lines = [
            "#!/bin/bash\n",
            header + "\n",
            "source ~/.bashrc\n",
            "set -a\n",
            "source .env\n",
            "set +a\n",
            f"PYTHON_ENV={cfg.env}\n" if cfg.env else "",
            f"module load cuda/{cfg.cuda_version}\n",
            f"echo 'activate env:'\n",
            f"echo $PYTHON_ENV\n",
            f"micromamba activate $PYTHON_ENV || exit 1\n",
            command + " \"$@\"\n"
        ]

    tmp_dir = "/dev/shm" if os.path.exists("/dev/shm") else "."
    fd, tmp_path = tempfile.mkstemp(
        prefix="sbatch_",
        suffix=".sh",
        dir=tmp_dir,
        text=True
    )
    with os.fdopen(fd, 'w') as f:
        f.writelines(script_lines)
    print(f"submit script written to {tmp_path}")
    os.chmod(tmp_path, 0o755)
    print_command = f"[gpu:{cfg.gpu};gpu_type:{cfg.gpu_type};gpu_num:{cfg.gpu_num};time:{cfg.time};memory:{cfg.memory}]"
    print_command += " " + command
    
    axes = []
    for flag, source in sweeps.items():
        if isinstance(source, str):
            print(f"loading sweep values for '{flag}' from {source}")
        axes.append(parse_sweep(flag, source))

    # --parsable: sbatch prints the bare job id ("id;cluster" on a federation)
    sbatch = ["sbatch", "--parsable", tmp_path, *payload_args]
    if len(axes) > 0:
        combos = [" ".join(combo) for combo in itertools.product(*axes)]
        submissions = [(combo, [*sbatch, *shlex.split(combo)]) for combo in combos]
    else:
        submissions = [(None, sbatch)]

    ids = []
    try:
        for combo, args in submissions:
            print(print_command + (f" {combo}" if combo is not None else ""))
            if not cfg.dry:
                out = subprocess.run(args, check=True, capture_output=True, text=True).stdout
                ids.append(out.strip().split(";")[0])
                print(f"Submitted batch job {ids[-1]}")
                # written per job, so a sweep that dies midway keeps the jobs it submitted
                os.makedirs(os.path.dirname(LEDGER), exist_ok=True)
                with open(LEDGER, "a") as f:
                    now = datetime.now().isoformat(timespec="seconds")
                    f.write(f"{ids[-1]}\t{now}\t{cfg.script_with_args}{' ' + combo if combo else ''}\n")
    except subprocess.CalledProcessError as e:
        print(f"Script exited with error: {e.returncode}")
        print(e.stderr, end="")
        if ids:
            print(f"submitted before the error: {':'.join(ids)}")
        print(f"submit script kept at {tmp_path} for inspection")
        sys.exit(e.returncode)

    if cfg.dry:
        print(f"(dry) submit script kept at {tmp_path}")
    else:
        os.unlink(tmp_path)
        # last line, bare: ids=$(submit ... | tail -1) chains the next stage with
        # dependency=afterok:$ids
        print(":".join(ids))


if __name__ == "__main__":
    main()
