import os
from dataclasses import dataclass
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
    overrides: str | None = None
    memory: int = 32
    time: float = 3.0
    job_name: Optional[str] = None
    cpu_num: Optional[int] = None
    task_num: Optional[int] = None
    node_num: Optional[int] = None
    gpu: bool = True
    gpu_num: int = 1
    gpu_type: None | str = None
    cuda_version: str = "11.8.0"
    partition: Optional[str] = None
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


def main():

    argv = sys.argv[1:]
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
            f"module load cuda/{cfg.cuda_version}\n",
            f"echo 'activate env:'\n",
            f"echo $PYTHON_ENV\n",
            f"micromamba activate $PYTHON_ENV\n",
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
    
    overrides = []
    if cfg.overrides is not None:
        print(f"loading overrides from {cfg.overrides}")
        with open(cfg.overrides, "r") as f:
            overrides = yaml.safe_load(f) or []

    axes = []
    if len(overrides) > 0:

        if isinstance(overrides, list):
            axes.append(overrides)
        elif isinstance(overrides, dict):
            for k, vs in overrides.items():
                if not isinstance(vs, list) or len(vs) == 0:
                    raise ValueError(f"override values for '{k}' must be a non-empty list")
                axes.append([f"{k}={v}" for v in vs])
        else:
            raise ValueError

    for flag, source in sweeps.items():
        if isinstance(source, str):
            print(f"loading sweep values for '{flag}' from {source}")
        axes.append(parse_sweep(flag, source))

    if len(axes) > 0:
        parsed_overrides = [" ".join(combo) for combo in itertools.product(*axes)]
        submissions = [(override, ["sbatch", tmp_path, *payload_args, *shlex.split(override)]) for override in parsed_overrides]
    else:
        submissions = [(None, ["sbatch", tmp_path, *payload_args])]

    try:
        for override, args in submissions:
            print(print_command + (f" {override}" if override is not None else ""))
            if not cfg.dry:
                subprocess.run(args, check=True)
    except subprocess.CalledProcessError as e:
        print(f"Script exited with error: {e.returncode}")
        print(f"submit script kept at {tmp_path} for inspection")
        sys.exit(e.returncode)

    if cfg.dry:
        print(f"(dry) submit script kept at {tmp_path}")
    else:
        os.unlink(tmp_path)


if __name__ == "__main__":
    main()
