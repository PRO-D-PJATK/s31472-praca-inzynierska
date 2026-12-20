import datetime as dt
import subprocess
import sys
import time
from pathlib import Path

import yaml


def git(*args):
    try:
        r = subprocess.run(["git", *args], capture_output=True, text=True)
    except FileNotFoundError:
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def start(cfg, allow_dirty=False):
    """Creates runs/<date>_<commit>_<config name>/ with a copy of the config and the commit id."""
    commit = git("rev-parse", "HEAD")
    changes = git("status", "--porcelain", "--untracked-files=no")
    if commit is None:
        if not allow_dirty:
            sys.exit("No git commit found. Commit the code first or use --allow-dirty.")
        commit, short = "none", "nogit"
    else:
        short = commit[:7]
        if changes:
            if not allow_dirty:
                sys.exit("Uncommitted changes in the code. Commit them first or use --allow-dirty "
                         "(results from such a run are not used in the thesis).")
            short += "-dirty"
    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = Path(cfg["paths"]["runs"]) / f"{stamp}_{short}_{cfg['name']}"
    k = 2
    while out.exists():
        out = Path(cfg["paths"]["runs"]) / f"{stamp}_{short}_{cfg['name']}_{k}"
        k += 1
    out.mkdir(parents=True)
    with open(out / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    state = "unknown" if commit == "none" else ("dirty" if changes else "clean")
    (out / "commit.txt").write_text(f"{commit}\n{state}\n", encoding="utf-8")
    return out


class Log:
    def __init__(self, path=None):
        self.f = open(path, "a", encoding="utf-8") if path else None

    def __call__(self, msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        if self.f:
            self.f.write(line + "\n")
            self.f.flush()
