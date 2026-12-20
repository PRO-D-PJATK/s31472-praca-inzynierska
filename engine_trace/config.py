from pathlib import Path

import yaml

LOCAL = Path("config/local.yaml")


def merge(a, b):
    out = dict(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge(out[k], v)
        else:
            out[k] = v
    return out


def read(path):
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("base", None)
    if base:
        cfg = merge(read(path.parent / base), cfg)
    return cfg


def load(path):
    # config file (with its base files), then config/local.yaml if it exists
    cfg = read(path)
    if LOCAL.exists():
        with open(LOCAL, encoding="utf-8") as f:
            cfg = merge(cfg, yaml.safe_load(f) or {})
    cfg["config_file"] = Path(path).as_posix()
    return cfg
