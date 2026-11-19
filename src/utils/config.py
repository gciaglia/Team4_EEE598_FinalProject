"""YAML config loading with single-parent inheritance and dotted CLI overrides."""
import copy
import hashlib
import json
from pathlib import Path

import yaml


def _merge(base, override):
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path, overrides=()):
    path = Path(path)
    cfg = yaml.safe_load(path.read_text()) or {}
    parent = cfg.pop("inherit", None)
    if parent is not None:
        cfg = _merge(load_config(path.parent / parent), cfg)
    for item in overrides:
        key, value = item.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(value)
    return cfg


def config_hash(cfg):
    """Hash of the config excluding the seed, so seeds of one condition share a hash."""
    c = {k: v for k, v in cfg.items() if k != "seed"}
    return hashlib.sha1(json.dumps(c, sort_keys=True).encode()).hexdigest()[:10]


def condition_name(cfg):
    her = cfg["her"]
    if her["strategy"] == "none":
        name = "ddpg"
    elif her["strategy"] == "final":
        name = "her_final"
    else:
        name = f"her_{her['strategy']}_k{her['k']}"
    if (cfg.get("count_based") or {}).get("enabled"):
        name += "_count"
    return name
