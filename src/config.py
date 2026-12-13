import json
import os
from pathlib import Path
from typing import Any, Dict


def load_gateway_bundle(
    config_path: str = "data/gateway_config.sample.json",
    pricing_path: str = "data/model_pricing.json",
    keys_path: str = "data/seed_keys.json",
) -> Dict[str, Any]:
    with open(Path(config_path), "r", encoding="utf-8") as f:
        config = json.load(f)
    with open(Path(pricing_path), "r", encoding="utf-8") as f:
        pricing = json.load(f)
    with open(Path(keys_path), "r", encoding="utf-8") as f:
        seed_keys = json.load(f)

    for prov_name, prov_cfg in config.get("providers", {}).items():
        env_var = prov_cfg.get("api_key_env", "")
        prov_cfg["api_key"] = os.getenv(env_var, "")

    return {
        "config": config,
        "pricing": pricing,
        "tenants": seed_keys.get("tenants", []),
    }
