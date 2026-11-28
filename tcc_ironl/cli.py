"""``tcc-ironl`` command-line tool.

Try the language layer of TCC-IRoNL without ROS, Gazebo or a robot::

    tcc-ironl parse "Move forward 1.5 meters at 0.2 m/s; Turn left 90 degrees"
    tcc-ironl chat "Go between the secretary's office and the kitchen twice"
    tcc-ironl resolve "restroom"
    tcc-ironl destinations
    tcc-ironl download-weights
    tcc-ironl doctor
"""

import argparse
import importlib
import json
import os
import platform
import re
import sys
from typing import List, Optional

from . import __version__
from . import config as cfgmod
from .commands_parser import CommandParser, load_patterns

_ACTION_LINE = re.compile(r"Action\s*\d+\s*:", re.IGNORECASE)


def _as_action_lines(text: str) -> str:
    """Accept either LLM-style ``Action N: ...`` text or plain ``a; b; c`` steps."""
    if _ACTION_LINE.search(text):
        return text
    steps = [s.strip() for s in re.split(r"\n|;", text) if s.strip()]
    return "\n".join(f"Action {i}: {s}" for i, s in enumerate(steps, 1))


def _parser(args) -> CommandParser:
    cfg = cfgmod.load_config(args.config)
    speeds = cfgmod.get(cfg, "speeds", {}) or {}
    return CommandParser(patterns=load_patterns(args.patterns) if args.patterns else None, speeds=speeds)


def _resolver(args):
    from .destination_resolver import DestinationResolver

    return DestinationResolver(args.config or cfgmod.default_config_path(),
                               use_embeddings=not args.no_embeddings)


def _print(obj, as_json: bool) -> None:
    if as_json:
        print(json.dumps(obj, indent=2))
    elif isinstance(obj, list):
        for i, item in enumerate(obj, 1):
            print(f"{i}. {item}")
    else:
        print(obj)


def cmd_parse(args) -> int:
    actions = _parser(args).parse_actions(_as_action_lines(args.text))
    _print(actions, args.json)
    return 0 if actions else 1


def cmd_chat(args) -> int:
    from .interface import LLMInterface

    cfg = cfgmod.load_config(args.config)
    provider = args.provider or cfgmod.get(cfg, "models/llm_provider", "openai")
    model = args.model or (cfgmod.get(cfg, "models/llm_name") if not args.provider else None)
    api_key = cfgmod.resolve_api_key(provider, cfgmod.get(cfg, "models/llm_api_key"))
    env_var = cfgmod.API_KEY_ENV.get(provider)
    if env_var and not api_key:
        print(f"No API key for {provider}: set {env_var} or models/llm_api_key.", file=sys.stderr)
        return 2
    resolver_destinations = {
        info.get("display_name", slug): slug for slug, info in (cfg.get("destinations") or {}).items()
    }
    llm = LLMInterface(
        api_key=api_key,
        destinations=resolver_destinations,
        provider=provider,
        model_name=model,
        max_tokens=cfgmod.get(cfg, "models/llm_max_tokens", 500),
        temperature=cfgmod.get(cfg, "models/llm_temperature", 0),
        endpoint=cfgmod.get(cfg, "models/llm_endpoint") or None,
        timeout=cfgmod.get(cfg, "models/llm_timeout_seconds", 30),
    )
    reply = llm.process_input(args.text)
    result = {"provider": provider, "model": llm.llm_client.model_name,
              "type": reply["type"], "llm_output": reply["content"]}
    if reply["type"] == "ACTIONS":
        result["actions"] = _parser(args).parse_actions(reply["content"])
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"[{provider}:{result['model']}]\n{reply['content']}")
        if "actions" in result:
            print("\nParsed actions:")
            _print(result["actions"], False)
    return 0


def cmd_resolve(args) -> int:
    slug, how = _resolver(args).resolve(args.phrase)
    _print({"phrase": args.phrase, "destination": slug, "match": how}, args.json)
    return 0 if slug else 1


def cmd_destinations(args) -> int:
    cfg = cfgmod.load_config(args.config)
    dest = cfg.get("destinations") or {}
    if args.json:
        print(json.dumps(dest, indent=2))
        return 0
    for slug, info in dest.items():
        c = info.get("coords", {})
        aliases = ", ".join(info.get("aliases", []))
        print(f"{slug:24s} ({c.get('x', 0):8.3f}, {c.get('y', 0):8.3f}, {c.get('z', 0):6.3f})  {aliases}")
    return 0


def cmd_download_weights(args) -> int:
    from .weights import download_sam

    download_sam(args.model, args.dir, force=args.force)
    return 0


def cmd_config_path(args) -> int:
    print(cfgmod.default_config_path())
    return 0


def _has(module: str) -> bool:
    try:
        importlib.import_module(module)
        return True
    except Exception:
        return False


def cmd_doctor(args) -> int:
    from .weights import cache_dir, resolve_sam_checkpoint

    ok = True

    def line(status: str, label: str, detail: str = "") -> None:
        print(f"[{status:^4}] {label}{': ' + detail if detail else ''}")

    line("ok", "tcc-ironl", __version__)
    py_ok = sys.version_info >= (3, 8)
    ok &= py_ok
    line("ok" if py_ok else "FAIL", "Python", platform.python_version())

    cfg = cfgmod.load_config(args.config)
    line("ok", "Config", args.config or cfgmod.default_config_path())
    provider = cfgmod.get(cfg, "models/llm_provider", "openai")
    env_var = cfgmod.API_KEY_ENV.get(provider)
    has_key = bool(cfgmod.resolve_api_key(provider, cfgmod.get(cfg, "models/llm_api_key"))) if provider in cfgmod.API_KEY_ENV else False
    if env_var is None and provider in cfgmod.API_KEY_ENV:
        line("ok", f"LLM provider {provider}", "no key needed")
    else:
        ok &= has_key
        line("ok" if has_key else "FAIL", f"LLM provider {provider}",
             f"{env_var} set" if has_key else f"set {env_var} or models/llm_api_key")
    if provider == "openai":
        line("ok" if _has("openai") else "WARN", "openai SDK",
             "installed" if _has("openai") else "pip install 'tcc-ironl[openai]'")

    line("ok" if _has("sentence_transformers") else "info", "sentence-transformers",
         "installed" if _has("sentence_transformers") else "not installed: destination matching is exact + fuzzy only")

    if _has("torch"):
        import torch  # type: ignore

        cuda = torch.cuda.is_available()
        line("ok" if cuda else "WARN", "PyTorch", f"{torch.__version__}, CUDA {'available' if cuda else 'NOT available'}")
    else:
        line("info", "PyTorch", "not installed (only needed for the ROS perception node)")

    sam = resolve_sam_checkpoint(cfgmod.get(cfg, "models/sam_checkpoint", ""),
                                 cfgmod.get(cfg, "models/sam_model_type", "vit_b"))
    line("ok" if sam else "info", "SAM checkpoint",
         sam or f"not found in $SAM_MODEL_PATH or {cache_dir()} (tcc-ironl download-weights)")

    ros = os.getenv("ROS_DISTRO")
    line("ok" if ros else "info", "ROS", f"{ros} ({os.getenv('ROS_MASTER_URI', 'no ROS_MASTER_URI')})" if ros else "not sourced (only needed on the robot)")
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tcc-ironl", description="TCC-IRoNL language toolkit (no ROS needed).")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp, config=True):
        if config:
            sp.add_argument("--config", help="config.yaml to use (default: the bundled one)")
        sp.add_argument("--json", action="store_true", help="print JSON")
        return sp

    sp = common(sub.add_parser("parse", help="parse action text into action dictionaries (offline)"))
    sp.add_argument("text", help="'Action 1: ...' lines, or steps separated by ';'")
    sp.add_argument("--patterns", help="action_dictionary.json to use")
    sp.set_defaults(func=cmd_parse)

    sp = common(sub.add_parser("chat", help="send a request to the configured LLM and parse its answer"))
    sp.add_argument("text")
    sp.add_argument("--provider", choices=list(cfgmod.API_KEY_ENV))
    sp.add_argument("--model")
    sp.add_argument("--patterns", help="action_dictionary.json to use")
    sp.set_defaults(func=cmd_chat)

    sp = common(sub.add_parser("resolve", help="match a place name to a configured destination"))
    sp.add_argument("phrase")
    sp.add_argument("--no-embeddings", action="store_true", help="exact and fuzzy matching only")
    sp.set_defaults(func=cmd_resolve)

    sp = common(sub.add_parser("destinations", help="list configured destinations"))
    sp.set_defaults(func=cmd_destinations)

    sp = sub.add_parser("download-weights", help="download a SAM checkpoint from Meta")
    sp.add_argument("--model", default="vit_b", choices=["vit_b", "vit_l", "vit_h"])
    sp.add_argument("--dir", help="target directory (default: $TCC_IRONL_MODELS or ~/.cache/tcc_ironl)")
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(func=cmd_download_weights)

    sp = sub.add_parser("doctor", help="check API keys, CUDA, SAM weights and ROS")
    sp.add_argument("--config")
    sp.set_defaults(func=cmd_doctor)

    sp = sub.add_parser("config-path", help="print the path of the bundled config.yaml")
    sp.set_defaults(func=cmd_config_path)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
