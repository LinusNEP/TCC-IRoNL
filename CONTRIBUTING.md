# Contributing to TCC-IRoNL

Thanks for your interest in improving TCC-IRoNL! Bug reports, fixes, documentation, new LLM providers and support for more robots are all welcome.

## Reporting issues

Open an [issue](https://github.com/LinusNEP/TCC-IRoNL/issues) with what you ran (launch files or `tcc-ironl` command, and your `config.yaml` changes), what you expected, what happened, and your environment. The output of `tcc-ironl doctor` covers most of the environment; please also give your OS, GPU, and whether you use Docker or a native ROS Noetic install. For a misunderstood command, include the exact sentence and the `LLM output:` line from the `tcc_main` log.

## Development setup

The language layer is plain Python and needs no ROS:

```bash
git clone https://github.com/LinusNEP/TCC-IRoNL.git && cd TCC-IRoNL
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[all,test]"
pytest
```

To work on the ROS nodes, follow the native install in the [documentation](https://linusnep.github.io/TCC-IRoNL/docs/installation.html). `install_python_deps.sh` installs this checkout in editable mode, so your changes to `tcc_ironl/` take effect on the robot without reinstalling.

## Where changes go

| Change | Where |
|--------|-------|
| Prompt, LLM providers, parsing, destination matching | `tcc_ironl/` (the ROS nodes import it), with tests in `tests/` |
| New action phrasing | `tcc_ros/config/action_dictionary.json`, plus a test in `tests/test_parser.py` |
| Robot behaviour (motion, navigation, perception) | `tcc_ros/src/tcc_ros/action_executor.py`, `vlm_node_SAM.py` |
| Default settings, destinations | `tcc_ros/config/config.yaml` |
| Documentation | `docs/` (build with `sphinx-build -W -b html docs docs/_build/html`) |

`tcc_ironl/data/config.yaml` and `tcc_ironl/data/action_dictionary.json` are copies of the files in `tcc_ros/config/`, bundled so the pip package works without the ROS package. Edit the `tcc_ros/config/` files, then copy them over:

```bash
cp tcc_ros/config/config.yaml tcc_ros/config/action_dictionary.json tcc_ironl/data/
```

The tests fail if the two copies differ.

## Pull requests

1. Keep a pull request to one topic, and describe how you tested it (unit tests, simulation, or a real robot).
2. Make sure `pytest` passes and, for documentation changes. CI runs the tests on Python 3.8 (ROS Noetic) and 3.12.
3. If you change behaviour users rely on, update the relevant page in `docs/`.
