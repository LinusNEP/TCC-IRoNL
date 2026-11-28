# Maintaining TCC-IRoNL

> **This guide is for TCC-IRoNL maintainers.** It covers releasing the `tcc-ironl` package and updating the website and documentation. To use TCC-IRoNL, see the [documentation](https://linusnep.github.io/TCC-IRoNL/); to contribute, see [CONTRIBUTING.md](CONTRIBUTING.md).

## Access required

| Task | Requires |
| ---- | -------- |
| Releasing the toolkit | Permission to publish releases in the GitHub repository, and the `pypi` environment's trusted publisher set up on PyPI (one-time, see below) |
| Updating the documentation and website | Permission to merge into `main` |

## Release principle: verify, then publish

| Change | Checked by | Public once |
| ------ | -------------------- | ----------- |
| Code and documentation | Local tests and docs build; CI on the pull request | It is pushed to GitHub, where every branch is visible |
| Website and documentation | Pull requests only *build* the site | It is merged into `main`, which deploys it |
| `tcc-ironl` on PyPI | Building and installing the wheel locally | A GitHub release is published; a PyPI version number can never be reused |

## Documentation and website

GitHub Pages serves one site: `.github/workflows/docs.yml`:

| URL | Source |
| --- | ------ |
| `https://linusnep.github.io/TCC-IRoNL/` | `docs/`, the documentation |
| `https://linusnep.github.io/TCC-IRoNL/website/` | `website/`, an export of the project website (the original is on Google Sites) |

**Setup:** in the repository's **Settings → Pages**, set **Source** to **GitHub Actions**.

Build and check locally before opening a pull request:

```bash
pip install -e ".[docs]"
rm -rf _site && sphinx-build -W --keep-going -b html docs _site && mkdir -p _site/website && cp -r website/. _site/website/
python -m http.server -d _site 8000      # then open http://localhost:8000/ and /website/
```

`-W` turns warnings into errors, as in CI, so broken cross-references and missing images fail the build.

## Releasing `tcc-ironl` to PyPI

**Setup on PyPI:** add a trusted publisher for project `tcc-ironl` with owner `LinusNEP`, repository `TCC-IRoNL`, workflow `publish.yml` and environment `pypi`.

For each release:

1. Bump `__version__` in `tcc_ironl/__init__.py` (the version in `pyproject.toml` is read from it), and keep `tcc_ros/package.xml` in step.
2. Check the package locally:

   ```bash
   rm -rf dist && python -m build
   python -m venv /tmp/t && /tmp/t/bin/pip install dist/*.whl
   /tmp/t/bin/tcc-ironl --version && /tmp/t/bin/tcc-ironl parse "Move forward 1 meter"
   ```

3. Merge to `main`, then publish a GitHub release with the tag `v<version>`. `.github/workflows/publish.yml` builds the package and uploads it with trusted publishing; no API token is stored in the repository.

`pyproject.toml` declares the license in table form (`license = { text = "CC-BY-4.0" }`), which the setuptools versions for Python 3.8 (ROS Noetic) understand. Newer setuptools print a deprecation warning for it; this is expected.

## Keeping things current

- **LLM model names.** Providers retire models regularly. When one is announced, update `DEFAULT_MODELS` in `tcc_ironl/llm_provider.py`, `models/llm_name` in `tcc_ros/config/config.yaml`, and the table in `docs/configuration.md`.
- **ROS apt key.** The Dockerfiles install the key with `ros-apt-source`, which updates itself through apt. If a Docker build fails at `apt-get update`, check the [ROS signing key migration guide](https://discourse.openrobotics.org/t/ros-signing-key-migration-guide/43937) first.
- **SAM checkpoints** are downloaded from Meta's URLs listed in `tcc_ironl/weights.py`.
