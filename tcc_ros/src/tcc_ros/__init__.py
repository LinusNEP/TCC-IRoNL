try:
    import tcc_ironl  # noqa: F401  (the ROS-free core these nodes are built on)
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "tcc_ros needs the tcc-ironl toolkit from this repository. "
        "Activate the TCC-IRoNL virtualenv and run `pip install -e <path to TCC-IRoNL>` "
        "(install_python_deps.sh does this for you)."
    ) from e
