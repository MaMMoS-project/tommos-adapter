# Changelog

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

This project uses [towncrier](https://towncrier.readthedocs.io/) and the changes for the upcoming release can be found in [changes](changes).

<!-- towncrier release notes start -->

## [tommos-adapter 0.1.0](https://github.com/MaMMoS-project/tommos-adapter/tree/0.1.0) – 2026-12-15

First version of the Ubermag adapter for the micromagnetic simulation package tommos.
- Two drivers are avilable: `HysteresisDriver` for running hysteresis loops and `MinDriver` for energy minimization with or without an external field.
- The function `create_mesh` can be used to create a mesh via `tommos mesh`. Alternatively, `read_mesh` can be used to read externally defined meshes.
- The function `set_magnetization` can be used to set values the initial values of the magnetization.
- `TommosRunner` is the external runner defining the `tommos` command to run.
- Plugins for `micromagneticdata` for reading simulation results.
- `visualization` module for high-level functions plotting meshes, magnetization fields, and hysteresis loops.
- Jupyter notebooks for quickstart, multigrain tutorial, and mesh generation.
