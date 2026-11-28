# TCC-IRoNL Documentation

```bash
pip install tcc-ironl
```

## The Conversation is the Command

TCC-IRoNL enables human to interact with autonomous robots in natural language. A pre-trained large language model (LLM) decodes a high-level instruction such as *"go between the secretary's office and the kitchen twice"* into precise, robot-actionable commands, while a vision-language model (VLM) provides the robot a visual and semantic understanding of its surroundings. Instead of relying on the LLM to drive the robot directly, a robot execution mechanism (REM) runs each command through the ROS navigation stack, so that the robot's behaviour stays predictable.

In our HRI '24 evaluation with 21 participants, the framework reached 99.13% command recognition accuracy and 97.96% command execution success, with an average latency of about 0.45 s from chat command to robot motion (see [Results](results.md)).

<img src="../Figures/gifAnimation1.gif" width="49%" alt="Simulation demo: Unitree Go1 in Gazebo"> <img src="../Figures/real_world_optimize.gif" width="49%" alt="Real-world demo: Unitree Go1 quadruped">

**Try it without a robot.** The `tcc-ironl` pip package runs the same prompt, parser and destination matching as the robot, without ROS, Gazebo or a GPU, so you can try commands on a laptop first; see [Toolkit](toolkit.md).

```bash
tcc-ironl parse "Move forward 1.5 meters at 0.2 m/s; Turn left 90 degrees; Navigate to the kitchen"
tcc-ironl chat  "Go between the secretary's office and the kitchen twice"   # needs an LLM API key
```

# Useful Links

- Paper (HRI '24 Companion, pp. 808–812): [ACM DL](https://doi.org/10.1145/3610978.3640723) · [arXiv:2401.11838](https://arxiv.org/abs/2401.11838)
- Project website (method, results, poster, 2-minute presentation): [Google Sites](https://sites.google.com/view/theconversationisthecommandint/home)
- Demo video: [OSF](https://osf.io/cmbw6/files/wzyf6); data and resources: [OSF project](https://osf.io/cmbw6/)
- Related project, Multimodal TCC-IRoNL (HRI '24 workshop): [project website](https://linusnep.github.io/MTCC-IRoNL/) · [arXiv:2403.12273](https://arxiv.org/abs/2403.12273)
- Code and issues: [github.com/LinusNEP/TCC-IRoNL](https://github.com/LinusNEP/TCC-IRoNL)
- Toolkit on PyPI: [tcc-ironl](https://pypi.org/project/tcc-ironl/)

```{toctree}
:maxdepth: 2
:caption: Getting Started

installation
get_started
toolkit
```

```{toctree}
:maxdepth: 2
:caption: Using TCC-IRoNL

architecture
configuration
deployment
troubleshooting
```

```{toctree}
:maxdepth: 2
:caption: About

results
api
```
