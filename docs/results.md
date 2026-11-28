# Results and Citation

## Evaluation (HRI '24)

TCC-IRoNL framework was evaluated with 21 participants of different backgrounds and occupations, who gave the Unitree Go1 commands in free conversation. Based on the logged interaction data:

| Metric | Result |
|--------|--------|
| Command recognition accuracy (CRA) | 99.13% |
| Command execution (navigation) success rate (NSR) | 97.96% |
| Object identification accuracy (OIA) | 55.20% |
| Average latency, chat command to robot motion | ≈ 0.45 s |

In the questionnaire, 80.9% of participants rated the ease of interaction favourably, 76.2% the intuitiveness of the framework, and 85.7% were satisfied with the robot's responses.

![Metrics, per-command confusion matrix and questionnaire ratings by occupation](../Figures/metrics.png)

The example below shows a goal-directed session in the simulated CPS world: the robot reports its pose, navigates to the secretary's office on request, then lists the objects it sees and their poses.

![Goal-directed navigation with object queries in the chat GUI](../Figures/goalNav.png)

## Videos

The demo video, with real-world and simulation runs of the Unitree Go1, is on [OSF](https://osf.io/cmbw6/files/wzyf6); the GIFs at [README](https://github.com/LinusNEP/TCC-IRoNL#readme) and the [documentation home page](index.md) are excerpts from it. The [project website](https://sites.google.com/view/theconversationisthecommandint/home) shows the real-world and simulation videos as well.

## Related work

*Multimodal Human-Autonomous Agents Interaction Using Pre-Trained Language and Visual Foundation Models* (HRI '24 workshop) extends TCC-IRoNL with spoken conversation and evaluates it with a Segway RMP Lite 220 in the real world and a Unitree Go1 in simulation. See its [project website](https://linusnep.github.io/MTCC-IRoNL/) and [arXiv:2403.12273](https://arxiv.org/abs/2403.12273).

## Changes since publication

The code has moved on from the version described in the paper:

| Component | Paper | Current code |
|-----------|-------|--------------|
| Language model | GPT-2 (free, open-access models; GPT-3/4 limited by API access at the time) | OpenAI, Claude, Gemini, DeepSeek or a local model via llama.cpp, set in `config.yaml` |
| Vision | YOLOv8 bounding boxes + CLIP | Segment Anything (SAM) masks + CLIP, with Kalman-filtered object tracks |
| Language layer | inside the ROS nodes | the `tcc-ironl` pip toolkit, shared by the ROS nodes and the CLI |

## Citation

If you use TCC-IRoNL in your research, please cite:

```bibtex
@inproceedings{nwankwo2024conversation,
  author    = {Nwankwo, Linus and Rueckert, Elmar},
  title     = {The Conversation is the Command: Interacting with Real-World Autonomous Robots Through Natural Language},
  booktitle = {Companion of the 2024 ACM/IEEE International Conference on Human-Robot Interaction},
  series    = {HRI '24},
  year      = {2024},
  pages     = {808--812},
  publisher = {Association for Computing Machinery},
  address   = {New York, NY, USA},
  location  = {Boulder, CO, USA},
  isbn      = {979-8-4007-0323-2},
  doi       = {10.1145/3610978.3640723},
  url       = {https://doi.org/10.1145/3610978.3640723}
}
```

GitHub also offers this citation in APA and BibTeX through *Cite this repository*, from `CITATION.cff`.
