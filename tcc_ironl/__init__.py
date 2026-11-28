"""TCC-IRoNL toolkit.

The ROS-free language layer of *The Conversation is the Command: Interacting with Real-World Autonomous Robots Through Natural Language* (HRI '24).

It turns a natural-language request into the structured action list that the TCC-IRoNL robot execution mechanism runs. The same modules are used by the ``tcc_ros`` ROS nodes, so what you try here is what the robot does:

- :class:`~tcc_ironl.llm_provider.LLMProviderFactory`: one interface to OpenAI, Anthropic (Claude), Google (Gemini), DeepSeek and llama.cpp.
- :class:`~tcc_ironl.interface.LLMInterface`: the system prompt and few-shot examples that make the LLM answer in ``Action N: ...`` form.
- :class:`~tcc_ironl.commands_parser.CommandParser`: parses that answer into action dictionaries such as ``{"action": "FORWARD", "distance": 1.5}``.
- :class:`~tcc_ironl.destination_resolver.DestinationResolver`: maps a spoken place name ("the kitchen", "restroom") to a configured destination.
- :mod:`tcc_ironl.weights`: finds or downloads the SAM checkpoint.
"""

__version__ = "0.1.0"

from .commands_parser import CommandParser, load_patterns  # noqa: E402
from .config import load_config  # noqa: E402
from .destination_resolver import DestinationResolver  # noqa: E402

__all__ = [
    "__version__",
    "CommandParser",
    "DestinationResolver",
    "load_config",
    "load_patterns",
]
