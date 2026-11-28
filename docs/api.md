# API Reference

The `tcc_ironl` package. The ROS nodes in `tcc_ros` wrap these classes and read their settings from the parameter server.

## Parser

```{eval-rst}
.. automodule:: tcc_ironl.commands_parser
   :members: CommandParser, load_patterns, DEFAULT_SPEEDS
```

## Destination resolver

```{eval-rst}
.. automodule:: tcc_ironl.destination_resolver
   :members: DestinationResolver
```

## LLM interface and providers

```{eval-rst}
.. automodule:: tcc_ironl.interface
   :members: LLMInterface

.. automodule:: tcc_ironl.llm_provider
   :members: LLMProviderFactory, BaseLLMProvider, OpenAIProvider, ClaudeProvider, GeminiProvider, DeepSeekProvider, LlamaCppProvider, DEFAULT_MODELS, FALLBACK_REPLY
```

## Configuration

```{eval-rst}
.. automodule:: tcc_ironl.config
   :members:
```

## Model weights

```{eval-rst}
.. automodule:: tcc_ironl.weights
   :members:
```

## Interaction log

```{eval-rst}
.. automodule:: tcc_ironl.data_logger
   :members: DataLogger, LogEntry
```
