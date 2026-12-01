![An abstract swarm of connected cyan, lavender, and coral nodes.](assets/readme/swarm.svg)

# Mikoshi: Open infrastructure for agent swarm research

Mikoshi is an open-source Python runtime for multi-agent AI research. Study how
large language model (LLM) agents coordinate in a shared repository to pursue a
common objective. Vary team size, models, instructions,
and resource limits; inspect recorded conversations, actions, file changes, and costs.

[Start an experiment](EXPERIMENTS.md#getting-started) ·
[Explore the architecture](ARCHITECTURE.md) ·
[Read the output schema](SCHEMA.md)

## How it works

- **Configure:** Choose the objective, agents, models, per-agent instructions,
  and token, time, and spending limits.
- **Coordinate:** Agents organize their work through shared Markdown pages and
  addressed comments, edit repository files, and run commands in Docker.
- **Evaluate:** Compare repeated trials from equivalent starting files using your
  own criteria or scorer. Keep graders and private evaluation data outside the
  target. See [experiment design](EXPERIMENTS.md#design-an-experiment).

Built-in providers: **OpenAI, Anthropic, and Google Gemini**. The host runs on
**Windows, macOS, and Linux**; agent commands run in Linux containers.
Add providers and peer protocols through [extensions](ARCHITECTURE.md).

## Quick start

Requires **Python 3.12+, Git, Docker, and a provider API key**.
Follow the [installation guide](EXPERIMENTS.md#getting-started) to install Mikoshi,
build the command image, and set credentials. Then:

```sh
mikoshi init experiment.json
mikoshi plan --config experiment.json
mikoshi check --config experiment.json --human
mikoshi run --config experiment.json
```

> [!IMPORTANT]
> Only `run` above starts paid work. A single trial edits its target **in place,
> including uncommitted files**. Spending uses the token prices you supply;
> in-flight requests can exceed the limit. Review changes before using them.

## Inspect a run

Start with `run.json` for settings, stop reason, token usage, accounted cost, and
evaluation status. Follow `records.jsonl` for the interaction timeline; inspect
`candidate/` for files from safely finished trials. Run completion does not establish
task success. See [monitoring and evaluation](EXPERIMENTS.md#inspect-a-run).

---

## Contributing

In an activated virtual environment:

```sh
python -m pip install -e ".[dev]"
python tests/support/development.py check
python tests/support/development.py build
```

`make check` and `make build` are also available. Tests mock providers and Docker;
they make no paid requests. See the [test guide](tests/README.md) for details.

Copyright 2026 Skye Gunasekaran. [MIT License](LICENSE) · [Third-party notices](THIRD_PARTY.md).
