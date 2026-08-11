# JAX source dataset

This repository is the starting point for a learning project that will collect
JAX ecosystem source code for an LLM fine-tuning dataset.

## Structure

```text
.
|-- data/
|   `-- repos.json    # Curated repository manifest
|-- repos/            # Local clones; contents are ignored by Git
|-- scripts/
|   `-- collect.py    # Placeholder for the future collector
|-- .gitignore
`-- README.md
```

Each entry in `data/repos.json` contains the GitHub repository name, its clone
URL, and an `include` flag. All eight initial repositories are enabled.

The collector is intentionally not implemented yet.
