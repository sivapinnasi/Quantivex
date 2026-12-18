# Contributing to Quantivex

Thank you for your interest in contributing to **Quantivex**!

Quantivex is an independent open-source research project licensed under the [Apache License 2.0](LICENSE).

## Guidelines

1. **Evidence & Reproducibility:** Any benchmark or optimization claim must include exact model hashes, dataset fingerprints, hardware/runtime details, seeds, and comparisons against classical baselines.
2. **Classical-First Compatibility:** New features must work in classical-only mode without requiring external cloud or quantum credentials.
3. **No Secret Leakage:** Never commit API keys, credentials, or private model weights.
4. **Public Claim Guardrails:** Follow the reporting rules in [Roadmap & Governance](docs/roadmap-and-governance.md#public-claim-guardrails) when documenting solver results.

## Getting Started

1. Fork the repository and create a feature branch.
2. Review the [Architecture](docs/architecture.md) and [Optimization Formulation](docs/optimization-formulation.md) docs.
3. Submit a pull request with clear tests and documentation updates.
