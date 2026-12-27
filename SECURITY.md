# Security policy

Security fixes target the current beta line. Reproduce reports against the most recent available build when possible.

Use [GitHub private vulnerability reporting](https://github.com/Hitenze/opttx_release/security/advisories/new) to contact the maintainers. Include affected releases, environment, impact and a minimal reproducer using synthetic data. If the private form is unavailable, request a private contact channel from the maintainer without disclosing the details publicly. Avoid posting sensitive information in issues, pull requests or logs.

Install verified distributions. Load checkpoints, training recipes, local datasets and JAX compilation caches only from trusted sources. Checksums detect changes against a trusted digest. They do not identify who created a file. Review executable examples and third-party model code before running them.

Maintainers should reproduce the report in an isolated environment, coordinate a fix and regression test, notify affected users and publish an advisory when appropriate.
