# Contributing

Bug reports, questions and pull requests are welcome on
[GitHub](https://github.com/Leiden-Cell-Observatory/omero_annotate_ai/issues). For a larger
change, open an issue first, so that we can agree on the approach.

- **Set up, test, rules of the code:** [`AGENTS.md`](AGENTS.md) (written for people and coding
  agents alike).
- **How the package is put together:** [`docs/architecture.md`](docs/architecture.md).
- **Bug reports:** say what you did, what happened and which version you have
  (`pip show omero-annotate-ai`). Leave out passwords, login names and unpublished images.

By contributing you agree that your work is published under the license of the package,
[GPL-2.0-or-later](LICENSE).

## Releases

Publishing a GitHub release with a `v*` tag uploads the package to PyPI; `app-v*` tags are for
the installer of the desktop app and stay off PyPI. Right after a release, set `version` in
`pyproject.toml` to the next development version (`0.8.0.dev0`) and update the installer's lock
(see `AGENTS.md`), so that sets made in between do not claim to come from the release.
