# Contributing to SDA

SDA is a maintainer-led, MIT-licensed research library. Questions, reproducible bug reports and improvement proposals are welcome through the public [issue tracker](https://github.com/HarbingerOfFire/sda/issues). For a substantial design change, open an issue first so that the scientific goal, validation criteria and scope can be agreed before implementation.

## Development

1. Fork the project and create a branch from the current default branch.
2. Install Python 3.10+ and use a virtual environment.
3. Install the research and test dependencies from the repository root: `python -m pip install ".[research]"`.
4. Run `python -m unittest discover -s tests -v` and `python examples/synthetic_field.py`.
5. Open a pull request explaining the rationale, test results, limitations, and impact on existing catalogs. Add tests when changing behavior. Do not change a frozen release tag or overwrite historical validation evidence.

Use a minimal synthetic image or share only observational data you have permission to redistribute. Do not include credentials, private observations or proprietary catalogs in public issues. State software versions, platform, config and whether the input is integrated counts when reporting a numerical issue.

The maintainer reviews proposals and decides releases based on documented evidence. Support is provided on a best-effort basis; no response-time, scientific-accuracy or feature-delivery guarantee is made. Use the issue tracker for support, and use the version-specific DOI in CITATION.cff if the software contributes to scholarly work.
