# JOSS readiness — working checklist (2026-12-20)

Target: Journal of Open Source Software (JOSS), diamond open access. No submission has been made. The full scientific report is maintained separately; this repository contains the software paper as JOSS requires.

## Eligibility gate

The [submission requirements](https://joss.readthedocs.io/en/latest/submitting.html) currently require more than six months of public development history, meaningful iteration over time, demonstrated research use and good open-source practices. The first stable release was on 2026-12-18 and the owner reports that the repository was made public around that time. Do not infer an exact visibility-change timestamp from the Git tag. If the repository was public from December 18, six months elapse June 18, 2027; plan no earlier than June 19, contingent on verifying the actual date and the ongoing development/impact criteria. Recheck the rules before submission. The passage of time alone does not establish eligibility or acceptance.

- [x] MIT license, public software source and tagged stable release; creator-reported Zenodo DOI recorded in CITATION.cff.
- [x] Installable Python package and documented array/FITS workflow.
- [x] Automated tests in the repository and documentation of historical validation.
- [x] Draft software paper with the sections defined by the [paper guide](https://joss.readthedocs.io/en/latest/paper.html).
- [x] Proposed contributor/support guidelines, executable synthetic example and automated test workflow (review and verify hosted CI after merge).
- [ ] Verify current public date, accessible issue tracker and clone/install from a clean independent environment.
- [ ] Maintain actual public development, versioned releases where justified, issues/PRs and transparent design decisions over at least six months. Do not manufacture commits or retroactive dates.
- [ ] Invite at least one colleague to exercise the install/example or an authorized field and provide substantive feedback; document any actual external use if it occurs, without inventing adoption.
- [ ] Deposit the rights-cleared observational/benchmark inputs, replay scripts and extended technical report (or a linked reproducibility archive). The paper's benchmark numbers must be independently reproduced with public data before submission. Do not present private diagnostics as available. Verify both the exact software Zenodo record and eventual data DOI.
- [ ] Complete the AI usage disclosure: identify tools/model versions for the development history, and have the author thoroughly review and validate every AI-assisted change, claim, figure and reference. Record core human design decisions. See the [AI policy](https://joss.readthedocs.io/en/latest/policies.html#ai-usage-policy). AI may not conduct conversational interactions with editors or reviewers except translation.
- [ ] Confirm author competing-interest declaration and final disclosure of no financial funding; telescope access from the DPO owner was donated in kind. NMSU affiliation is the author's affiliation, not a claim of institutional project sponsorship.
- [ ] Render the paper with the official JOSS preview tooling, confirm citations and publication metadata, and review the [review criteria](https://joss.readthedocs.io/en/latest/review_criteria.html).
- [ ] When all gates are met, obtain author approval and submit the software paper; archive the actual reviewed revision if it differs from the initial release and update citation metadata.

## Policy and scope decisions

- No author publication fees and unrestricted reader access; JOSS chosen by author.
- Keep astronomy results in the separate technical report, not an extended results article in JOSS.
- Preserve the frozen 2026.12.18.stable algorithms and original archive. This readiness change introduces documentation, an example and CI only.
- Benchmark thresholds are fixed, not matched operating points. Association is not purity and injection recovery is conditional. Do not infer externally validated survey completeness or an adoption claim.
- Author approval, final competing-interest statement, model-version inventory, reproducible data access, and editorial screening remain open.
