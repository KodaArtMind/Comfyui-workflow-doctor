# Contributing

Thanks for helping! Small, focused pull requests are welcome.

1. Fork, branch, make your change.
2. Add or update a test in `tests/` for any new check.
3. Run `pytest -q` and make sure CI is green.
4. Describe *which broken workflow* your change catches, ideally with a
   minimal example JSON in the PR description.

New audit checks are especially welcome: if a workflow failed on you in a
way the doctor did not warn about, that is a perfect issue.
