# Limits and privacy

## What it protects against, and what it doesn't

honest-ci guards against a coding agent taking the short way to a green check,
and against honest mistakes. It does not guard against whoever can push to the
repository and edits the workflow to get around it, person or agent.

A pull request runs the workflow as the pull request has it. So a pull request
that edits `.github/workflows/honest-ci.yml` can skip honest-ci, or set
`honest-ci/verify` to `success` itself. honest-ci reads its rules and its
policy at the base commit, so a pull request can't loosen the rules it is
judged by, and a pull request that touches `.github/` or `honest-ci-*.toml` goes
to a person. But the workflow that reports that is the pull request's own.

Close that gap with code owners. Add a `CODEOWNERS` file:

```text
/.github/            @your-org/maintainers
/honest-ci-*.toml    @your-org/maintainers
```

and turn on **Require review from Code Owners** in the branch protection rule
or ruleset. A change to the workflow or the configuration then needs a code
owner's review whatever honest-ci says. On GitHub Free this is available for
public repositories only. Anyone allowed to bypass branch protection can still
merge anything.

With the regression gate on, your tests run in a Docker container with the
network off. Only the dependency install step gets the network. No credential
goes into the container.

## Privacy

- **Your code doesn't leave your CI, unless you configure a model.** The
  Action runs on your runner and talks to the GitHub API with the job's
  `GITHUB_TOKEN`. It sends no telemetry.
- **The model is off until you name one.** A vendor key that happens to be in
  the environment doesn't turn it on. When one is on, it is sent the pull
  request's diff (up to a size limit), its title and description, the gates'
  findings, the text of your judgment rules and the pull request's review
  comments. Nothing else from the repository.
- **Secrets are masked before anything is sent or written.** Every model
  request, artifact and log line goes through redaction of known credential
  shapes: forge tokens, model API keys, honest-ci license keys, bearer tokens,
  and `key: value` pairs with names like `password` or `token`. Redaction
  catches the shapes it knows. It is not a guarantee that nothing sensitive in
  your code reaches the model.
