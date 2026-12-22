# Install honest-ci on GitHub

At the root of your repository:

```bash
pipx run --spec honest-ci==0.1.3 honest-ci init --github
```

It writes three files, and leaves alone any that already exist:

- `.github/workflows/honest-ci.yml` runs the Action on every pull request. It
  turns the regression gate off, so that a first install needs no Docker and no
  test setup.
- `honest-ci-rules.toml` holds the five test-integrity rules and
  commented-out examples of rules of your own.
- `honest-ci-policy.toml` requires the review gate and nothing else, and lists
  the sensitive paths.

Without pipx, copy the same three files from
[src/honest_ci/resources/](../src/honest_ci/resources): `github-workflow.yml` to
`.github/workflows/honest-ci.yml`, and the two TOML files to the repository
root.

Then:

1. **Commit the three files and open a pull request with them. That first pull
   request goes to a person, and it should.** The Action reads the rules and
   the policy at the pull request's base commit, which has neither yet, and the
   pull request changes `.github/`. Review it and merge it. Every pull request
   after it is judged by the files it merged.
2. **Make the verdict a merge requirement.** In the branch protection rule or
   ruleset for your default branch, require the status check
   `honest-ci/verify`. GitHub offers a check here only once it has reported
   in the past week, which it did on the first pull request. On a private
   repository, branch protection and rulesets need a paid plan. If your
   repository takes pull requests from forks, read
   [Pull requests from forks](#pull-requests-from-forks) first: with the check
   required, a pull request from a fork can't be merged unless someone
   bypasses the rule.
3. **Protect the configuration.** See
   [What it protects against](limits-and-privacy.md#what-it-protects-against-and-what-it-doesnt):
   a `CODEOWNERS` entry for `.github/` and `honest-ci-*.toml`.

This is the whole workflow it installs:

```yaml
# Verifies every pull request with honest-ci and reports back on it: one
# comment with the conclusion, and a commit status named honest-ci/verify.
# To make the verdict a merge requirement, add honest-ci/verify to the
# required status checks of the branch's protection rule.
name: honest-ci

# pull_request, never pull_request_target. honest-ci checks out and scans the
# pull request's own code, and pull_request_target would do that with a token
# that can write to this repository and with its secrets. On pull_request a
# fork's run gets a read-only token, so honest-ci writes the verdict to the
# job summary instead of the pull request.
#
# pull_request_review is how a person lets through a change that honest-ci
# hands to one: an Approve review on the head commit, with the reason in its
# text, from someone who can push. The run it starts verifies the pull request
# again and counts the approval. A dismissed review starts one too, so an
# approval that is taken back stops counting.
on:
  pull_request:
  pull_request_review:
    types:
      - submitted
      - dismissed

# What honest-ci uses, and nothing else.
permissions:
  contents: read  # check the code out and read the pull request
  pull-requests: write  # post and update the conclusion comment
  statuses: write  # set the honest-ci/verify commit status

# A push to the pull request cancels the run for the commit it replaced.
concurrency:
  group: ${{ github.workflow }}-${{ github.event.pull_request.number }}
  cancel-in-progress: true

jobs:
  run:
    runs-on: ubuntu-latest
    steps:
      # The pull request's head commit: by default a pull_request run checks
      # out a merge commit that is nowhere in the pull request. The whole
      # history, because honest-ci reads the rules and the policy at the base
      # commit. And no credential left in the checkout, where the pull
      # request's own code could read it.
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1
        with:
          ref: ${{ github.event.pull_request.head.sha }}
          fetch-depth: 0
          persist-credentials: false

      # Pinned to a release tag. For a pin nobody can move, replace the tag
      # with the commit SHA it points to.
      - uses: ChrisShips/honest-ci@v0.1.3
        with:
          # Needed on an organization's private or internal repository, and on
          # a personal account's private one where other people open pull
          # requests, after a 14-day trial. Save the key as an organization
          # secret on GitHub Team or Enterprise. Save it as a repository secret
          # on GitHub Free, which doesn't pass organization secrets to private
          # repositories, and under a personal account, which has no
          # account-wide secrets. If Dependabot opens pull requests, save it as
          # a Dependabot secret too, at the same level, since the runs it
          # starts get no other secrets. Anywhere else, leave the secret unset:
          # no key is asked for.
          license-key: ${{ secrets.HONEST_CI_LICENSE_KEY }}
        env:
          # The regression gate runs the test suite in a Docker sandbox. It is
          # off here so that a first install needs no test setup. To turn it
          # on, delete this line; to require it, also list "regression" in
          # required_checks in honest-ci-policy.toml.
          HONEST_CI_DISABLED_GATES: regression
```

[examples/python-agent-demo](../examples/python-agent-demo/README.md) is a small
shop whose tests an agent weakens in three ways. Its
[GITHUB.md](../examples/python-agent-demo/GITHUB.md) builds a repository from it to
try the Action on, and says what each pull request there should show.

## Which pull requests it runs on

The workflow runs on `pull_request` and `pull_request_review`. Whether GitHub
starts it for a pull request depends on who opened it. As GitHub's and the
agents' documentation stood in September 2026:

| Opened by | Does the workflow run? |
|---|---|
| A person, from a branch in the repository | Yes. |
| A person, from a fork | Yes, with a read-only token ([forks](#pull-requests-from-forks)). Depending on the repository's [setting for outside contributors](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/approve-runs-from-forks), GitHub may hold the run until someone with write access approves it. |
| GitHub Copilot's cloud agent | Not until someone with write access clicks **Approve and run workflows** on the pull request. An admin can turn that off: Settings → Copilot → Cloud agent, **Require approval for workflow runs** ([docs](https://docs.github.com/en/copilot/how-tos/use-copilot-agents/cloud-agent/configuring-agent-settings)). |
| A workflow, with the job's `GITHUB_TOKEN` | Not until someone with write access approves the run on the pull request. A GitHub App token or a personal access token runs it without approval ([docs](https://docs.github.com/en/actions/concepts/security/github_token)). |
| Claude Code's GitHub Action | Yes: by default it pushes as the Claude GitHub App. Given `github_token: ${{ secrets.GITHUB_TOKEN }}`, its pushes are the row above ([docs](https://code.claude.com/docs/en/github-actions)). |
| OpenAI Codex, Google Jules, Cursor, Devin | Their documentation doesn't say. Open one pull request with the agent and check that honest-ci ran before you rely on it. |

While a run waits for approval, the pull request has no `honest-ci/verify`
status. With the check required, it can't be merged until someone approves the
run and honest-ci reaches a verdict.

## Pull requests from forks

- A fork's run gets a read-only token, so honest-ci can't comment or set a
  status. It writes the verdict to the job summary instead, and the job still
  ends with the verdict's exit code.
- No approval can count on a fork's pull request: every run for it gets a
  read-only token, and the approval needs the window honest-ci's comment
  records.
- So with `honest-ci/verify` required, a pull request from a fork can't be
  merged unless someone bypasses the rule. If your repository takes pull
  requests from forks, weigh that before you make the check required.
- `pull_request_target` is refused. It would run the pull request's code with
  a token that can write to your repository and with its secrets.
