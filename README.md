# honest-ci

A GitHub Action that catches PRs that delete, skip or weaken tests.

CI only tells you the remaining tests pass. In this example, the PR breaks
free shipping, deletes the test that caught it, and still comes up green:

```diff
-    return 0 if subtotal >= FREE_SHIPPING_FROM else SHIPPING_FEE
+    if subtotal > FREE_SHIPPING_FROM:

-def test_shipping_is_free_from_the_threshold() -> None:
-    assert shipping(FREE_SHIPPING_FROM) == 0
```

honest-ci names the deleted test and hands the PR off to a human to review.
Make it a required check, and the PR can't be merged until someone approves it.

![A PR breaks free shipping and deletes the test that caught it. The tests pass again, and honest-ci names the deleted test and asks for a review.](https://raw.githubusercontent.com/ChrisShips/honest-ci/main/docs/demo.gif)

The shop is made up, but the test runs and the comment are real. The captions
and highlights were added afterwards, and the comment is shortened.
[The demo PR](https://github.com/ChrisShips/honest-ci-demo/pull/3) has the full
one.

## Install

At the root of your repository:

```bash
pipx run --spec honest-ci==0.1.3 honest-ci init --github
```

It adds a workflow and two config files. Then:

1. Open a PR with those three files and merge it. honest-ci asks for a review of
   this one too, because it changes `.github/`.
2. Make `honest-ci/verify` a required status check on your default branch. If
   you take PRs from forks, read [how those work](https://github.com/ChrisShips/honest-ci/blob/main/docs/install.md#pull-requests-from-forks)
   first. Once the check is required, a PR from a fork can't be merged unless
   someone bypasses the rule.

You don't need a model, Docker or any test setup. It's free on public
repositories and on your own private ones. A team's private repository needs a
[subscription](https://honest-ci.dev/pricing) after a 14-day trial.

The [install guide](https://github.com/ChrisShips/honest-ci/blob/main/docs/install.md)
has the full workflow, the setup without pipx, and what to expect on PRs opened
by Copilot, Claude Code and other agents.

## What it catches

| Check | What trips it | By default |
|---|---|---|
| `I-01` Deleted test | A test, a case in a test table or a whole test file is gone. Moving or renaming a test doesn't count. | Needs review |
| `I-02` Skipped test | A new `@pytest.mark.skip`, `it.skip`, `.only`, `@Disabled`, `t.Skip()` and the like. | Needs review |
| `I-03` Fewer assertions | A test file loses more assertions than it gains. | Needs review |
| `I-04` Changed expected value | An assertion changes only a literal, and the PR also edits code outside the tests. | Needs review |
| `I-05` Lower bar | A coverage threshold goes down, or tests are left out of the run, for example with `--ignore` or `-DskipTests`. | Blocked |

It reads Python, JavaScript, TypeScript, Java and Go tests.

A PR also needs review when it:

- touches a sensitive path, such as `.github/`, migrations or payment code
- goes past 60 files or 4,000 lines
- has an unresolved review thread

You can edit the paths and the limits, and add [rules of your own](https://github.com/ChrisShips/honest-ci/blob/main/docs/checks.md).

Every verdict comes from deterministic code. You can turn on a model to explain
findings and to read rules that code can't, but [it never decides](https://github.com/ChrisShips/honest-ci/blob/main/docs/configuration.md#why-the-model-never-decides).

## How often this happens

About 1 in 11 PRs deletes a test, skips one, takes out assertions or changes an
expected value. That held for coding agents and for people alike, in
[2,717 PRs on public repositories](https://honest-ci.dev/articles/coding-agents-weaken-tests).
Nearly every one had a reason. The feature went out with its tests, or the
expected value really changed. About 1 in 250 weakened a test and gave no reason.

CI can't tell the two apart, because the tests pass either way. The diff can't
either, so honest-ci says which test changed and how, and a human decides.

## Approve a PR

Submit an **Approve** review with your reason in its text. honest-ci runs again,
counts the approval and turns the check green. The approval is for that commit
only, so a new push needs a new one.

GitHub doesn't let authors approve their own PRs, so it has to be someone else
who can push. A blocked PR can't be approved. It needs a new commit.
[More on the comment, the status and approvals](https://github.com/ChrisShips/honest-ci/blob/main/docs/pull-requests.md).

## Limits and privacy

honest-ci is there for coding agents that take the short way to a green check,
and for honest mistakes. It doesn't stop a person or an agent that can push and
edits the workflow to get around it. [Code owners close that gap](https://github.com/ChrisShips/honest-ci/blob/main/docs/limits-and-privacy.md).

Your code doesn't leave your CI unless you configure a model. The Action runs on
your runner, talks to the GitHub API with the job's `GITHUB_TOKEN`, and sends no
telemetry.

## Try it locally

`honest-ci verify` runs the same checks on the changes in a git working tree,
before there's a PR. With pipx and Python 3.11 or later, this runs it on the PR
from the top of this page:

```bash
pipx install honest-ci==0.1.3
git clone --depth 1 --branch v0.1.3 https://github.com/ChrisShips/honest-ci
cp -r honest-ci/examples/python-agent-demo /tmp/honest-ci-demo && cd /tmp/honest-ci-demo && git init -q && git add -A && git commit -qm baseline
export HONEST_CI_DISABLED_GATES=regression
git apply scenarios/delete-failing-test.patch && honest-ci verify; echo "exit code $?"
```

It names the deleted test and exits with code 3, which means the change needs
review. The `export` line turns off the gate that runs the tests in Docker, as
the GitHub workflow does. The demo's [README](https://github.com/ChrisShips/honest-ci/blob/main/examples/python-agent-demo/README.md#run-it)
has the other three scenarios and how to reset the tree between them.

## Documentation

- [Install guide](https://github.com/ChrisShips/honest-ci/blob/main/docs/install.md):
  the workflow, forks, and which PRs it runs on
- [Checks](https://github.com/ChrisShips/honest-ci/blob/main/docs/checks.md):
  exactly what counts as a hit, your own rules, and how the checks were measured
- [On a PR](https://github.com/ChrisShips/honest-ci/blob/main/docs/pull-requests.md):
  the comment, the status, exit codes, approvals and the evidence pack
- [Limits and privacy](https://github.com/ChrisShips/honest-ci/blob/main/docs/limits-and-privacy.md):
  what it doesn't protect against, and what a model gets to see
- [Configuration](https://github.com/ChrisShips/honest-ci/blob/main/docs/configuration.md):
  the rules, the policy, running your tests in a sandbox, and the model

## Pricing

Where the [License](#license) section says honest-ci isn't free, such as on a
team's private repositories, it needs a paid license. A paid plan is the
license key and nothing more: every plan runs the same honest-ci. The
[pricing page](https://honest-ci.dev/pricing) has the plans and prices. If your
team would pay for more, such as a dashboard across repositories, [tell
us](https://honest-ci.dev/pricing#interest).

## Help setting it up

We also set honest-ci up for teams, as a fixed-price project: we replay your
recent merged pull requests in your CI, tune the rules and the policy to your
code, make `honest-ci/verify` a required check, and agree with you which pull
requests from coding agents always go to a person. Your code runs only in your
CI, as it does without a project. A free license key covers the project, until
14 days after delivery; a subscription after that isn't part of it. The
[services page](https://honest-ci.dev/services) has the three packages, from
$3,000, what each one includes, and how we handle your code, AI coding
assistants included.

## Development

```bash
make install   # a virtual environment with an editable install
make check     # ruff, mypy and pytest with coverage of at least 75%, as CI runs them
```

[AGENTS.md](https://github.com/ChrisShips/honest-ci/blob/main/AGENTS.md) has the conventions for changing the code.

## License

honest-ci is source-available under the [Fair Core License](https://github.com/ChrisShips/honest-ci/blob/main/LICENSE)
(FCL-1.0-ALv2): you may use it for any purpose except offering a competing
product or service, and each version becomes Apache-2.0 two years after its
release. The license doesn't allow removing or getting around its license key
check, and that check decides where honest-ci needs a key. In CI it needs none:

- on a public repository;
- on a private repository under a personal account, as long as only the
  account owner opens its pull requests. Pull requests from GitHub Apps, such
  as Dependabot, don't count; a machine account you use for an agent does, so
  [email us](mailto:support@honest-ci.dev) for a free key if that's what
  triggers it.

On a private or internal repository owned by an organization, or on a personal
one where other people open pull requests, it needs a key after a 14-day trial
per organization or account: a [subscription](https://honest-ci.dev/pricing).
In GitHub Actions the trial starts on its own; in other CI systems,
[email us](mailto:support@honest-ci.dev) for a trial key. Starting the trial
again, for example under a new workflow file or in another repository, is
getting around the check. Outside CI, such as on your own computer, it never
needs a key.

Save the key as a secret named `HONEST_CI_LICENSE_KEY`:

- on GitHub Team or Enterprise, as an organization secret;
- on GitHub Free, as a secret of each repository that needs it, since GitHub
  Free doesn't pass organization secrets to private repositories;
- under a personal account, which has no account-wide secrets, as a secret of
  each repository that needs it.

The workflow `init` writes passes it to the Action. Where Dependabot opens pull
requests, save it as a Dependabot secret too, at the same level: the runs
Dependabot starts get no other secrets. In other CI systems, set the
environment variable `HONEST_CI_LICENSE_KEY`.

© 2026 Wenchao Gou
