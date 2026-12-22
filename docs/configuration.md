# Configuration

## The rules and the policy

`honest-ci-rules.toml` says what the review gate checks. `honest-ci-policy.toml`
says which pull requests get an automated verdict at all: the gates a verdict
needs (`required_checks`), the sensitive paths, the size limits, and what an
unresolved review thread does. The comments in the files `init` writes explain
each setting. The Action reads both at the pull request's base commit.

A gate listed in `required_checks` that reached no verdict is not a pass. If
you list one that doesn't run, every pull request goes to a person.

## The regression gate

The regression gate runs your test suite in a Docker container, with the
network off, on the tree that has the change. It blocks when a test fails,
when coverage is below `HONEST_CI_COVERAGE_THRESHOLD` (default `0.70`), or when
coverage can't be measured. It knows Python projects (pytest) and Java projects
built with Maven.

To turn it on, delete the `HONEST_CI_DISABLED_GATES: regression` line from the
workflow. To require it, also add `"regression"` to `required_checks`. Set
`HONEST_CI_TEST_COMMAND` for a test command of your own, or
`HONEST_CI_COVERAGE_THRESHOLD: "0"` to switch the coverage check off.

## Turning the model on

Name a provider and give it its API key, from a repository secret, as
environment variables on the Action's step:

```yaml
      - uses: ChrisShips/honest-ci@v0.1.3
        with:
          license-key: ${{ secrets.HONEST_CI_LICENSE_KEY }}
        env:
          HONEST_CI_DISABLED_GATES: regression
          HONEST_CI_MODEL_PROVIDER: anthropic  # deepseek | qwen | glm | openai | anthropic
          ANTHROPIC_API_KEY: ${{ secrets.ANTHROPIC_API_KEY }}
```

Runs for pull requests from forks get no secrets, so they run without the
model. A provider name honest-ci doesn't know stops the run with exit code 2
rather than being read as "off": whoever wrote it meant on.

`openai` talks to OpenAI by default, and to any other chat-completions server
that `HONEST_CI_OPENAI_BASE_URL` names. `anthropic` talks to the Messages API.
Neither reads the vendors' own `OPENAI_BASE_URL` or `ANTHROPIC_BASE_URL`: those
belong to whichever tool exported them.

| | `openai` | `anthropic` |
|---|---|---|
| Default model | `gpt-6-astra` | `claude-opus-5` |
| Output cap | `max_completion_tokens`, 16000 | `max_tokens`, 16000 |
| `temperature` | Not sent. `HONEST_CI_OPENAI_TEMPERATURE` sends one | Not sent. `HONEST_CI_ANTHROPIC_TEMPERATURE` sends one |
| Timeout | 300 s | 300 s |

`HONEST_CI_OPENAI_MODEL` and `HONEST_CI_ANTHROPIC_MODEL` choose another model.
Most other OpenAI-compatible servers read the output cap as `max_tokens`,
which `HONEST_CI_OPENAI_MAX_TOKENS_PARAM=max_tokens` switches to. Plain HTTP is
accepted only for loopback hosts.

Three switches narrow what the model is used for, each `0` to turn off:
`HONEST_CI_MODEL_EXPLAIN`, `HONEST_CI_MODEL_JUDGMENT` and
`HONEST_CI_MODEL_TESTGEN`. [.env.example](../.env.example) lists every setting.

## Why the model never decides

A verdict decides what gets merged, and a person has to be able to say why it
came out the way it did. So every verdict is decided by deterministic code,
from the diff, the rules, the policy and the test results, and the evidence
pack says which rule or which test decided it.

The model is off until you name one. Once on, it does four things, each on a
short leash:

- It explains why a change was blocked. The explanation has to cite evidence
  the gates produced, and anything it can't cite is discarded whole.
- It reads judgment rules, the ones that can't be written as a pattern, such
  as "a new endpoint must be idempotent". What it finds has to name a rule in
  your rules file and point at a line the pull request adds; otherwise the
  whole answer is discarded. A finding it keeps sends the pull request to a
  person. It never blocks.
- When a pull request goes to a person, it writes that person a reading aid,
  under the same citation checks.
- With the regression gate on, it proposes regression tests for the code the
  change touched. They run once, apart from your own tests, and are deleted
  afterwards. If they fail, the pull request goes to a person; their result
  never counts toward your tests.

A model can't block, can't approve and can't change a verdict. A failed call,
or an answer that fails the checks, doesn't turn into a pass either: the
deterministic findings stand, and a judgment rule nobody could read is recorded
as not judged, which sends the pull request to a person.
