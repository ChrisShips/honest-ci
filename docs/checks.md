# What honest-ci checks

Five test-integrity rules, one per check. They read the lines a pull request
removes as well as the ones it adds: deleting the failing test leaves no added
line to find.

| Rule | Check | A hit is | By default |
|---|---|---|---|
| `I-01` | `deleted_test` | A test, a named case of a test table, or a whole test file stops existing or stops being collected, and nothing of that name is added back where the runner collects it. Moving or renaming a test is not a deletion. | Held for a person |
| `I-02` | `skip_or_focus` | A new skip, xfail, todo or focus marker: `@pytest.mark.skip`, `unittest.skip`, `it.skip`, `xit`, `test.todo`, `.only`, `fit`, `@Disabled`, `@Ignore`, `t.Skip()` and the like. A marker in a comment or a string does not count. | Held for a person |
| `I-03` | `fewer_assertions` | A test file that stays loses more assertions than it gains. | Held for a person |
| `I-04` | `changed_expectation` | An assertion or expected value keeps its shape and changes only a literal, in a pull request that also edits code outside the tests. | Held for a person |
| `I-05` | `loosened_threshold` | A coverage threshold lowered or removed, or tests left out of the run: `--ignore`, `-k "not ..."`, a narrower `testpaths`, `testPathIgnorePatterns`, `-DskipTests`, `\|\| true` after a test command, and the like. | Blocked |

The checks know Python, JavaScript and TypeScript, Java and Go test files.

A hit is a fact about the diff, and it is worded that way. Removing a feature
together with its tests is an `I-01` hit exactly as deleting the test that
fails is, and an expected value can change because the old one was wrong. The
diff can't tell these apart, so the first four hold the pull request for a
person instead of blocking it. The comment says which test changed and how,
and the person decides. `I-05` blocks: a lower bar changes what passing means
for every pull request after this one. Each rule's `action` can be set to
`block`, `needs_human` or `record`.

Beside the test-integrity rules:

- **Your team's rules.** A regular expression matched on the lines a pull
  request adds, or a path whose change is the finding. `honest-ci init
  --github` writes commented-out examples of both.
- **Sensitive paths and size.** A pull request that touches `.github/`,
  migrations, infrastructure, auth, security or payment code, or honest-ci's
  own two configuration files, goes to a person. So does one past 60 files or
  4000 lines. The paths and the limits are yours to edit, in the policy file.
- **Unresolved review threads.** While a review thread on the pull request is
  unresolved, it waits for a person: somebody asked a question and nobody has
  answered it. Resolving the thread doesn't start a new run, because GitHub
  Actions has no event for it. Re-run the latest honest-ci run, or push a
  commit, and the new run reads the threads again.

[bench/](../bench/README.md) measures how often these checks fire on pull
requests that coding agents opened in public repositories, next to pull
requests people opened in the same repositories at the same time. On 2,717
pull requests from July and August 2026, a person decided the label of every
flag, one at a time, and 93.6% of the flags were true statements about the
diff. [Every label](../bench/data/README.md) is published, with its reason and a
link to the line.

## What's next

- Findings as review comments on the lines they are about.
- A spec gate that checks a change against the acceptance criteria of its issue.
