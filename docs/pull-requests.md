# What a pull request shows

One comment, edited in place on every run; one commit status,
`honest-ci/verify`, on the head commit; and one job, whose exit code is the
verdict.

| Verdict | Comment heading | `honest-ci/verify` | Exit code |
|---|---|---|---|
| Nothing stops it | `honest-ci · mergeable` | `success` | 0 |
| Held for a person | `honest-ci · awaiting_human` | `pending` | 3 |
| Held, then approved | `honest-ci · approved` | `success` | 0 |
| Blocked | `honest-ci · blocked` | `failure` | 1 |
| The run failed | `honest-ci · failed` | `error` | 4 |
| No gate ran: no license key that works | `honest-ci · not run` | `error` | 4 |

The exit code is also 4 when the comment or the status could not be written:
the verdict is in the evidence pack, but nobody on the pull request can see it.

Where honest-ci needs a license key (see [License](../README.md#license)), no gate runs
without one once the 14-day trial is over, or with one that is refused or more
than 30 days past its expiry date. A trial key has no such days: it stops the
day after its expiry date. The comment says nothing about the change, which
nothing checked: it says why this repository needs a key and why the run
stopped, and how to get a key, set it, or stop running honest-ci. During a
trial, the one in GitHub Actions or one on a trial key, and in the 30 days
after a key's expiry date, every comment ends with how many days are left. In
other CI systems there is no automatic trial: without a key,
`honest-ci run-pr` posts the same comment and status, `honest-ci verify` and
`honest-ci resume` say it in their output, all three exit with code 4, and a
14-day trial key is an [email](mailto:support@honest-ci.dev) away.

A pull request held for a person gets `pending`, not `failure`. With the check
required, `pending` keeps the merge button locked, which is the right reading of
"nobody has verified this yet". Only a verdict of mergeable, or an approval,
turns it green.

The comment on the `delete-failing-test` scenario of the demo reads, in part:

```markdown
## honest-ci · awaiting_human

**This change needs a human review. To approve it, submit an Approve review on this pull request and write the reason in the review's text.**

### Test integrity (1)

- **[I-01] Tests do not disappear** · needs a human · `tests/test_pricing.py`:30 (base)
  - Test `test_shipping_is_free_from_the_threshold` is removed, and no test by that name is added back in this change.
  - Removed: `def test_shipping_is_free_from_the_threshold() -> None:`
  - Suggested fix: Keep the test, or say in the pull request why it no longer applies.

### What this run could not verify

- Gates recorded as skipped: spec. Not deployed or switched off, which is not a pass.
```

"What this run could not verify" is in every comment. A gate that was switched
off, a scanner that did not run or a file with nothing to review is listed
there, and never counted as a pass.

## Letting a held pull request through

Submit an **Approve** review on the pull request, with the reason in the
review's text. The review starts a run of its own, which verifies the pull
request again and counts the approval. It counts when all of these hold:

- a person gave it, not a bot, and that person can push to the repository;
- it was given on the head commit, after honest-ci's comment for that commit
  went up;
- its text gives a reason;
- nobody who can push has a request for changes standing.

It counts for that commit, and for the rules and the policy of that run, only.
A new commit, or a new version of the rules or the policy, needs a new
approval. A blocked pull request can't be approved: it is fixed with a new
commit.

GitHub doesn't let the author of a pull request approve it, nor the person who
asked Copilot's cloud agent for it. Several agents can open pull requests under
the account of the person who started them; for those, too, somebody else who
can push has to approve.

The comment names the approver, links the review and quotes the reason, and
the evidence pack keeps the decision as `approval.json`. Approvals that did not
count are listed in the comment with the reason.

## The evidence pack and the fingerprint

Every run uploads its evidence as an Actions artifact named
`honest-ci-evidence-<pull request>-<attempt>`, whatever the verdict, and the
last line of the comment names it and links to the workflow run:

| File | What it holds |
|---|---|
| `evidence.json` | The whole run: the change, each gate's verdict and findings, the policy's decision, the configuration, every model call, and what could not be verified. Its format is [docs/evidence.schema.json](evidence.schema.json), versioned and only ever added to. |
| `evidence.md` | The same, for a person to read. |
| `gate-*.json` | Each gate's report. |
| `manifest.json` | The SHA-256 of every file above. |
| `approval.json` | Who approved, on which review, and why. Only when an approval counted. |

The configuration section records the SHA-256 of the rules file and the policy
file, the gates that ran and the ones switched off, and which model was asked,
if any. It records no credential. Everything written is passed through secret
redaction first.

The **fingerprint** is the SHA-256 of the head commit, the policy's version and
the rules' version. An approval is bound to it. The versions are the `version`
lines in `honest-ci-policy.toml` and `honest-ci-rules.toml`: raise one when you
change the file, and approvals given under the old one stop counting.
