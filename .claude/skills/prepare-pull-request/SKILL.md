---
name: prepare-pull-request
description: Strip verbose comments, docstrings, unneeded tests and commit messages out of a finished change, then push and open a PR with a brief plain-English body. Use whenever the user asks to clean up code for a PR, tidy up before review, or open/raise a PR for work that is already written — and always before running `gh pr create`. Encodes hard limits (comments deleted by default, 1-2 lines each if kept, a new test deleted only if it cannot catch a real bug or another test already does, no absolute performance numbers anywhere) because the unguided default is far too verbose.
---

# Clean up and open a PR

The change already works. This skill deletes the writing around it, then ships it.

The bias is **delete**. Every comment, docstring line, commit-message bullet and PR
sentence starts out condemned and survives only by earning it under the rules below.
Assume the reviewer knows vLLM and can read Python.

Scope: only lines this branch added or touched. Leave pre-existing comments alone —
unrelated deletions make the diff harder to review.

## 1. Comments

List every comment line the branch adds, then justify them one at a time:

```bash
git diff origin/main...HEAD -U0 -- '*.py' |
  awk '/^\+\+\+ /{f=$2} /^\+[^+]/{ if ($0 ~ /^\+[[:space:]]*#/ || $0 ~ /"""/) print f": "$0 }'
```

A comment survives **only** if it carries information that is not in the code and that a
reviewer would otherwise get wrong:

- an external constraint (hardware alignment, stick size, dtype or layout limitation)
- an upstream bug number that explains a workaround (`torch-spyre#3770`)
- a unit or convention that no identifier in scope states
- why the ugly path is used instead of the obvious one

Delete everything else. Always delete:

- restatements of the next line (`# loop over the sequences`)
- section banners and step numbering (`# --- Step 2: build the mask ---`)
- history and diff narration (`# previously we used X`, `# changed to fix Y`)
- explanations of what a well-named function or variable already says
- speculative TODOs and notes-to-self
- multi-sentence essays justifying a design choice

What survives is **1-2 lines**, stating the fact with no build-up:

```python
# Head size must be a multiple of 64: 128-byte stick / 2 bytes per fp16 element.
```

Not this:

```python
# NOTE: We have to be careful here, because the Spyre hardware has a stick size of
# 128 bytes, and we are working in float16 which is 2 bytes per element, which means
# the head size has to be a multiple of 64 or the device cannot lay the tensor out
# correctly and we end up hitting a CPU fallback instead.
```

## 2. Docstrings

Same bias, plus:

- private helpers and self-evident functions get **none**
- everything else gets **one line**, and only if the name cannot carry it
- no `Args:` / `Returns:` / `Raises:` blocks unless the file already uses them
- never restate the signature, types or shapes that are already annotated
- no usage examples, no rationale, no "This function is responsible for..."

## 3. Tests

The bias is the opposite of comments: a test stays by default. A missing test can let a
real bug through, while a missing comment only makes the code harder to read. Delete a
test only when it clearly falls into one of the cases below.

Scope: new test functions and new parametrize cases. Check what the branch adds to
existing tests (new asserts, new setup) against the same list, but never delete it: raise
it to the user instead.

List them:

```bash
git diff origin/main...HEAD -U0 -- '*.py' |
  awk '/^\+\+\+ /{f=substr($2,3)} /^\+[^+]/{ if ($0 ~ /def test_|parametrize|pytest\.param\(/) print f": "substr($0,2) }'
```

It finds new functions and decorators only: a case added inside an existing parametrize
list shows up only in the diff of the test files.

For each test, ask: would it fail on a plausible bug in the code this branch adds?
Delete it when it is one of:

- tests of minor behaviour nobody would notice breaking
- tests that re-implement the code: the expected value comes from the same logic as the
  code under test, so the test passes whenever the code runs
- tests of Python, torch or vLLM rather than our code: after adding
  `os.environ.setdefault(name, "1")`, a test that the variable is `"1"` when unset only
  tests `setdefault`
- tests that never reach the changed code: everything mocked, or asserting on the mocks
- tests pinning constants, defaults, log text or private names, which break on any refactor
- duplicates of an existing test, and parametrize cases that take the same path as another case
- tests that cost far more than they are worth: a vLLM engine start or a Spyre run for
  something a unit test or an existing e2e test covers. Extend the existing test instead
  of adding one.

Never delete a regression test for the bug the branch fixes, a numerical check against a
CPU reference, or a probe on an upstream bug.

Keep tests grouped by component: a new test goes in the existing file of the component
it tests (like `tests/runtime/test_platform.py`), not in a new file for the feature. Create
a test file only for a new component. Move the branch's own new tests; never move existing
ones.

When unsure, ask the user: list the doubtful tests with a one-line reason each, rather
than delete them silently.

## 4. Leftovers

Delete debug prints, commented-out code, unused imports, scratch files, and probes that
only existed to prove the fix. Check what is actually in the diff:

```bash
git status --short
git diff origin/main...HEAD --stat
```

### Environment files

`uv.lock`, `pyproject.toml` and `spyre-rpms.lock` define the environment everyone
builds. Leave them out of the PR unless changing the environment is the point of it
(a dependency bump, a new dependency the code actually imports). They mostly change by
accident: a plain `uv lock` / `uv sync` / `uv add` re-resolves the lockfile, and local
pin experiments leak into `pyproject.toml`.

```bash
git diff origin/main...HEAD --stat -- uv.lock pyproject.toml spyre-rpms.lock
```

If that lists anything the change does not need, restore it from main:

```bash
git checkout origin/main -- uv.lock   # likewise for the other two
```

If the change does need one of them, keep that diff minimal (no unrelated transitive
bumps from a re-resolve) and say in the PR body why it changed.

### New models

If the PR adds a new model, audit every change outside the new model file
(`spyre_inference/models/<model>.py`) one at a time. For each, ask: is this patch really
necessary, or is there an established precedent for injecting the custom behaviour more
cleanly? Precedents to check first:

- the model's Spyre subclass in `spyre_inference/models/`, registered in
  `spyre_inference/models/__init__.py`
- a Spyre out-of-tree op in `spyre_inference/custom_ops/`
- a registry entry in `spyre_inference/config/model_configs.yaml`

Move anything that fits one of these, and drop anything that turns out not to be needed.
A change that stays in shared code (platform, worker, model runner, attention, other
models) must work for every model, not just the new one, and needs a one-line reason
in the PR body.

## 5. Format and verify

```bash
bash format.sh
uv run pytest -m "not upstream" --durations=0 <the tests that survived section 3>
```

Deleting comments cannot break code, but the formatter reflows what is left and those
changes must be committed. Re-run the tests so the PR body can honestly claim them;
`--durations=0` gives the cost rule of section 3 a number to judge by.

## 6. Verify commit signoffs and signatures

Every commit needs both:

- **DCO sign-off:** `Signed-off-by:` (`-s`), with the email matching GitHub, or DCO fails.
- **Signature:** a GPG/SSH signature (`-S`). `main` requires signed commits, so an unsigned commit blocks the merge.

```bash
git log --format='%h %G? %s' origin/main..
```

`%G?` checks the signature against the local keyring, not GitHub: `N` means unsigned and must be fixed, while `U` or `E` can still be a valid signature git cannot verify locally (an SSH key with no `gpg.ssh.allowedSignersFile`, or an untrusted or missing GPG key). After pushing, GitHub is the authoritative check:

```bash
gh api repos/torch-spyre/spyre-inference/commits/<sha> --jq .commit.verification.verified
```

Amend a commit that lacks either with `-s -S` before pushing. If no signing key is set up, run the `github-commit` skill.

## 7. Push

```bash
git push fork <branch-name>
```

Never force-push, never push to `main`. If history needs fixing, push a new branch. If
git identity is unset, run the `github-commit` skill first.

## 8. PR body

Write the body to `.pr_drafts/$(git branch --show-current).md` and use `--body-file`; inline `--body`
mangles multi-line text. The `.pr_drafts/` folder is gitignored, so drafts never land in
the diff.

Fill the repo template and keep the whole thing **under ~150 words**:

- **Description** — 1-3 plain-English sentences: what was wrong, what this does. Name the
  root cause if it is not obvious from the diff. No sub-headings, no bullet list restating
  the diff, no account of how the debugging went.
- **ADR** — check the change against the two tests in AGENTS.md's "Architecture decision
  records": link the record it adds or supersedes; when unsure whether it needs one, say so
  in one line and let the reviewers decide. Otherwise say nothing.
- **Related Issues** — `Closes #123`, or drop the section.
- **Test Plan** — the commands run and whether they passed, one line each.
- **Checklist** — tick honestly; leave CI unticked until it is green.

**No absolute performance data** — no tok/s, ms, GB or wall-clock figures, in the PR body,
the test plan or the commit message. Relative statements are fine ("one less copy per
step", "~15% fewer device transfers"). If the user wants numbers, they will ask.

```bash
mkdir -p .pr_drafts
# ... write the body to .pr_drafts/$(git branch --show-current).md ...
gh pr create --repo torch-spyre/spyre-inference --base main \
  --title "type(scope): what changed" --body-file ".pr_drafts/$(git branch --show-current).md" --draft
```

## Final gate

Reread the diff and the body once as the reviewer, then delete the sentence you are least
sure about. That instinct is right more often than not.
