# SynapseFS Prototype --- Full Audit Prompt for Claude Code

I want to audit and test the current SynapseFS prototype. **Do NOT
implement Module 4 yet.** Do NOT make improvements or refactor code
unless absolutely necessary for running tests.

Our goal is to determine exactly what is currently implemented, what is
correct, what is partially correct, and what is missing/incorrect,
**module by module**, based strictly on the SynapseFS problem statement.

## 1. Read the problem statement

Read `References/SynapseFS.pdf` completely.

Also inspect `SynapseFS.md` if useful, but treat the PDF/problem
statement as the authoritative specification.

Extract all requirements for:

-   Module 1
-   Module 2
-   Module 3
-   Module 4
-   Cross-module requirements
-   Testing/benchmarking requirements
-   CLI requirements
-   Crash-safety/integrity requirements

**Do not assume that a feature is implemented just because a similarly
named file exists.**

## 2. Understand the complete existing codebase

Inspect the repository thoroughly before making any changes.

Pay particular attention to:

``` text
synapsefs/
├── alignment/
├── core/
├── io/
├── parser/
└── vcs/

tests/
References/
README.md
setup.py
pyproject.toml
```

Also inspect all other Python files, scripts, CLI entry points, and
documentation relevant to the PS.

Build a mental map of:

``` text
input checkpoint
      ↓
parsing/topology
      ↓
alignment
      ↓
compression/delta
      ↓
VCS/content-addressed storage
      ↓
reconstruction
      ↓
virtual filesystem
      ↓
distributed synchronization
```

## 3. Run the existing tests

Run the complete existing test suite.

Record:

-   number of tests passed
-   number failed
-   errors/exceptions
-   skipped tests
-   warnings that may indicate correctness problems

Also run relevant benchmarks where practical.

Do not hide failures or work around them.

## 4. Audit Module 1

Compare the actual implementation against **every Module 1 requirement
in the PS**.

Determine:

-   What is fully implemented?
-   What is mathematically/correctly implemented?
-   What is partially implemented?
-   What is missing?
-   What edge cases are not handled?
-   Are the existing tests sufficient?
-   Are there cases where the implementation passes tests but does not
    actually satisfy the PS?

For every requirement, classify it as exactly one of:

``` text
✅ COMPLETE / CORRECT
⚠️ PARTIAL / NEEDS ATTENTION
❌ MISSING / INCORRECT
❓ UNVERIFIED
```

Give evidence using exact file names, functions/classes, and relevant
code locations.

## 5. Audit Module 2

Perform the same detailed audit for Module 2.

Pay particular attention to:

-   lossless reconstruction
-   permutation-aware compression
-   residual representation
-   IEEE-754/floating-point handling
-   FM-Delta or the actual delta method implemented
-   byte-exact reconstruction
-   content-addressed storage
-   SHA-256 hashing
-   object storage
-   VCS/commit/tree representation
-   crash safety
-   atomic writes
-   corruption detection
-   checkout/reconstruction

Verify important claims experimentally wherever possible.

**Do not assume that a mathematically plausible implementation is
lossless. Test reconstruction against the original bytes.**

## 6. Audit Module 3

Perform a detailed audit of the Transparent Filesystem Access Layer.

Determine whether the implementation actually satisfies:

-   Linux target
-   FUSE/virtual filesystem requirements
-   POSIX operations required by ML libraries
-   `read()`
-   `mmap()`
-   `lseek()`
-   `stat()`
-   `open()`
-   `close()`
-   safetensors compatibility
-   reconstruction on demand
-   page/read-level reconstruction
-   no complete checkpoint pre-materialization
-   cold page-cache behavior
-   RAM/VRAM reconstruction requirements

**Do not mark Module 3 complete merely because a streaming reader
exists. Determine whether it actually satisfies the virtual
filesystem/mount requirements in the PS.**

If something cannot be verified in the current environment, mark it:

``` text
❓ UNVERIFIED
```

and explain exactly what needs to be tested.

## 7. Audit Module 4 --- DO NOT IMPLEMENT

We are deliberately skipping implementation of Module 4 for now.

Audit the current repository and determine:

-   Is any Module 4 functionality already present?
-   Are `push`, `pull`, `serve`, or equivalent functionality
    implemented?
-   Is there block-level/content-addressed synchronization?
-   Are missing blocks detected using hashes?
-   Is resumable synchronization implemented?
-   Is crash-safe synchronization implemented?
-   Is concurrent synchronization supported?

**Do not write Module 4 code.**

Clearly distinguish:

``` text
already implemented
partially implemented
completely missing
```

## 8. Test actual end-to-end behavior

Wherever possible, create temporary test scenarios without modifying the
production implementation.

Test things such as:

``` text
checkpoint → commit → store → checkout → reconstruction
```

and verify:

``` text
original bytes == reconstructed bytes
```

Test realistic edge cases and failure cases.

Look for:

-   silent corruption
-   incorrect hashes
-   incorrect metadata
-   broken references
-   missing objects
-   incorrect reconstruction
-   failures after interrupted writes
-   incorrect CLI behavior
-   assumptions that only work for toy examples

## 9. Produce a requirement-by-requirement scorecard

Create a table like:

  Module   Requirement   Status   Evidence          Test     Problem
  -------- ------------- -------- ----------------- -------- ---------
  M1       ...           ✅       `file:function`   test_x   None
  M1       ...           ⚠️       ...               ...      ...
  M2       ...           ❌       ...               ...      ...
  M3       ...           ❓       ...               ...      ...
  M4       ...           ❌       ...               ...      ...

Be very strict.

**Do not give a requirement a ✅ unless the code and/or an appropriate
test actually proves it.**

## 10. Create a Markdown audit report

After completing the investigation, create:

``` text
docs/prototype_audit.md
```

If the `docs` directory does not exist, create it.

The report should contain:

# SynapseFS Prototype --- Implementation & Correctness Audit

## 1. Executive Summary

Give a concise overview of the current state.

## 2. Repository Architecture

Explain what each major directory/file does and how the components
connect.

## 3. Test Results

Include the actual test results and commands used.

## 4. Module 1 --- Alignment

Include:

-   PS requirements
-   implementation
-   tests
-   verified correct parts
-   partial/problematic parts
-   missing parts

## 5. Module 2 --- Compression & VCS

Same structure.

## 6. Module 3 --- Transparent Filesystem

Same structure.

## 7. Module 4 --- Distributed Networking

**Audit only. No implementation.**

Clearly state what already exists and what is missing.

## 8. Cross-Module Issues

Identify problems where one module depends on another.

For example:

``` text
Module 1 → Module 2
Module 2 → Module 3
Module 2 → Module 4
```

## 9. Critical Bugs

List bugs that could cause incorrect results, corruption, failure of the
PS, or loss of marks.

Rank them:

``` text
🔴 CRITICAL
🟠 HIGH
🟡 MEDIUM
🟢 LOW
```

## 10. What's Completely Correct

Give a separate list of features that have strong evidence of being
correct.

## 11. What's Partially Correct

Explain exactly what works and what doesn't.

## 12. What's Missing

Give a concrete list.

## 13. What's Unverified

List things that require a specific environment/test to verify.

## 14. Recommended Fix Order

Give us the optimal order in which to fix the remaining problems.

**Do not implement those fixes yet.**

## 15. Final PS Compliance Summary

Give an overall module-wise status:

``` text
Module 1: ✅ / ⚠️ / ❌
Module 2: ✅ / ⚠️ / ❌
Module 3: ✅ / ⚠️ / ❌
Module 4: ✅ / ⚠️ / ❌
```

Explain why.

## Important rules

1.  **Do not implement Module 4.**
2.  **Do not rewrite existing modules.**
3.  **Do not modify production code just to make tests pass.**
4.  If you find a bug, report it rather than silently fixing it.
5.  Do not assume a feature is complete because a file/function exists.
6.  Test important claims wherever possible.
7.  Distinguish clearly between:
    -   proven correct
    -   partially correct
    -   missing
    -   unverified
8.  Use the actual PS as the source of truth.
9.  Include exact file/function references as evidence.
10. At the end, create only the audit report `docs/prototype_audit.md`
    and do not commit or push anything.

Start with investigation and testing. Do not modify production code.
