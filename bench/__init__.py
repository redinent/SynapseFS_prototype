"""
Benchmark harness for SynapseFS.

Entry point is `run_benchmarks.py` at the repository root. The modules here are
support code, split out so the benchmark script itself reads as a list of
Problem-Statement clauses rather than as measurement plumbing:

  _harness   requirement registry, reporting, subprocess isolation, memory probes
  _fixtures  scripted generation of every checkpoint variant the suite needs
  _workers   operations that run inside isolated measurement subprocesses
  _syndiff   opening a .syndiff as a virtual mount without a FUSE mount
"""
