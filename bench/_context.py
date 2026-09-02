"""Shared state handed to every benchmark group."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

from bench._fixtures import FixtureSet
from bench._harness import Report


@dataclass
class Ctx:
    report: Report
    workdir: str                     # scratch: fixtures, repos, reconstructions
    outdir: str                      # results.json and friends
    archs: List[str]
    scales: List[str]
    fixtures: Dict[Tuple[str, str], FixtureSet] = field(default_factory=dict)
    baseline: Dict[str, int] = field(default_factory=dict)
    quick: bool = False
    python: str = ""
    #: Set by the mount group once a reference .syndiff + base pair exists, so the
    #: consistency check (checkout bytes == mount bytes) can be made against the
    #: same commit the storage group produced rather than a second, unrelated one.
    shared: Dict[str, Any] = field(default_factory=dict)

    def fx(self, arch: str, scale: str) -> FixtureSet:
        return self.fixtures[(arch, scale)]

    def scratch(self, *parts: str) -> str:
        p = os.path.join(self.workdir, *parts)
        os.makedirs(os.path.dirname(p) or p, exist_ok=True)
        return p

    def smallest(self, arch: str) -> FixtureSet:
        """The cheapest fixture of this architecture, for correctness-only checks."""
        for s in self.scales:
            if (arch, s) in self.fixtures:
                return self.fixtures[(arch, s)]
        raise KeyError(arch)

    def largest(self, arch: str) -> FixtureSet:
        for s in reversed(self.scales):
            if (arch, s) in self.fixtures:
                return self.fixtures[(arch, s)]
        raise KeyError(arch)
