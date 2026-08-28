import time
from dataclasses import dataclass, field
from typing import List, Dict, Optional

@dataclass
class TreeEntry:
    hash: str
    blob_type: str = "full"
    base_commit: Optional[str] = None

@dataclass
class Tree:
    entries: Dict[str, TreeEntry]

@dataclass
class Commit:
    """A snapshot in time, pointing to a Tree and parent Commits."""
    tree_hash: str
    parents: List[str]
    message: str
    timestamp: float = field(default_factory=time.time)
