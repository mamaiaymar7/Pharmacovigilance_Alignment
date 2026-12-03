from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class Concept:
    id: str
    label: str
    synonyms: list[str] = field(default_factory=list)
    parents: list[str] = field(default_factory=list)
    kind: str = "PT"  # PT, LLT, HLT, SOC (MedDRA) / finding, disorder (SNOMED CT)


class Terminology:
    def __init__(self, name: str, concepts: dict[str, Concept] | None = None):
        self.name = name
        self.concepts: dict[str, Concept] = concepts or {}

    def add(self, c: Concept) -> None:
        self.concepts[c.id] = c

    def names(self, cid: str) -> list[str]:
        c = self.concepts[cid]
        return [c.label] + list(c.synonyms)

    def ids(self, kinds: set[str] | None = None) -> list[str]:
        return [i for i, c in self.concepts.items() if kinds is None or c.kind in kinds]

    def ancestors(self, cid: str, depth: int = 2) -> list[str]:
        seen, frontier, out = {cid}, [cid], []
        for _ in range(depth):
            nxt = []
            for x in frontier:
                for p in self.concepts[x].parents:
                    if p in self.concepts and p not in seen:
                        seen.add(p)
                        out.append(p)
                        nxt.append(p)
            frontier = nxt
        return out

    def __len__(self) -> int:
        return len(self.concepts)
