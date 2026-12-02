#!/usr/bin/env python3
"""Playable CLI & Graph Validator for 'The Glass Loom' (authored by Dory 1.0-4B on AMD XDNA2 NPU via Goose)."""
from __future__ import annotations

import argparse
import json
import sys
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple


def load_storyworld(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def check_ending_unlock(ending: Dict[str, Any], trust: int, inventory: Set[str]) -> bool:
    req = ending.get("requires")
    if not req:
        return True
    if trust < int(req.get("min_trust", -999)):
        return False
    req_item = req.get("item")
    if req_item and req_item not in inventory:
        return False
    return True


def validate_storyworld(sw: Dict[str, Any]) -> Dict[str, Any]:
    enc_map = {e["id"]: e for e in sw["encounters"]}
    end_map = {e["id"]: e for e in sw["endings"]}
    loc_map = {l["id"]: l for l in sw["locations"]}
    item_map = {i["id"]: i for i in sw["items"]}

    errors: List[str] = []
    start = sw.get("start_encounter")
    if start not in enc_map:
        errors.append(f"start_encounter {start!r} not in encounters")

    for e in sw["encounters"]:
        if e["location"] not in loc_map:
            errors.append(f"encounter {e['id']} references unknown location {e['location']!r}")
        for idx, ch in enumerate(e["choices"]):
            nxt = ch.get("next")
            if nxt not in enc_map and nxt not in end_map:
                errors.append(f"encounter {e['id']} choice[{idx}] -> unknown next {nxt!r}")
            add_item = ch.get("add_item")
            if add_item and add_item not in item_map:
                errors.append(f"encounter {e['id']} choice[{idx}] -> unknown item {add_item!r}")

    # BFS over (node_id, trust_clamped, frozenset(inventory)) to find all reachable encounters & endings
    init_trust = 0
    visited_enc: Set[str] = set()
    reachable_endings: Dict[str, List[str]] = {}
    q: deque[Tuple[str, int, int, frozenset[str], List[str]]] = deque([(start, init_trust, 0, frozenset(), [])])
    seen_states: Set[Tuple[str, int, frozenset[str]]] = set()

    while q:
        node, trust, susp, inv, path = q.popleft()
        state = (node, trust, inv)
        if state in seen_states or len(path) > 16:
            continue
        seen_states.add(state)

        if node in end_map:
            end_obj = end_map[node]
            if check_ending_unlock(end_obj, trust, set(inv)):
                reachable_endings.setdefault(node, path)
            else:
                # Fallback ending if hidden ending condition not met
                fb = end_obj.get("fallback", "ending_2")
                if fb in end_map:
                    reachable_endings.setdefault(fb, path)
            continue

        visited_enc.add(node)
        enc = enc_map[node]
        for ch in enc["choices"]:
            d = ch.get("deltas") or {}
            nt = trust + int(d.get("trust", 0))
            ns = susp + int(d.get("suspicion", 0))
            ninv = set(inv)
            if ch.get("add_item"):
                ninv.add(ch["add_item"])
            q.append((ch["next"], nt, ns, frozenset(ninv), path + [f"{node}:{ch['label']}"]))

    unreachable_enc = sorted(set(enc_map.keys()) - visited_enc)
    unreachable_end = sorted(set(end_map.keys()) - set(reachable_endings.keys()))
    if unreachable_enc:
        errors.append(f"unreachable encounters: {unreachable_enc}")
    if unreachable_end:
        errors.append(f"unreachable endings: {unreachable_end}")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "counts": {
            "characters": len(sw["characters"]),
            "locations": len(sw["locations"]),
            "items": len(sw["items"]),
            "norms": len(sw["norms"]),
            "encounters": len(sw["encounters"]),
            "endings": len(sw["endings"]),
        },
        "reachable_encounters": sorted(visited_enc),
        "reachable_endings": reachable_endings,
    }


def play_interactive(sw: Dict[str, Any]) -> None:
    enc_map = {e["id"]: e for e in sw["encounters"]}
    end_map = {e["id"]: e for e in sw["endings"]}
    loc_map = {l["id"]: l for l in sw["locations"]}
    item_map = {i["id"]: i for i in sw["items"]}

    trust, suspicion = 0, 0
    inventory: Set[str] = set()
    node = sw["start_encounter"]

    print(f"\n=== {sw['title']} ===")
    print(sw["premise"])
    print("\nSocial Norms:")
    for n in sw["norms"]:
        print(f"  - {n['rule']} (penalty: {n['penalty']})")

    while node in enc_map:
        enc = enc_map[node]
        loc = loc_map[enc["location"]]
        inv_names = [item_map[i]["name"] for i in sorted(inventory)]
        print(f"\n[{loc['name']}] ({loc['atmosphere']})")
        print(f"Status: trust={trust}, suspicion={suspicion}, inventory={inv_names or 'empty'}")
        print(f"\n{enc['text']}\n")
        for idx, ch in enumerate(enc["choices"], 1):
            print(f"  {idx}. {ch['label']}")
        while True:
            raw = input("\nChoose (number or q): ").strip().lower()
            if raw == "q":
                return
            if raw.isdigit() and 1 <= int(raw) <= len(enc["choices"]):
                ch = enc["choices"][int(raw) - 1]
                break
            print("Invalid choice.")
        d = ch.get("deltas") or {}
        trust += int(d.get("trust", 0))
        suspicion += int(d.get("suspicion", 0))
        if ch.get("add_item"):
            inventory.add(ch["add_item"])
            print(f"  -> Acquired item: {item_map[ch['add_item']]['name']}")
        node = ch["next"]

    end_obj = end_map[node]
    if not check_ending_unlock(end_obj, trust, inventory):
        fb = end_obj.get("fallback", "ending_2")
        print(f"\n[Locked ending {end_obj['id']!r} requires {end_obj.get('requires')}; routing to fallback {fb!r}]")
        end_obj = end_map[fb]

    print(f"\n=== ENDING: {end_obj['title']} ({end_obj['id']}) ===")
    print(end_obj["text"])
    print(f"Final stats: trust={trust}, suspicion={suspicion}, items={sorted(inventory)}\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Play or validate The Glass Loom storyworld")
    ap.add_argument("storyworld", nargs="?", type=Path, default=Path(__file__).with_name("storyworld.json"))
    ap.add_argument("--validate", action="store_true", help="Validate graph & print reachable ending paths")
    args = ap.parse_args()

    sw = load_storyworld(args.storyworld)
    if args.validate:
        report = validate_storyworld(sw)
        print(json.dumps(report, indent=2))
        sys.exit(0 if report["valid"] else 1)
    play_interactive(sw)


if __name__ == "__main__":
    main()
