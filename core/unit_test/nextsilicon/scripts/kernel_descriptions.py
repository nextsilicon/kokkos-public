#!/usr/bin/env python3
"""Human-readable descriptions of a run's projected kernels, for slots.json.

Reads "<key>\t<debug name>" lines on stdin, one per slot, where <key> is the
slot's _slot_keys_mangled key ("<mangled>|<rank>", several joined by " + ")
and <debug name> its first mill's name, and prints "<key>\t<description>" in
the same order.

A description names the kernel kind (ParallelFor/Reduce/Scan), MDRange or
Team, a policy work tag, then a lambda's file:line or the functor with its
template arguments. Kernels of the run that would share a description get
what tells them apart appended in brackets: the parts of their demangled
names (c++filt) in which they differ, e.g. a lambda's enclosing function's
template arguments, and, if that's still not enough, their mill's rank.
"""

import difflib
import os
import re
import shutil
import subprocess
import sys

DELIMITERS = re.compile(r"([<>(){},])")


def split_template(s):
    """(head, inner) of s's first <...>, or None."""
    i = s.find("<")
    if i < 0:
        return None
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "<":
            depth += 1
        elif s[j] == ">":
            depth -= 1
            if depth == 0:
                return s[:i], s[i + 1:j]
    return s[:i], s[i + 1:]


def split_args(s):
    """s's top-level comma-separated arguments."""
    args, depth, cur = [], 0, ""
    for ch in s:
        if ch in "<(":
            depth += 1
        elif ch in ">)":
            depth -= 1
        if ch == "," and depth == 0:
            args.append(cur.strip())
            cur = ""
        else:
            cur += ch
    args.append(cur.strip())
    return args


# Template arguments that say nothing about the kernel: the execution space,
# a Device, default memory traits, void
NOISE_ARG = re.compile(r"^(Kokkos::(Experimental::)?NextSilicon|Kokkos::Device<.*>|Kokkos::MemoryTraits<0U?>|void)$")


def short(s):
    """s with Kokkos's Impl/Experimental namespaces and, at any depth,
    noise template arguments left out."""
    parts = split_template(s)
    if parts:
        head, inner = parts
        rest = s[len(head) + len(inner) + 2:]
        args = [short(a) for a in split_args(inner) if not NOISE_ARG.match(a)]
        s = head + (f"<{', '.join(args)}>" if args else "") + rest
    s = re.sub(r"Kokkos::(?:Experimental::|Impl::)+", "Kokkos::", s)
    return s.replace("std::__1::", "std::")


def lambda_at(s):
    m = re.fullmatch(r"\(lambda at (.*?):(\d+):\d+\)", s)
    return f"{m.group(1).rsplit('/', 1)[-1]}:{m.group(2)}" if m else None


DROPPED_ARGS = re.compile(r"^(Kokkos::RangePolicy<.*)$")
# Execution policy traits; any other policy argument is a work tag
POLICY_TRAITS = re.compile(r"^(Kokkos::(Experimental::)?NextSilicon|Kokkos::(IndexType|Schedule|LaunchBounds|Experimental::StaticBatchSize|Experimental::WorkItemProperty::\w+)\b.*|void|int|long|unsigned.*)$")


def user_functor(f, tags):
    """The functor the user wrote, f with the backend's wrappers around it
    (reducer, MDRange, team) taken off; their kinds go to tags."""
    while True:
        if lambda_at(f) or re.search(r"::\{lambda\(", f.split("<", 1)[0] + f.rsplit(">", 1)[-1]):
            return f
        parts = split_template(f)
        if not parts:
            return f
        head, inner = parts
        name = head.rsplit("::", 1)[-1]
        args = split_args(inner)
        if name in ("CombinedFunctorReducer", "FunctorAdapter"):
            f = args[0]
        elif name == "NextSiliconParallelMDRangePolicyFunctor":
            tags.append("MDRange")
            f = args[2]
        elif re.fullmatch(r"NextSiliconParallel(For|Reduce|Scan)TeamPolicyFunctor", name):
            tags.append("Team")
            f = next((a for a in args if "FunctorAdapter" in a or "lambda" in a), args[-1])
        else:
            return f


def enclosing_function(demangled):
    """The function a lambda kernel is written in, from the kernel's
    demangled name ("f<A, B>(int)::{lambda(int)#1}" gives "f<A, B>"), or ""."""
    parts = split_template(demangled)
    if not parts:
        return ""
    f = user_functor(split_args(parts[1])[0], [])
    i = f.find("::{lambda(")
    if i < 0:
        return ""
    f = f[:i]
    # Drop the function's parameter list and qualifiers, e.g. "(int) const"
    depth, j = 0, len(f)
    for k in range(len(f) - 1, -1, -1):
        if f[k] == ")":
            depth += 1
        elif f[k] == "(":
            depth -= 1
            if depth == 0:
                j = k
                break
    f = f[:j] if j < len(f) else f
    # Just "<class>::<function>": the namespaces before them make it long
    depth, names, cur = 0, [], ""
    k = 0
    while k < len(f):
        if f[k] == "<":
            depth += 1
        elif f[k] == ">":
            depth -= 1
        if depth == 0 and f.startswith("::", k):
            names.append(cur)
            cur = ""
            k += 2
            continue
        cur += f[k]
        k += 1
    names.append(cur)
    return "::".join(names[-2:])


def describe_functor(f, tags, demangled=""):
    f = user_functor(f, tags)
    at = lambda_at(f)
    if at:
        # A lambda in a template gets that template's instance, as the
        # same line makes one kernel per instance
        where = enclosing_function(demangled) if demangled else ""
        return f"lambda at {at}" + (f" in {short(where)}" if "<" in where else "")
    parts = split_template(f)
    if not parts:
        return short(f)
    head, inner = parts
    kept = [short(a) for a in split_args(inner) if not DROPPED_ARGS.match(a) and not NOISE_ARG.match(a)]
    return short(head) + (f"<{', '.join(kept)}>" if kept else "")


def describe(name, demangled=""):
    """The base description of a kernel from its first mill's debug name
    (and its demangled name, for a lambda's enclosing function)."""
    n = re.sub(r"(:\d+:\d+|\.schedule_region\.\d+)$", "", name)
    while n.startswith("Kokkos::Impl::"):
        n = n[len("Kokkos::Impl::"):]
    kinds = {"ParallelFor": "ParallelFor", "NextSiliconParallelReduceImpl": "ParallelReduce",
             "ParallelScanNextSilicon": "ParallelScan"}
    kind = next((v for k, v in kinds.items() if n.startswith(k + "<")), None)
    if not kind:
        return n.rsplit("/", 1)[-1]
    head, inner = split_template(n)
    args = split_args(inner)
    tags = []
    what = describe_functor(args[0], tags, demangled)
    # A work tag in the policy, e.g. RangePolicy<NextSilicon, TestRealErfcxTag>
    if len(args) > 1 and args[1].startswith("Kokkos::RangePolicy<"):
        for a in split_args(split_template(args[1])[1]):
            if not POLICY_TRAITS.match(a):
                tags.append(a.rsplit("::", 1)[-1])
    return " ".join([kind] + tags + [what])


KOKKOS_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../.."))
ENUM_DIRS = ["core/src", "core/unit_test", "containers/src", "algorithms/src"]


def enum_members():
    """{enum name: [member names]} of the enums in the Kokkos sources whose
    values are just their positions (no "= N", no #if inside), and whose
    name isn't defined twice differently."""
    enums = {}
    pattern = re.compile(r"\benum\s+(?:class\s+|struct\s+)?(\w+)\s*(?::\s*[\w:\s]+)?\{([^{}]*)\}")
    for d in ENUM_DIRS:
        for root, _, files in os.walk(os.path.join(KOKKOS_ROOT, d)):
            for f in files:
                if not f.endswith((".hpp", ".cpp", ".h")):
                    continue
                try:
                    text = open(os.path.join(root, f), errors="replace").read()
                except OSError:
                    continue
                for m in pattern.finditer(text):
                    body = re.sub(r"//[^\n]*|/\*.*?\*/", "", m.group(2), flags=re.S)
                    if "=" in body or "#" in body:
                        continue
                    members = [x.strip() for x in body.split(",") if x.strip()]
                    if not members or not all(re.fullmatch(r"\w+", x) for x in members):
                        continue
                    name = m.group(1)
                    if name in enums and enums[name] != members:
                        enums[name] = None
                    else:
                        enums[name] = members
    return {k: v for k, v in enums.items() if v}


def name_enum_values(name, enums):
    """name with "(Kokkos::Iterate)1" written as "Kokkos::Iterate::Left"."""
    def by_name(m):
        members = enums.get(m.group(2))
        n = int(m.group(3))
        return f"{m.group(1)}{m.group(2)}::{members[n]}" if members and n < len(members) else m.group(0)
    return re.sub(r"\(((?:[\w]+::)*)(\w+)\)(\d+)", lambda m: by_name(m).lstrip("("), name)


def demangle(keys):
    """The demangled name of each key's first kernel, or "" if c++filt is missing."""
    mangled = ["_" + k.split(" + ")[0].rsplit("|", 1)[0] for k in keys]
    tool = shutil.which("c++filt") or shutil.which("llvm-cxxfilt")
    if not tool or not mangled:
        if mangled:
            print("kernel_descriptions.py: no c++filt (binutils), so kernels of a run that read the same"
                  " are told apart by their debug names only", file=sys.stderr)
        return [""] * len(keys)
    out = subprocess.run([tool], input="\n".join(mangled) + "\n", capture_output=True, text=True).stdout
    names = out.split("\n")[:len(keys)]
    return [n if n != m else "" for n, m in zip(names, mangled)]


def atoms(name):
    """name's tokens: delimiters and the stripped text between them."""
    return [t.strip() for t in DELIMITERS.split(name) if t.strip()]


ENUM_VALUES = set()


def short_atom(a):
    a = re.sub(r"\(anonymous namespace\)::", "", a)
    if "<" in a:
        return a
    parts = a.split("::")
    # An enum value keeps its enum's name, e.g. "Iterate::Left"
    if len(parts) >= 2 and "::".join(parts[-2:]) in ENUM_VALUES:
        return "::".join(parts[-2:])
    return parts[-1]


NOISE = {"void", "(anonymous namespace)", "anonymous namespace"}


def differences(names, bases, terse=True):
    """For each name of a group, the atoms that tell it apart from the
    others: what it has in place of another name's atom at the same spot
    (e.g. LayoutLeft for LayoutRight), and atoms the other name lacks
    altogether. With terse, atoms its base description already says, and
    void or "(anonymous namespace)", are left out."""
    tokens = [atoms(n) for n in names]
    diff_positions = [set() for _ in names]
    for i, ti in enumerate(tokens):
        for j, tj in enumerate(tokens):
            if i == j:
                continue
            others = set(tj)
            for op, a1, a2, b1, b2 in difflib.SequenceMatcher(None, ti, tj, autojunk=False).get_opcodes():
                if op == "replace" and a2 - a1 == b2 - b1:
                    diff_positions[i].update(range(a1, a2))
                elif op != "equal":
                    diff_positions[i].update(p for p in range(a1, a2) if ti[p] not in others)
    result = []
    for ti, positions, base in zip(tokens, diff_positions, bases):
        parts = []
        for p in sorted(positions):
            t = ti[p]
            if DELIMITERS.fullmatch(t) or (terse and t in NOISE):
                continue
            # A bare number (an enum value, an integral constant) says more
            # with the name before it, e.g. "Iterate 2"
            if re.fullmatch(r"\d+[A-Za-z]*", t) and p >= 2 and not DELIMITERS.fullmatch(ti[p - 2]):
                t = f"{short_atom(ti[p - 2])} {t}"
            t = short_atom(t)
            if not t or t in parts or (terse and (t in NOISE or re.search(r"(^|[^\w])" + re.escape(t) + r"($|[^\w])", base))):
                continue
            parts.append(t)
        # "Iterate" alone says nothing next to "Iterate 2"
        parts = [x for x in parts if not any(y.startswith(x + " ") for y in parts)]
        result.append(parts)
    return result


def bracket_groups(name):
    """The "<head><...>" and "<head>(...)" parts of name, innermost first."""
    groups, stack = [], []
    for i, ch in enumerate(name):
        if ch in "<(":
            start = i
            while start > 0 and (name[start - 1].isalnum() or name[start - 1] in "_:"):
                start -= 1
            stack.append(start)
        elif ch in ">)" and stack:
            groups.append(name[stack.pop():i + 1])
    return groups


def differing_group(names):
    """For each name, its shortest bracketed part (e.g. "compute<int, int>")
    that no other name of the group has, or ""."""
    sets = [set(bracket_groups(n)) for n in names]
    result = []
    for i, groups in enumerate(sets):
        others = set().union(*(sets[:i] + sets[i + 1:]))
        unique = sorted((g for g in groups if g not in others), key=len)
        result.append(short(re.sub(r"\(anonymous namespace\)::", "", unique[0])).lstrip(":") if unique else "")
    return result


def main():
    rows = [line.rstrip("\n").split("\t", 1) for line in sys.stdin if line.strip()]
    keys = [r[0] for r in rows]
    demangled = None
    enums = None
    descs = []
    # (demangled names are made, and their enum values named, on demand)
    for i, r in enumerate(rows):
        name = r[1] if len(r) > 1 else r[0]
        # A mill named after its mangled function (e.g. a ".schedule_region.N"
        # one): describe the demangled name instead
        if re.search(r"(^|::)M[0-9a-f]{32}__", name):
            if demangled is None:
                demangled = demangle(keys)
            name = demangled[i] or name
        # A lambda's enclosing function only shows in the demangled name
        if "(lambda at " in name and demangled is None:
            demangled = demangle(keys)
        # with enum values by name, e.g. Iterate::Left for (Kokkos::Iterate)1
        if demangled and enums is None and any(re.search(r"\((\w+::)*\w+\)\d", d) for d in demangled):
            enums = enum_members()
            ENUM_VALUES.update(f"{e}::{v}" for e, vs in enums.items() for v in vs)
            demangled = [name_enum_values(d, enums) for d in demangled]
        descs.append(describe(name, demangled[i] if demangled else ""))
    groups = {}
    for i, d in enumerate(descs):
        groups.setdefault(d, []).append(i)
    for members in groups.values():
        if len(members) < 2:
            continue
        if demangled is None:
            demangled = demangle(keys)
        if enums is None:
            enums = enum_members()
            ENUM_VALUES.update(f"{e}::{v}" for e, vs in enums.items() for v in vs)
            demangled = [name_enum_values(d, enums) for d in demangled]
        names = [name_enum_values(demangled[i] or rows[i][-1], enums) for i in members]
        bases = [descs[i] for i in members]
        terse = differences(names, bases)
        full = differences(names, bases, terse=False)
        # The terse differences, unless leaving something out makes two read
        # the same (e.g. "short" vs. "void" as a scan's value type)
        labels = [", ".join(t) for t in terse]
        for k, parts in enumerate(terse):
            if labels.count(labels[k]) > 1:
                parts = full[k]
            if parts:
                descs[members[k]] += " [" + ", ".join(parts) + "]"
    # Still the same: the smallest part of the names that differs, whole
    # (e.g. "compute<int, int>" vs. "compute<int, int, int>")
    groups = {}
    for i, d in enumerate(descs):
        groups.setdefault(d, []).append(i)
    for members in groups.values():
        if len(members) < 2:
            continue
        for i, part in zip(members, differing_group([name_enum_values(demangled[i] or rows[i][-1], enums or {}) for i in members])):
            if part:
                descs[i] += " [" + part + "]"
    # Still the same (e.g. a scan's two loops): their mills' ranks
    groups = {}
    for i, d in enumerate(descs):
        groups.setdefault(d, []).append(i)
    for members in groups.values():
        ranks = [keys[i].split(" + ")[0].rsplit("|", 1)[-1] for i in members]
        if len(members) > 1 and len(set(ranks)) > 1:
            for i, rank in zip(members, ranks):
                descs[i] += " #" + rank
    for k, d in zip(keys, descs):
        print(f"{k}\t{d}")


if __name__ == "__main__":
    main()
