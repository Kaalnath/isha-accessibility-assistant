#!/usr/bin/env python3
"""Static check: syntax + undefined-name scan (stdlib ``symtable``) for the given files. Executes NO project code.

Reports a name that is read inside a function/class/module but is neither local, a parameter, a closure variable, a module
level definition/import, nor a builtin. This is a typo catcher, not a type checker and not a substitute for running the code.
"""
import builtins, symtable, sys
from pathlib import Path

MODULE_DUNDERS = {"__file__", "__name__", "__doc__", "__package__", "__spec__"}

def scan(path: Path) -> list[str]:
    src = path.read_text(encoding="utf-8")
    compile(src, str(path), "exec")          # raises SyntaxError on a syntax problem; writes nothing
    top = symtable.symtable(src, str(path), "exec")
    module_names = {s.get_name() for s in top.get_symbols() if s.is_assigned() or s.is_imported() or s.is_namespace() or s.is_parameter()}
    problems = []
    def walk(tab, where):
        for s in tab.get_symbols():
            n = s.get_name()
            if s.is_referenced() and s.is_global() and not (s.is_assigned() and tab is top):
                if n not in module_names and not hasattr(builtins, n) and n not in MODULE_DUNDERS:
                    problems.append(f"{path.name}:{tab.get_lineno()} {where}: undefined name {n!r}")
        for child in tab.get_children():
            walk(child, f"{where}.{child.get_name()}" if where else child.get_name())
    walk(top, "")
    return problems

if __name__ == "__main__":
    bad = []
    for f in sys.argv[1:]:
        bad += scan(Path(f))
    print("\n".join(bad) if bad else f"OK: {len(sys.argv) - 1} files compile; no undefined names found")
    sys.exit(1 if bad else 0)
