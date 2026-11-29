"""dumpbin /exports output -> .def (for an import lib from a DLL that ships without one)."""
import re, sys
names = []
seen = False
for line in open(sys.argv[1], encoding="utf-8", errors="replace"):
    if re.match(r"\s*ordinal\s+hint\s+RVA\s+name", line):
        seen = True; continue
    if seen:
        m = re.match(r"\s*\d+\s+[0-9A-Fa-f]+\s+[0-9A-Fa-f]+\s+(\S+)", line)
        if m: names.append(m.group(1))
        elif line.strip().startswith("Summary"): break
print(f"LIBRARY {sys.argv[2]}.dll\nEXPORTS")
for n in names: print("    " + n)
