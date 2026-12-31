# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026 The Blueberry Pie OS Authors
# Usage: icd-imports.py COMMANDS IMPORTS
#   COMMANDS is `otool -l` output and IMPORTS `nm -m -u` output of an installed ICD. Every import must come from a
#   library in LIBRARIES that the ICD loads, or be an optional driver entry point that dyld resolves at load time.

import re
import sys


LIBRARIES = {
    'CoreFoundation': '/System/Library/Frameworks/CoreFoundation.framework/Versions/A/CoreFoundation',
    'IOSurface': '/System/Library/Frameworks/IOSurface.framework/Versions/A/IOSurface',
    'libSystem': '/usr/lib/libSystem.B.dylib',
    'libc++': '/usr/lib/libc++.1.dylib',
    'libwayland-client': '/usr/lib/libwayland-client.0.dylib',
}
ENTRY_POINT = re.compile(r'_(v3dv|ver42|ver71|panvk|panvk_v[0-9]+|vk_common|vk_cmd_enqueue|'
                         r'vk_cmd_enqueue_unless_primary|wsi)_[A-Z][A-Za-z0-9]*')
TURNIP_ENTRY_POINT = re.compile(r'__Z[0-9]+tu_(rmv_)?[A-Z][A-Za-z0-9]*(IL4chip[678]EE\w+|P\w+)')


def check(commands, imports):
    loaded = set(re.findall(r'cmd LC_LOAD_DYLIB\s+cmdsize \d+\s+name (\S+)', commands))
    allowed = {name for name, path in LIBRARIES.items() if path in loaded}
    bad = False
    for path in sorted(loaded.difference(LIBRARIES.values())):
        print('Unexpected ICD library', path)
        bad = True
    for line in imports.splitlines():
        entry = re.fullmatch(r' *\(undefined\) weak external (\S+) \(dynamically looked up\)', line)
        if entry and (ENTRY_POINT.fullmatch(entry[1]) or TURNIP_ENTRY_POINT.fullmatch(entry[1])):
            continue
        match = re.fullmatch(r' *\(undefined\) (?:weak )?external \S+ \(from (\S+)\)', line)
        if not match or match[1] not in allowed:
            print('Unexpected ICD import', line.strip())
            bad = True
    return bool(allowed and imports.strip() and not bad)


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit('Usage: icd-imports.py COMMANDS IMPORTS')
    sys.exit(not check(open(sys.argv[1]).read(), open(sys.argv[2]).read()))
