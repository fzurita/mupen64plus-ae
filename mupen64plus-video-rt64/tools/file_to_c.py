#!/usr/bin/env python3
"""Host-runnable replacement for RT64's file_to_c tool for Android cross-compilation."""
import os
import sys


def main() -> int:
    if len(sys.argv) != 5:
        print(f"Usage: {sys.argv[0]} <input> <array_name> <output_c> <output_h>", file=sys.stderr)
        return 1

    input_path, array_name, output_c_path, output_h_path = sys.argv[1:5]
    with open(input_path, "rb") as f:
        data = f.read()

    if not data:
        print(f"Error: input file is empty: {input_path}", file=sys.stderr)
        return 1

    for out_path in (output_c_path, output_h_path):
        parent = os.path.dirname(out_path)
        if parent:
            os.makedirs(parent, exist_ok=True)

    n = len(data)
    lines = [
        "#include <stddef.h>",
        f"extern const char {array_name}[{n}];",
        f"const char {array_name}[{n}] = {{",
    ]
    # Format 16 bytes per line with explicit (char) cast to avoid signed/unsigned char warnings across ARM & x86.
    chunk = 16
    for i in range(0, n, chunk):
        part = ", ".join(f"(char)0x{b:02x}" for b in data[i : i + chunk])
        lines.append(f"    {part},")
    lines.append("};")
    lines.append(f"extern const size_t {array_name}_size;")
    lines.append(f"const size_t {array_name}_size = sizeof({array_name}) / sizeof({array_name}[0]);")
    lines.append("")

    with open(output_c_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))

    header = (
        "#ifdef __cplusplus\n"
        '  extern "C" {\n'
        "#endif\n"
        "#include <stddef.h>\n"
        f"extern const char {array_name}[{n}];\n"
        f"extern const size_t {array_name}_size;\n"
        "#ifdef __cplusplus\n"
        "  }\n"
        "#endif\n"
    )
    with open(output_h_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(header)

    return 0


if __name__ == "__main__":
    sys.exit(main())
