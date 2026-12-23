"""Builds launcher/engine/GameCore.txt and Display.txt, changes the launcher makes to the running game in memory.

  python tools/build_engine_patches.py [--check]

Needs the LLVM tools that come with Visual Studio, and the game. Each tools/engine/*/*.s has one line that says where
the code is entered, and the code itself, or only bytes to replace. Numbers in braces are addresses in the original program,
DATA is the address of 400000h bytes of memory that the launcher adds (zeros at first); DATA+n works too.

  at <address> <original bytes>      a jump to the new code replaces these whole instructions
  call <address> <function>          this call goes to the new code instead of the function
  also at ..., also call ...         another way into the same file's code, for the lines that follow
  bytes <address> <old> <new>        nothing but other bytes

A file with the line "far" has its code in the launcher's memory, from DATA+C0000h on, as the free room in the program
is small. Each way in takes 6 or 14 bytes of that room. Only call, jmp, jumps with a condition, lea and mov of 8 bytes can
use numbers in braces there. PROGRAM+n is an address in the program too, for movabs.
  farcall <address> <original bytes> these whole instructions (6 bytes or more) become a call to the code, through one
                                     address in the free room; the code finds out where it came from by the return address
"""
import argparse
import glob
import os
import re
import struct
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LLVM = "C:/Program Files/Microsoft Visual Studio/2022/Community/VC/Tools/Llvm/x64/bin/"
GAME = "C:/Program Files (x86)/Steam/steamapps/common/Sid Meier's Civilization VI"
DATA = 0x5A5A5A5A5A000000  # in the code, the launcher puts the address of the memory it gives to the game here (+ the low 3 bytes)
PROGRAM = 0x5B5B5B5B5B000000  # the same for the start of the program itself
FAR = 0xC0000  # where code of "far" files goes in that memory

# Output, folder of the sources, program, unused zeros at the end of the program's code, what it is
PROGRAMS = (
    ("GameCore.txt", "rules", "DLC/Expansion2/Binaries/Win64/GameCore_XP2_FinalRelease.dll", 0x9B6700, 0x9B7000,
     "GameCore_XP2_FinalRelease.dll, the rules of the game,"),
    ("Display.txt", "display", "Base/Binaries/Win64Steam/CivilizationVI.exe", 0xF960B0, 0xF97000,
     "CivilizationVI.exe (DirectX 11), the display of the game,"),
)


class Program:
    def __init__(self, path):
        self.data = open(path, "rb").read()
        header = struct.unpack_from("<I", self.data, 0x3C)[0]
        self.timestamp = struct.unpack_from("<I", self.data, header + 8)[0]
        count, size = struct.unpack_from("<H", self.data, header + 6)[0], struct.unpack_from("<H", self.data, header + 20)[0]
        self.sections = [struct.unpack_from("<IIII", self.data, header + 24 + size + 40 * i + 8) for i in range(count)]

    def read(self, address, length):
        for virtual_size, start, raw_size, offset in self.sections:
            # In memory a section fills whole pages; what the file does not have is zero there.
            if start <= address < start + (virtual_size + 0xFFF & ~0xFFF):
                return self.data[offset:offset + min(raw_size, virtual_size)][address - start:][:length].ljust(length, b"\0")
        raise ValueError("No such address: %X" % address)


def assemble(text, address):
    text = text.replace("DATA", "0x%X" % DATA).replace("PROGRAM", "0x%X" % PROGRAM)
    text = re.sub(r"\{([0-9A-F]+)\}", lambda m: "(Start+%d)" % (int(m.group(1), 16) - address), text)
    with tempfile.TemporaryDirectory() as folder:
        source, compiled, binary = (os.path.join(folder, n) for n in ("a.s", "a.o", "a.bin"))
        with open(source, "w") as file:
            file.write(".intel_syntax noprefix\n.text\nStart:\n" + text)
        subprocess.run([LLVM + "clang.exe", "--target=x86_64-unknown-linux-gnu", "-c", source, "-o", compiled], check=True)
        left = subprocess.run([LLVM + "llvm-readobj.exe", "-r", compiled], capture_output=True, text=True, check=True).stdout
        if "R_X86" in left:
            raise ValueError("The code has addresses that are not resolved:\n" + left)
        subprocess.run([LLVM + "llvm-objcopy.exe", "-O", "binary", "-j", ".text", compiled, binary], check=True)
        symbols = subprocess.run([LLVM + "llvm-nm.exe", compiled], capture_output=True, text=True, check=True).stdout
        with open(binary, "rb") as file:
            return file.read(), {p[2]: int(p[0], 16) for p in (line.split() for line in symbols.splitlines())}


def far_text(text, path):
    """Code that may be anywhere in memory: addresses in the program are read from a list behind the code."""
    used = {}
    jumps = {}

    def line(row):
        code = row.split("#")[0]
        if "{" not in code:
            return row
        m = re.match(r"^((?:\w+:)?\s*)(call|jmp|j\w+|lea|mov)\s+(.*)$", code)
        address = re.search(r"\{([0-9A-F]+)\}", code)[1]
        used[address] = "Address" + address
        if m and m[3].strip() == "{%s}" % address:
            if m[2] in ("call", "jmp"):
                return "%s%s qword ptr [rip+Address%s]" % (m[1], m[2], address)
            jumps[address] = "Jump" + address
            return "%s%s Jump%s" % (m[1], m[2], address)
        whole = m and re.match(r"(r\w+),\s*\[rip\+\{\w+\}\]\s*$", m[3])
        if not whole or whole[1][-1] in "dwb":
            raise ValueError("%s: far code cannot do this: %s" % (path, row))
        load = "%smov %s,[rip+Address%s]" % (m[1], whole[1], address)
        return load if m[2] == "lea" else load + "\n    mov %s,[%s]" % (whole[1], whole[1])

    rows = [line(row) for row in text.splitlines()]
    rows += ["%s: jmp qword ptr [rip+Address%s]" % (label, address) for address, label in jumps.items()]
    rows += [".balign 8"] + ["%s: .quad 0x%X" % (label, PROGRAM + int(address, 16)) for address, label in used.items()]
    return "\n".join(rows) + "\n"


def build(name, program, room, room_end, about):
    program = Program(os.path.join(GAME, program))
    lines = ["# Changes to %s in memory. Made by" % about,
             "# tools/build_engine_patches.py from tools/engine/%s/*.s, where each one is explained." % name,
             "#   change <address> <old bytes> <new bytes>", "", "timestamp %X" % program.timestamp]
    far = FAR
    for path in sorted(glob.glob(os.path.join(ROOT, "tools/engine", name, "*.s"))):
        text = open(path, encoding="utf-8").read()
        changes = []
        is_far, far_lines = re.search(r"^far$", text, re.M), []
        if is_far and "farcall" in text:
            sites = [(int(a, 16), bytes.fromhex(b)) for a, b in re.findall(r"^farcall ([0-9A-F]+) ([0-9A-F]+)", text, re.M)]
            code_text = re.sub(r"^(far|farcall .*)$", "", text, flags=re.M)
            if "{" in code_text or not sites:
                raise ValueError("%s: far code has no farcall or uses numbers in braces" % path)
            code, _ = assemble(code_text, 0)
            slot = room
            changes.append((slot, bytes(8), struct.pack("<Q", DATA + far)))
            for site, old in sites:
                if len(old) < 6:
                    raise ValueError("%s: farcall %X replaces less than 6 bytes" % (path, site))
                changes.append((site, old, (b"\xFF\x15" + struct.pack("<i", slot - site - 6)).ljust(len(old), b"\x90")))
            room += 8
            if room > room_end or any(program.read(at, len(old)) != old or len(old) != len(new) for at, old, new in changes):
                raise ValueError("%s does not fit this version of the game" % path)
            lines += ["", "# " + os.path.basename(path)]
            lines += ["change %X %s %s" % (at, old.hex().upper(), new.hex().upper()) for at, old, new in changes]
            lines += ["data %X %s" % (far, code.hex().upper())]
            far = (far + len(code) + 15) & ~15
            continue
        for site, old, new in re.findall(r"^bytes ([0-9A-F]+) ([0-9A-F]+) ([0-9A-F]+)$", text, re.M):
            changes.append((int(site, 16), bytes.fromhex(old), bytes.fromhex(new)))
        # A source can have several entries, each with the code that follows it.
        entries = list(re.finditer(r"^(at|call) ([0-9A-F]+) ([0-9A-F]+)$", text, re.M))
        for entry, following in zip(entries, entries[1:] + [None]):
            text_of_entry = text[entry.end():following.start() if following else len(text)]
            # "also" lines: more entries into the same code.
            more = re.findall(r"^also (at|call) ([0-9A-F]+) ([0-9A-F]+)$", text_of_entry, re.M)
            body = re.sub(r"^also \w+ ([0-9A-F]+) [0-9A-F]+$", r"Also\1:", text_of_entry, flags=re.M)
            code, labels = assemble(far_text(body, path) if is_far else body, room)
            if is_far:
                # A jump for each way in, then the addresses they jump to
                far_lines.append("data %X %s" % (far, code.hex().upper()))
                targets = [0] + [labels["Also" + m[1]] for m in more]
                code = b"".join(b"\xFF\x25" + struct.pack("<i", 6 * (len(targets) - i - 1) + 8 * i) for i in range(len(targets)))
                code += b"".join(struct.pack("<Q", DATA + far + t) for t in targets)
                labels = {"Also" + m[1]: 6 * (i + 1) for i, m in enumerate(more)}
                far = (far + len(bytes.fromhex(far_lines[-1].split()[2])) + 15) & ~15
            # The code comes first, so that it is there before anything jumps to it.
            changes.append((room, bytes(len(code)), code))
            for (kind, site, what), offset in [(entry.groups(), 0)] + [(m, labels["Also" + m[1]]) for m in more]:
                site, distance = int(site, 16), room + offset - int(site, 16) - 5
                if kind == "at":
                    old = bytes.fromhex(what)
                    new = (b"\xE9" + struct.pack("<i", distance)).ljust(len(old), b"\x90")
                else:
                    old = b"\xE8" + struct.pack("<i", int(what, 16) - site - 5)
                    new = b"\xE8" + struct.pack("<i", distance)
                changes.append((site, old, new))
            room = (room + len(code) + 7) & ~7
        if room > room_end or any(program.read(at, len(old)) != old or len(old) != len(new) for at, old, new in changes):
            raise ValueError("%s does not fit this version of the game, or there is no room" % path)
        lines += ["", "# " + os.path.basename(path)]
        lines += ["change %X %s %s" % (at, old.hex().upper(), new.hex().upper()) for at, old, new in changes] + far_lines
        print("%-24s %5d bytes of room left" % (os.path.basename(path), room_end - room))
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="only compare with the files in the launcher")
    args = parser.parse_args()
    for output, *rest in PROGRAMS:
        text, path = build(*rest), os.path.join(ROOT, "launcher/engine", output)
        if not args.check:
            with open(path, "w", encoding="utf-8", newline="\n") as file:
                file.write(text)
            print("Wrote %s" % path)
        elif open(path, encoding="utf-8").read() != text:
            sys.exit("%s is NOT up to date" % output)
        else:
            print("%s is up to date" % output)


if __name__ == "__main__":
    main()
