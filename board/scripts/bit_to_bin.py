"""Convert Vivado .bit to .bin for fpgautil (strip bitfile header)."""
from pathlib import Path
import sys

def bit_to_bin(bit_path: Path, bin_path: Path) -> None:
    data = bit_path.read_bytes()
    # Xilinx .bit: short sync fields then 'a'..'e' length-prefixed sections.
    # Find the raw bitstream after field 'e' (design data).
    i = 0
    # Optional short length-prefixed preamble
    if len(data) < 10:
        raise SystemExit("bitfile too small")
    # Skip initial 2-byte length + payload if present (classic format)
    if data[0] == 0x00 and data[1] == 0x09:
        i = 2 + 9  # often followed by 0x0f 0xf0 ... then more
        # Resync: search for 'a' marker after early header junk
    # Robust approach: find b'e' section used by Xilinx bitfiles
    # Format after preamble: 'a' <u32be len> <name> 'b' ... 'c' ... 'd' ... 'e' <u32be len> <bitstream>
    # Locate the last 'e' length field that yields remaining size match.
    pos = 0
    # Skip first field if 00 09 ...
    if data[0] == 0x00 and data[1] == 0x09:
        pos = 2 + int.from_bytes(data[0:2], "big")
        # Actually length is data[0:2]; payload starts at 2
        pos = 2 + 9
        while pos < len(data) and data[pos] == 0x00:
            pos += 1
    # Walk letter sections
    found = None
    p = pos
    # Some files start directly; scan for pattern: byte 'a' then 4-byte length
    for start in range(0, min(len(data), 1024)):
        if data[start:start+1] != b"a":
            continue
        p = start
        ok = True
        bitstream = None
        for letter in b"abcde":
            if p >= len(data) or data[p] != letter:
                ok = False
                break
            p += 1
            if p + 4 > len(data):
                ok = False
                break
            ln = int.from_bytes(data[p:p+4], "big")
            p += 4
            if p + ln > len(data):
                ok = False
                break
            chunk = data[p:p+ln]
            p += ln
            if letter == ord("e"):
                bitstream = chunk
        if ok and bitstream is not None:
            found = bitstream
            break
    if found is None:
        # Fallback: search sync word 0xAA995566 typical for UltraScale
        sync = bytes([0xAA, 0x99, 0x55, 0x66])
        idx = data.find(sync)
        if idx < 0:
            raise SystemExit("Could not parse .bit header / find sync word")
        found = data[idx:]
    bin_path.write_bytes(found)
    print(f"wrote {bin_path} ({len(found)} bytes) from {bit_path}")

if __name__ == "__main__":
    bit = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else bit.with_suffix(".bin")
    bit_to_bin(bit, out)
