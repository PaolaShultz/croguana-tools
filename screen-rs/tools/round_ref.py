"""Python round(c / g, 3) for every 1 <= c <= g <= G_MAX as 'c g repr' lines (rounding parity check, 1 Dec 2026)."""
import sys
for g in range(1, int(sys.argv[1]) + 1):
    for c in range(0, g + 1):
        print(c, g, repr(round(c / g, 3)))
