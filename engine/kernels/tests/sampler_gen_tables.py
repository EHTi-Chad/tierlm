"""The 2^(i/32) table of sampler.cuh's smp_expf: each entry the correctly rounded double 2^(i/32), minus i << 47 in its
bits (adding k << 47 later scales by 2^(k/32)). Prints the entries; they must equal smp_exp2_tab.
usage: python3 -I sampler_gen_tables.py"""
from decimal import Decimal, getcontext
import struct
getcontext().prec = 60
ln2 = Decimal(2).ln()
for i in range(32):
    d = float((ln2 * i / 32).exp())          # Decimal -> float rounds to nearest
    u = (struct.unpack('<Q', struct.pack('<d', d))[0] - (i << 47)) % (1 << 64)
    print("%2d 0x%016xull" % (i, u))
