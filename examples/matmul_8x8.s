# One 8x8 int8 tile: run with
#   accelsim run examples/matmul_8x8.s --init a.bin@0x0 --init w.bin@0x40 --dump 0x1000:256:c.bin
.equ SPM 0x80000000
load   dst=SPM src0=0x0 rows=8 cols=8
load   dst=SPM+0x40 src0=0x40 rows=8 cols=8
matmul dst=SPM+0x100 src0=SPM src1=SPM+0x40 m=8 k=8 n=8 type=i8
store  dst=0x1000 src0=SPM+0x100 rows=8 cols=32
halt
