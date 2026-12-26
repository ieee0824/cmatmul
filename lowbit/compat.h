#ifndef CMATMUL_COMPAT_H
#define CMATMUL_COMPAT_H

// Encodings for instructions that the Go assembler accepts only after
// Go 1.25, so the package still assembles with Go 1.22 through 1.25.

// SSHR Vd.16B, Vn.16B, #4 (VSSHR $4, Vn.B16, Vd.B16)
#define SSHR4B(n,d) WORD $(0x4f0c0400 | ((n)<<5) | (d))

#endif
