// Package cpu reports the optional arm64 instructions that cmatmul's
// assembly kernels use. Every value is false on other architectures and
// in purego builds, so callers fall back to portable Go.
package cpu

// ARM64 describes optional AArch64 features detected at start-up.
var ARM64 struct {
	// HasDotProd reports SDOT/UDOT (FEAT_DotProd).
	HasDotProd bool
	// HasI8MM reports SMMLA and related int8 matrix instructions (FEAT_I8MM).
	HasI8MM bool
}
