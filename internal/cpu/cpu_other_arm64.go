//go:build arm64 && !darwin && !purego

package cpu

import xcpu "golang.org/x/sys/cpu"

func init() {
	ARM64.HasDotProd = xcpu.ARM64.HasASIMDDP
	ARM64.HasI8MM = xcpu.ARM64.HasI8MM
}
