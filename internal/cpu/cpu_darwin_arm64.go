//go:build !purego

package cpu

import "syscall"

// golang.org/x/sys/cpu detects these features on darwin only in releases
// that require a newer Go, so query the kernel directly.
func init() {
	ARM64.HasDotProd = sysctlEnabled("hw.optional.arm.FEAT_DotProd")
	ARM64.HasI8MM = sysctlEnabled("hw.optional.arm.FEAT_I8MM")
}

func sysctlEnabled(name string) bool {
	v, err := syscall.SysctlUint32(name)
	return err == nil && v != 0
}
