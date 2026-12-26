package cpu

import (
	"runtime"
	"testing"
)

func TestFeatures(t *testing.T) {
	t.Logf("%s/%s: DotProd=%v I8MM=%v", runtime.GOOS, runtime.GOARCH, ARM64.HasDotProd, ARM64.HasI8MM)
	if runtime.GOARCH != "arm64" && (ARM64.HasDotProd || ARM64.HasI8MM) {
		t.Fatal("arm64 features reported on another architecture")
	}
	if ARM64.HasI8MM && !ARM64.HasDotProd {
		t.Fatal("I8MM without DotProd")
	}
}
