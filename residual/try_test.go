package residual

import (
	"math"
	"math/rand/v2"
	"testing"
)

func TestDenseProbe(t *testing.T) {
	for _, shape := range [][2]int{{9, 9}, {9, 100}, {111, 9}, {10, 21}, {113, 91}} {
		h, w := shape[0], shape[1]
		x := make([]float32, h*w)
		for i := range x {
			x[i] = float32(i)
		}
		if !denseSample(x, h, w, true) || !denseSample(x, h, w, false) {
			t.Fatal(shape)
		}
		clear(x)
		if denseSample(x, h, w, true) || denseSample(x, h, w, false) {
			t.Fatal(shape)
		}
	}
	a := make([]float32, 64*64)
	for i := range a {
		a[i] = float32(i + 1)
	}
	if _, ok := tryPaths(a, a, 64, 64, 64, pathBudget{}); ok {
		t.Fatal("dense control")
	}
	if p, ok := tryPaths(a, a, 64, 64, 64, pathBudget{8192, 64 * 64 * 64}); !ok || p.Stats().LeftNNZ != 4096 {
		t.Fatal("explicit budget")
	}
}

func TestTry(t *testing.T) {
	rng := rand.New(rand.NewPCG(8, 39))
	for _, w := range []int{1, 2, 7, 31, 32, 33, 34, 63, 64, 65, 96, 129, 384} {
		const m = 8
		k, n := w, w
		a, b := make([]float32, m*k), make([]float32, k*n)
		for _, v := range [][]float32{a, b} {
			for i := range v {
				v[i] = float32(rng.IntN(4))
			}
		}
		p, ok := tryPaths(a, b, m, k, n, pathBudget{math.MaxInt64, math.MaxInt64})
		if !ok || p.RetainedBytes() < p.Stats().LeftBytes+p.Stats().RightBytes {
			t.Fatal(w)
		}
		q := must(t, a, b, m, k, n, planOptions{})
		if p.Stats() != q.Stats() {
			t.Fatal(w, p.Stats(), q.Stats())
		}
		checkPlan(t, p, a, b, true)
		if w > 2 {
			s := p.Stats()
			if _, ok := tryPaths(a, b, m, k, n, pathBudget{int64(s.LeftNNZ + s.RightNNZ - 1), math.MaxInt64}); ok {
				t.Fatal("value budget")
			}
			if _, ok := tryPaths(a, b, m, k, n, pathBudget{math.MaxInt64, s.Products - 1}); ok {
				t.Fatal("work budget")
			}
		}
	}
}

func TestTryLimitsAndInvalid(t *testing.T) {
	const m, k, n = 4, 128, 128
	a, b := make([]float32, m*k), make([]float32, k*n)
	for i := range a {
		a[i] = 1
	}
	for i := range b {
		b[i] = 1
	}
	p, ok := tryPaths(a, b, m, k, n, pathBudget{})
	if !ok {
		t.Fatal("missed constant paths")
	}
	checkPlan(t, p, a, b, true)
	for _, x := range [][]float32{a, b} {
		for _, j := range []int{0, 1, 32, 33, 64, 126, 127, 128, 129, len(x) - 1} {
			for _, v := range []float32{math.Float32frombits(1 << 31), float32(math.NaN()), float32(math.Inf(1)), 0x1p-30} {
				x[j] = v
				if _, ok := tryPaths(a, b, m, k, n, pathBudget{}); ok {
					t.Fatal("invalid path admitted", j, v)
				}
				x[j] = 1
			}
		}
	}
	for j := range a {
		a[j] = 0
	}
	for j := range b {
		b[j] = 0
	}
	b[64] = math.Float32frombits(1 << 31)
	if _, ok := tryPaths(a, b, m, k, n, pathBudget{}); ok {
		t.Fatal("hidden negative zero")
	}
	for _, f := range []func(){func() { tryPaths(nil, b, m, k, n, pathBudget{}) }, func() { tryPaths(a, b, m, k, n, pathBudget{-1, 1}) }} {
		func() {
			defer func() {
				if recover() == nil {
					t.Error("missing panic")
				}
			}()
			f()
		}()
	}
}
