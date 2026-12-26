package residual

import (
	"math/rand/v2"
	"slices"
	"testing"
)

func TestMergeTie(t *testing.T) {
	// The two updates cancel before the prefix is advanced. Advancing
	// once per update would change 1.5 to 2 due to rounding.
	p := must(t, []float32{1.5, 1}, []float32{1, 8388609, 0, -12582912}, 1, 2, 2, planOptions{})
	if p.ScratchWords() != 0 || p.runWords() == 0 || p.productGrid().Exact() {
		t.Fatal("unusual test case was simplified")
	}
	d := make([]float32, 2)
	p.Mul(d, nil)
	if d[0] != 1.5 || d[1] != 1.5 {
		t.Fatal("shared column added twice to prefix", d)
	}
}

func TestMergedRows(t *testing.T) {
	rng := rand.New(rand.NewPCG(133, 720))
	for _, n := range []int{2, 7, 32, 63, 64, 65, 257} {
		for _, k := range []int{1, 2, 3, 11} {
			const m = 47
			a, b := make([]float32, m*k), make([]float32, k*n)
			for i := range m {
				for h := range rng.IntN(min(k, 2) + 1) {
					a[i*k+h] = 1 + rng.Float32()
				}
			}
			for h := range k {
				for j := range n {
					if j == 0 || rng.IntN(3) == 0 {
						b[h*n+j] = 1 + rng.Float32()
					} else {
						b[h*n+j] = b[h*n+j-1]
					}
				}
			}
			for _, span := range []int{0, 1, 4, 64} {
				p := must(t, a, b, m, k, n, planOptions{ColSpan: span})
				x, y := make([]float32, m*n), make([]float32, m*n)
				p.mulRuns(x, make([]uint64, p.runWords()))
				p.Mul(y, make([]uint64, p.ScratchWords()))
				if !slices.Equal(x, y) {
					t.Fatalf("merge differs with k=%d n=%d span=%d", k, n, span)
				}
			}
		}
	}
}

func TestMergeScratch(t *testing.T) {
	p := must(t, []float32{1, 2, 3}, []float32{4, 0, 1, 0, 0, 3}, 1, 3, 2, planOptions{})
	if p.ScratchWords() != 1 {
		t.Fatal("wide row requires bitmap")
	}
	if err := p.Mul(make([]float32, 2), nil); err != ErrShape {
		t.Error("short scratch accepted", err)
	}
	if err := p.Mul(make([]float32, 3), make([]uint64, 1)); err != ErrShape {
		t.Error("wrong output length accepted", err)
	}
	if err := p.Mul(make([]float32, 2), make([]uint64, 1)); err != nil {
		t.Error(err)
	}
}
