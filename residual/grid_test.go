package residual

import (
	"math"

	"testing"
)

func TestGrid(t *testing.T) {
	for _, v := range []struct {
		a, b float32
		ok   bool
	}{
		{1, 0, true}, {1.5, 0.25, true}, {math.MaxFloat32, 1, true},
		{math.MaxFloat32, 2, false}, {math.SmallestNonzeroFloat32, 0.5, false},
		{math.SmallestNonzeroFloat32, 1, true}, {1 + 0x1p-23, 1 + 0x1p-23, false},
		{0x1p-100, 0x1p-49, true}, {0x1p-100, 0x1p-50, false},
	} {
		g := must(t, []float32{v.a}, []float32{v.b}, 1, 1, 1, planOptions{}).productGrid()
		if g.Exact() != v.ok {
			t.Fatalf("%g * %g grid %+v", v.a, v.b, g)
		}
	}
	p := must(t, []float32{8388609, 8388610}, []float32{1.5}, 2, 1, 1, planOptions{})
	if p.productGrid().Exact() {
		t.Fatal("certified the rounding counterexample")
	}
	p = must(t, []float32{1, 0x1p-100, 0x1p-120}, []float32{1, 0x1p100, 0}, 1, 3, 1, planOptions{})
	if g := p.productGrid(); g != (grid{0, 2}) {
		t.Fatal("should exploit distinct scales on different axes", g)
	}
	var g grid
	g.term(1)
	g.term(0x1p-25)
	if g.Exact() || g.Units != over {
		t.Fatal(g)
	}
	var u grid
	u.add(1, 5)
	u.add((1<<24)-1, 5)
	if !u.Exact() || u.Units != 1<<24 {
		t.Fatal(u)
	}
}
