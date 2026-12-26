package lowbit_test

import (
	"fmt"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/ieee0824/cmatmul/lowbit"
)

// The benchmarks compare with plain Go loops over unpacked int8 values, not
// with BLAS or with the scaled control of fmatrix. The ratios are therefore
// not the ones in README.md. Every packed result is checked against the
// loop before timing starts. Which kernel runs depends on HasDot, HasI8MM
// and the purego build tag; each benchmark logs the first two.

// signed returns n uniform values of the given signed bit width, as in
// fmatrix docs/LOWBIT_RESULTS.md and docs/TILE_RESULTS.md.
func signed(rng *rand.Rand, n, width int) []int8 {
	v, half := make([]int8, n), 1<<(width-1)
	for i := range v {
		v[i] = int8(rng.IntN(2*half) - half)
	}
	return v
}

// denseDot overwrites c (m by n) with a (m by k) times b, given bt, the
// transpose of b (n by k), so that every output is one int32 dot product of
// two contiguous rows. With n=1, bt is the vector itself. The transpose is
// made outside the timed loop, as PackRight is.
func denseDot(c []int32, a, bt []int8, m, k, n int) {
	for i := range m {
		row := a[i*k : (i+1)*k]
		for j := range n {
			col := bt[j*k : (j+1)*k]
			col = col[:len(row)]
			var s int32
			for t, av := range row {
				s += int32(av) * int32(col[t])
			}
			c[i*n+j] = s
		}
	}
}

// transpose returns the n by k transpose of the k by n matrix b.
func transpose(b []int8, k, n int) []int8 {
	t := make([]int8, len(b))
	for r := range k {
		for j := range n {
			t[j*k+r] = b[r*n+j]
		}
	}
	return t
}

func logKernels(b *testing.B) {
	b.Helper()
	b.Logf("HasDot=%v HasI8MM=%v", lowbit.HasDot(), lowbit.HasI8MM())
}

// BenchmarkMulVec measures a packed 4-bit left matrix times a new 8-bit
// vector each iteration, against the int8 matrix-vector loop denseDot.
func BenchmarkMulVec(b *testing.B) {
	logKernels(b)
	for _, s := range [][2]int{{256, 256}, {1024, 1024}, {4096, 4096}} {
		m, k := s[0], s[1]
		rng := rand.New(rand.NewPCG(7, uint64(m)))
		a := signed(rng, m*k, 4)
		xs := make([][]int8, 4)
		for i := range xs {
			xs[i] = signed(rng, k, 8)
		}
		l, err := lowbit.PackLeft(a, m, k, 4)
		if err != nil {
			b.Fatal(err)
		}
		want, c := make([]int32, m), make([]int32, m)
		for _, x := range xs {
			denseDot(want, a, x, m, k, 1)
			if err := l.MulVec(c, x); err != nil {
				b.Fatal(err)
			}
			if !slices.Equal(c, want) {
				b.Fatal("packed product differs from the dense loop")
			}
		}

		b.Run(fmt.Sprintf("%dx%d/int8", m, k), func(b *testing.B) {
			for i := range b.N {
				denseDot(c, a, xs[i%len(xs)], m, k, 1)
			}
		})
		b.Run(fmt.Sprintf("%dx%d/lowbit", m, k), func(b *testing.B) {
			b.ReportMetric(float64(l.Bytes()), "packed-B")
			for i := range b.N {
				if err := l.MulVec(c, xs[i%len(xs)]); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// BenchmarkColumns measures a packed 4-bit 1,024 by 1,024 left matrix
// times an 8-bit right matrix with few columns:
//   - int8: denseDot, with the right matrix transposed beforehand.
//   - dot: Left.Mul with a right matrix packed beforehand.
//   - tile: TileLeft.Mul with a right matrix packed beforehand.
//   - tile-fresh: TileLeft.MulFresh, which packs the right matrix every
//     iteration in a reused workspace.
func BenchmarkColumns(b *testing.B) {
	logKernels(b)
	const m, k = 1024, 1024
	rng := rand.New(rand.NewPCG(8, 9))
	a := signed(rng, m*k, 4)
	l, err := lowbit.PackLeft(a, m, k, 4)
	if err != nil {
		b.Fatal(err)
	}
	tl, err := lowbit.PackTileLeft(a, m, k, 4)
	if err != nil {
		b.Fatal(err)
	}
	for _, n := range []int{2, 8, 32} {
		bm := signed(rng, k*n, 8)
		bt := transpose(bm, k, n)
		r, err := lowbit.PackRight(bm, k, n, 8)
		if err != nil {
			b.Fatal(err)
		}
		tr, err := lowbit.PackTileRight(bm, k, n)
		if err != nil {
			b.Fatal(err)
		}
		work, err := lowbit.NewTileWorkspace(k, n)
		if err != nil {
			b.Fatal(err)
		}
		want, c := make([]int32, m*n), make([]int32, m*n)
		denseDot(want, a, bt, m, k, n)
		for _, f := range []func() error{
			func() error { return l.Mul(c, r) },
			func() error { return tl.Mul(c, tr) },
			func() error { return tl.MulFresh(c, bm, work) },
		} {
			clear(c)
			if err := f(); err != nil {
				b.Fatal(err)
			}
			if !slices.Equal(c, want) {
				b.Fatal("packed product differs from the dense loop", n)
			}
		}

		b.Run(fmt.Sprintf("n=%d/int8", n), func(b *testing.B) {
			for range b.N {
				denseDot(c, a, bt, m, k, n)
			}
		})
		b.Run(fmt.Sprintf("n=%d/dot", n), func(b *testing.B) {
			for range b.N {
				if err := l.Mul(c, r); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(fmt.Sprintf("n=%d/tile", n), func(b *testing.B) {
			for range b.N {
				if err := tl.Mul(c, tr); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(fmt.Sprintf("n=%d/tile-fresh", n), func(b *testing.B) {
			for range b.N {
				if err := tl.MulFresh(c, bm, work); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
