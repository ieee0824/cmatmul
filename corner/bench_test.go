package corner_test

import (
	"fmt"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/ieee0824/cmatmul/corner"
)

// The benchmarks compare with denseGo, a plain Go loop, not with BLAS. The
// ratios are therefore not the ones in README.md, which were measured
// against double-precision Accelerate in fmatrix. Every compressed result is
// checked against denseGo before timing starts.

// odd returns the q by q matrices A_it = 1 + 2i + 2t + 2min(i,t), counting
// from 1, and B = A^T: the odd input of fmatrix docs/CORNER_RESULTS.md.
// Every row and column changes at every position, but the mixed
// differences are nonzero only on the diagonal, first row and first column.
func odd(q int) (a, b []int32) {
	a, b = make([]int32, q*q), make([]int32, q*q)
	for i := range q {
		for t := range q {
			v := int32(1 + 2*(i+1) + 2*(t+1) + 2*min(i+1, t+1))
			a[i*q+t], b[t*q+i] = v, v
		}
	}
	return a, b
}

// denseGo overwrites c with a times b in int64, using the i-t-j loop.
func denseGo(c []int64, a, b []int32, m, k, n int) {
	clear(c)
	for i := range m {
		ci := c[i*n : (i+1)*n]
		for t, av := range a[i*k : (i+1)*k] {
			x := int64(av)
			for j, bv := range b[t*n : (t+1)*n] {
				ci[j] += x * int64(bv)
			}
		}
	}
}

func prepare(b *testing.B, a, bm []int32, m, k, n int) *corner.Plan {
	b.Helper()
	pa, err := corner.Pack(a, m, k)
	if err != nil {
		b.Fatal(err)
	}
	pb, err := corner.Pack(bm, k, n)
	if err != nil {
		b.Fatal(err)
	}
	p, err := corner.Prepare(pa, pb)
	if err != nil {
		b.Fatal(err)
	}
	return p
}

// run benchmarks one square input:
//   - dense: denseGo.
//   - prepared: Plan.Mul on a plan built beforehand.
//   - first: Pack of both dense inputs, Prepare and Mul, every iteration.
func run(b *testing.B, a, bm []int32, q int) {
	want, c := make([]int64, q*q), make([]int64, q*q)
	denseGo(want, a, bm, q, q, q)
	p := prepare(b, a, bm, q, q, q)
	if err := p.Mul(c); err != nil {
		b.Fatal(err)
	}
	if !slices.Equal(c, want) {
		b.Fatal("compressed product differs from the dense product")
	}

	b.Run(fmt.Sprintf("q=%d/dense", q), func(b *testing.B) {
		for range b.N {
			denseGo(c, a, bm, q, q, q)
		}
	})
	b.Run(fmt.Sprintf("q=%d/prepared", q), func(b *testing.B) {
		b.ReportMetric(float64(p.Bytes()), "plan-B")
		for range b.N {
			if err := p.Mul(c); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run(fmt.Sprintf("q=%d/first", q), func(b *testing.B) {
		for range b.N {
			if err := prepare(b, a, bm, q, q, q).Mul(c); err != nil {
				b.Fatal(err)
			}
		}
	})
}

// BenchmarkOdd measures the input the method is designed for.
func BenchmarkOdd(b *testing.B) {
	for _, q := range []int{256, 1024} {
		a, bm := odd(q)
		run(b, a, bm, q)
	}
}

// BenchmarkRandom measures independent random values, where almost every
// mixed difference is nonzero and the dense product wins.
func BenchmarkRandom(b *testing.B) {
	const q = 256
	rng := rand.New(rand.NewPCG(5, 6))
	a, bm := make([]int32, q*q), make([]int32, q*q)
	for i := range a {
		a[i], bm[i] = int32(rng.IntN(2001)-1000), int32(rng.IntN(2001)-1000)
	}
	run(b, a, bm, q)
}
