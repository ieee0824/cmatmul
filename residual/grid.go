package residual

import (
	"math"
	"math/bits"
)

// grid is a sufficient certificate of exact FP32 evaluation. All
// elementary residual products are integer multiples of 2^Exponent.
// Units bounds the sum of their absolute values on that grid. The
// count saturates at 2^24+1. The zero product has exponent zero.
type grid struct {
	Exponent int
	Units    uint64
}

// Exact includes gradual underflow. The guarantee does not apply on
// machines configured to flush subnormal values to zero.
func (g grid) Exact() bool {
	return g.Units == 0 || g.Units <= 1<<24 && g.Exponent >= -149 && g.Exponent <= 127 &&
		math.Ldexp(float64(g.Units), g.Exponent) <= math.MaxFloat32
}

const over = 1<<24 + 1

func shift(n uint64, s int) uint64 {
	if s > 24 || n > over {
		return over
	}
	return min(uint64(over), n<<uint(s))
}

// Retain the finest grid encountered, including when all coefficients
// happen to sum to an even number. Never shift out significant bits.
func (g *grid) add(n uint64, exp int) {
	if n == 0 {
		return
	}
	if g.Units == 0 {
		g.Units = min(uint64(over), n)
		g.Exponent = exp
		return
	}
	low := min(exp, g.Exponent)
	g.Units = min(uint64(over), shift(g.Units, g.Exponent-low)+shift(n, exp-low))
	g.Exponent = low
}

func (g *grid) term(v float32) {
	u := math.Float32bits(v) & 0x7fffffff
	if u == 0 {
		return
	}
	e := int(u >> 23)
	m := u & 0x7fffff
	if e != 0 {
		m |= 1 << 23
	}
	zeros := bits.TrailingZeros32(m)
	g.add(uint64(m>>zeros), max(1, e)-150+zeros)
}

// maximum records the largest absolute value on a common grid.
func (g *grid) maximum(v float32) {
	if v == 0 {
		return
	}
	var z grid
	z.term(v)
	if g.Units == 0 {
		*g = z
		return
	}
	low := min(g.Exponent, z.Exponent)
	g.Units = max(shift(g.Units, g.Exponent-low), shift(z.Units, z.Exponent-low))
	g.Exponent = low
}

// productGrid computes a certificate for Mul, mulDirect, mulRuns and Rows in time
// proportional to k plus the stored nonzeros. It uses O(k) scratch.
// Each intermediate sum uses each pair (E_it,F_tj) at most once.
// A bound on total absolute product mass thus covers every stage.
// Failure to certify does not imply any error in the computed result.
func (p *Plan) productGrid() grid {
	mass := make([]grid, p.k)
	for i, t := range p.left.index {
		mass[t].term(p.left.value[i])
	}
	var total grid
	for t, x := range mass {
		if x.Units == 0 {
			continue
		}
		var y grid
		for _, v := range p.right.value[p.right.offset[t]:p.right.offset[t+1]] {
			y.term(v)
		}
		total.add(x.Units*y.Units, x.Exponent+y.Exponent)
	}
	return total
}

// Exact reports whether every product computed from this plan, by Mul or
// by Rows, is certified to equal the exactly rounded FP32 result. False
// does not imply an error, only that neither available bound applies.
// The guarantee assumes gradual underflow.
func (p *Plan) Exact() bool {
	return p.productGrid().Exact() || p.peakGrid().Exact()
}
