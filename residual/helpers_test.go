package residual

import "testing"

// tryLeftT and tryExactT fail the test on an input error, leaving only the
// compressibility decision to the caller.
func tryLeftT(t testing.TB, a []float32, m, k int, limit int64) (Left, bool) {
	t.Helper()
	l, ok, err := TryLeft(a, m, k, limit)
	if err != nil {
		t.Fatal(err)
	}
	return l, ok
}

func tryExactT(t testing.TB, a, b []float32, m, k, n int) (*Product, bool) {
	t.Helper()
	p, ok, err := TryExact(a, b, m, k, n)
	if err != nil {
		t.Fatal(err)
	}
	return p, ok
}
