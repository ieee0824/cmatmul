package corner_test

import (
	"fmt"

	"github.com/ieee0824/cmatmul/corner"
)

func ExamplePrepare() {
	// Each entry changes an entire bottom-right rectangle.
	a, err := corner.New(3, 3, []corner.Entry{
		{Row: 0, Col: 0, Value: 7}, {Row: 0, Col: 1, Value: 2}, {Row: 0, Col: 2, Value: 2},
		{Row: 1, Col: 0, Value: 2}, {Row: 1, Col: 1, Value: 2},
		{Row: 2, Col: 0, Value: 2}, {Row: 2, Col: 2, Value: 2},
	})
	if err != nil {
		panic(err)
	}
	plan, err := corner.Prepare(a, a)
	if err != nil {
		panic(err)
	}
	c := make([]int64, 9)
	if err = plan.Mul(c); err != nil {
		panic(err)
	}
	fmt.Println(c[:3])
	fmt.Println(c[3:6])
	fmt.Println(c[6:])
	// Output:
	// [251 345 421]
	// [345 475 579]
	// [421 579 707]
}

func ExamplePlan_Visit() {
	// A = [[1,2],[3,4],[5,6]], B = [[1,2,0],[0,1,3]].
	a, err := corner.Pack([]int32{1, 2, 3, 4, 5, 6}, 3, 2)
	if err != nil {
		panic(err)
	}
	b, err := corner.Pack([]int32{1, 2, 0, 0, 1, 3}, 2, 3)
	if err != nil {
		panic(err)
	}
	plan, err := corner.PrepareRows(a, b)
	if err != nil {
		panic(err)
	}
	_, _, n := plan.Dims()
	work := make([]int64, 2*n)
	err = plan.Visit(work, func(i int, row []int64) error {
		fmt.Println(i, row)
		return nil
	})
	if err != nil {
		panic(err)
	}
	// Output:
	// 0 [1 4 6]
	// 1 [3 10 12]
	// 2 [5 16 18]
}
