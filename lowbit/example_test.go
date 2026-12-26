package lowbit_test

import (
	"fmt"

	"github.com/ieee0824/cmatmul/lowbit"
)

func ExampleLeft_Mul() {
	a, err := lowbit.PackLeft([]int8{2, -3, 7, -8, 0, 5}, 2, 3, 4)
	if err != nil {
		panic(err)
	}
	b, err := lowbit.PackRight([]int8{4, 1, -2, 2, 3, 3}, 3, 2, 4)
	if err != nil {
		panic(err)
	}
	c := make([]int32, 4)
	if err := a.Mul(c, b); err != nil {
		panic(err)
	}
	fmt.Println(c)
	// Output: [35 17 -17 7]
}

func ExampleLeft_MulVec() {
	a, err := lowbit.PackLeft([]int8{2, -3, 7, -8, 0, 5}, 2, 3, 4)
	if err != nil {
		panic(err)
	}
	c := make([]int32, 2)
	if err := a.MulVec(c, []int8{4, -2, 3}); err != nil {
		panic(err)
	}
	fmt.Println(c)
	// Output: [35 -17]
}

func ExampleTileLeft_MulFresh() {
	a, err := lowbit.PackTileLeft([]int8{2, -3, 7, -8, 0, 5}, 2, 3, 4)
	if err != nil {
		panic(err)
	}
	work, err := lowbit.NewTileWorkspace(3, 2)
	if err != nil {
		panic(err)
	}
	c := make([]int32, 4)
	for _, b := range [][]int8{{4, 1, -2, 2, 3, 3}, {1, 0, 0, 1, 0, 0}} {
		if err := a.MulFresh(c, b, work); err != nil {
			panic(err)
		}
		fmt.Println(c)
	}
	// Output:
	// [35 17 -17 7]
	// [2 -3 -8 0]
}
