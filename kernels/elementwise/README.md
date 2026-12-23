# elementwise: `add`, `mul`, `scale`, and the first two in place

Rattle versions of llama.cpp's `ggml_vec_add_f32`, `ggml_vec_mul_f32` and `ggml_vec_scale_f32`
(`ggml/src/ggml-cpu/vec.h`, lines 89, 127 and 736), for slices of any length.

| Function | Computes | Upstream call |
|---|---|---|
| `vec_add_f32(z, x, y)`, `vec_mul_f32(z, x, y)` | `z[i] = x[i] + y[i]`, `x[i] * y[i]` | `ggml_vec_add_f32(n, z, x, y)` |
| `vec_scale_f32(y, v)` | `y[i] = y[i] * v` | `ggml_vec_scale_f32(n, y, v)` |
| `vec_add_inplace_f32(z, y)`, `vec_mul_inplace_f32(z, y)` | `z[i] = z[i] + y[i]`, `z[i] * y[i]` | `ggml_vec_add_f32(n, z, z, y)`, and with swapped operands `(n, z, y, z)` |

## Status

Proved: `--proved` exits with 0 on this text (commands and output below). No goal is open. No axiom, `unproved` or
`proved = False` is used.

## What is proved

For every length and every input, NaN, infinities and subnormals included, each function terminates, doesn't panic, and
leaves an output of the same length. At every index, with z the output and x, y the inputs (y is v for `scale`, and x is
the output's element on entry for the in-place functions, whose clauses relate `z.old`, `y.now` and `z.new`):

| Clause | In words |
|---|---|
| `ieee` | z is IEEE 754's sum (product) of x and y at 32 bits. If that is a NaN, z is some NaN |
| `real` | If x and y are finite: let r be the exact real sum (product) rounded to 24 bits, ties to even, as if there were no largest number. If \|r\| < 2^128, z is finite and its value is r. Otherwise z is the infinity on r's side |
| `sign` | A finite sum has the exact sum's sign, even where it rounds to 0. An exact 0 is -0 only from two negative operands. A product that isn't a NaN has the sign of the two signs combined, zeros included |
| `special` | z is a NaN exactly when an operand is, or for ∞ - ∞ (0 · ∞). Any other infinite operand gives the infinity with the right sign |

`ieee` alone would be a refinement claim, since it repeats the operation. `real` is the numerical claim, over the
rationals, through `val` and `fl` of `RattleFloats.Value`. The trusted definition of rounding is `fl` there.

**Error bound.** `rounds_error` (`proofs/Evidence.antt`) derives from `real` that a finite z is within
2^-24·|e| + 2^-150 of the exact e. This is per element and doesn't grow with the length, so it is the same for n = 4096.

**Exactly one answer.** `add_decides`, `mul_decides` and `scale_decides` prove that `ieee` allows one output only, but
for which NaN stands at an index. So any other output is refused, at every input.

## Preconditions

- `add`, `mul`: the three slices have one length. Upstream takes one `n` for all three, so its callers already promise it.
- `scale`: none.
- In place: `y` has the length of `z`.
- By the types, no two slices overlap where one is written.

### Aliasing in llama.cpp

- **z = x** is common: the graph allocator puts `ADD` and `MUL` nodes in a parent's buffer (`ggml-alloc.c`, `ggml_op_can_inplace`),
  and `ops.cpp`, line 9410, does so by hand. Use the in-place functions.
- **z = y** happens too, as the allocator tries every parent, such as when only the second operand has no other use. Call the in-place function
  with x as its second argument. `add_operands_swap` and `mul_operands_swap` prove that the result then meets all four clauses for
  x + z and x * z in that order.
- **x = y** with a separate output is covered already, since `x` and `y` are shared borrows, which may be one slice.
- **All three the same** (`z = z + z`) isn't covered, and doesn't arise in a Llama graph. `src/models/llama.cpp` and the graph builder's
  code for it have no `ggml_add(a, a)` or `ggml_mul(a, a)`. The allocator also reuses a parent only if it has one use, and such a node uses its parent twice.

## Where it departs from llama.cpp

- One loop with no SIMD by hand. Upstream uses AVX2 in `add`, and `GGML_F32_VEC` in `scale`. Each element is computed
  alone, so evaluation order can't matter, and there is no FMA in either.
- A graph's `ADD` and `MUL` nodes on f32 don't call `ggml_vec_add_f32` and `ggml_vec_mul_f32`, but the same loop in
  `binary-ops.cpp` (`vec_binary_op_contiguous`), on rows of one length, with broadcasting outside it. The kernel here is that
  loop too. Other operators call the `vec.h` ones.
- It calls the traits' methods, `x[i].add(y[i])` and `x[i].mul(y[i])`, since `+` and `*` on `f32` demand a proof that
  no NaN arises, which would need a precondition.
- Which NaN comes out isn't stated. Upstream doesn't define it either.

## Commands

From the repository's root:

```
toolchain/rr elementwise kernels --proved elementwise
[elementwise] exit 0, 37 s, peak 2048 MiB
kernels/elementwise/fuzz/run.sh 1 30000
30252 cases; elements: add 150721, mul 150721, scale 150721, in place: add 150721 150696, mul 150721 150696; NaN 61094, infinite 52626, subnormal 28667; NaN with other bits 925; wrong 0
kernels/elementwise/fuzz/run.sh 20261222 60000
60252 cases; elements: add 300822, mul 300822, scale 300822, in place: add 300771 300771, mul 300771 300771; NaN 120605, infinite 104324, subnormal 55915; NaN with other bits 1756; wrong 0
python3 kernels/elementwise/mutants/run.py
```

The program that `--proved` runs is `main`, which calls each kernel once. Three texts were broken on
purpose, and `--proved` refused each with exit 1: `scale` without its last element, a false lemma in `Evidence.antt`, and an
in-place `add` that reads the element before, which it has overwritten.

The oracle folder has no elementwise code, so `fuzz/fuzz.c` holds upstream's three scalar loops. It covers each pair of 36
special values for each operation (zeros, subnormals, infinities, quiet and signaling NaNs, ties and the edge of overflow), and
each length from 0 to 70 with random bits. In place, upstream's loop is called with z = x, and with z = y against the swapped call. It compares bits, but counts two NaNs as equal. The C side runs on ARM and the
kernel on emulated x86, which choose different NaNs. The fuzzed build is unproved and in dev mode.

## Evidence that the contract is neither weak nor empty (`proofs/Evidence.antt`, checked by `--proved`)

| Theorem | Says |
|---|---|
| `requires_can_be_met` | Any two inputs of one length, any floats, meet `requires` |
| `add_can_be_met`, `mul_can_be_met`, `scale_can_be_met` | At every input, the scalar loop on lists meets all four clauses at once |
| `add_decides`, `mul_decides`, `scale_decides` | Nothing else meets `ieee`, but for which NaN |
| `no_zero_sums`, `no_zero_products` | At [1, -2, 3] and [0.5, -1, 2], zeros of any signs are refused |
| `no_shorter`, `no_shorter_in_place` | An output with an element fewer is refused, for all inputs |
| `no_unwritten_last` | A last element that kept its old 0 is refused |
| `no_nan` | A NaN of any bits is refused wherever the sum is a number |
| `no_off_by_one`, `no_difference`, `no_product_for_sum`, `no_doubled`, `no_unscaled` | The wrong index, operation or input is refused |
| `no_running_sums`, `no_running_products` | What a loop leaves that reads an element it has overwritten is refused |
| `no_untouched_sum`, `no_untouched_product`, `no_second_sum` | An output left as it was, or the sum done twice, is refused |
| `add_operands_swap`, `mul_operands_swap` | An output for (x, y) meets all four clauses for (y, x) |
| `real_refuses_nan`, `real_refuses_zero`, `real_decides` | `real` refuses NaN, a zero for 1.5, and two different values, with no help from `ieee` |
| `sign_refuses_plus_zero` | `sign` refuses +0 for -0 + -0, which `real` can't see |
| `no_saturation`, `overflow_is_infinite`, `tie_goes_to_even`, `no_rounding_up` | Overflow and ties |
| `rounds_error` | The error bound above |

## Mutants

`mutants/run.py` changes one place of `src/main.rt`, runs the prover's trial with the proofs unchanged, and compares the mutant
with upstream's loops (1,246 cases, 43,862 elements). The unmutated control gives exit 0 and no difference. All 52 mutants were
refused, so there are no survivors to sort and **no spec hole was found**.

- 47 are wrong. Each has an input with another result than upstream's, where not both are NaN. By the `…_decides` theorems
  the contract allows one result only, so each breaks `ieee` there, taking the fuzzer's C result as IEEE 754's.
- 5 are equivalent (`…_swapped`), by `add_commutes` and `mul_commutes` in `Evidence.antt`. They are refused only because the
  kernels' proofs don't cite those.
- **A refusal alone says little here.** For the 26 where the table says "names", the mutant's facts have other names, so the proof
  text no longer fits and the prover never judged the claim. For those, the evidence is the wrong result and `…_decides`.

| Mutant | Function | Change | Trial | Refused at | Wrong results | Kind |
|---|---|---|---|---|---|---|
| control | add | `z[i] = x[i].add(y[i]);` | exit 0 | - | 0 | control |
| add_sub | add | `z[i] = x[i].sub(y[i]);` | exit 1 | names | 3924 | wrong |
| add_mul | add | `z[i] = x[i].mul(y[i]);` | exit 1 | names | 5511 | wrong |
| add_x_twice | add | `z[i] = x[i].add(x[i]);` | exit 1 | names | 5790 | wrong |
| add_y_twice | add | `z[i] = y[i].add(y[i]);` | exit 1 | names | 5775 | wrong |
| add_old_z | add | `z[i] = z[i].add(y[i]);` | exit 1 | names | 4940 | wrong |
| add_zero | add | `z[i] = 0.0;` | exit 1 | names | 6239 | wrong |
| add_negated | add | `z[i] = -(x[i].add(y[i]));` | exit 1 | names | 5713 | wrong |
| add_flushed | add | `let r = x[i].add(y[i]); z[i] = if r.abs() < 1.17549435e-38 { 0.0 } else { r };` | exit 1 | names | 80 | wrong |
| add_plus_zero | add | `z[i] = x[i].add(y[i]).add(0.0);` | exit 1 | a goal | 1 | wrong |
| add_saturated | add | `z[i] = x[i].add(y[i]).min(f32::MAX);` | exit 1 | names | 701 | wrong |
| add_next_index | add | `z[i] = x[(i + 1) % z.len()].add(y[i]);` | exit 1 | a goal | 4074 | wrong |
| add_last_dropped | add | `for i in 0..z.len().saturating_sub(1) {` | exit 1 | a goal | 174 | wrong |
| add_first_dropped | add | `for i in 1..z.len() {` | exit 1 | a goal | 176 | wrong |
| add_rest_dropped | add | `for i in 0..z.len() / 8 * 8 {` | exit 1 | a goal | 629 | wrong |
| add_swapped | add | `z[i] = y[i].add(x[i]);` | exit 1 | a goal | 0 | equivalent |
| mul_add | mul | `z[i] = x[i].add(y[i]);` | exit 1 | names | 5478 | wrong |
| mul_div | mul | `z[i] = x[i].div(y[i]);` | exit 1 | names | 5298 | wrong |
| mul_x_twice | mul | `z[i] = x[i].mul(x[i]);` | exit 1 | names | 5561 | wrong |
| mul_zero | mul | `z[i] = 0.0;` | exit 1 | names | 5967 | wrong |
| mul_abs | mul | `z[i] = x[i].mul(y[i]).abs();` | exit 1 | names | 2697 | wrong |
| mul_fused_zero | mul | `z[i] = x[i].mul_add(y[i], 0.0);` | exit 1 | names | 126 | wrong |
| mul_accumulated | mul | `z[i] = x[i].mul_add(y[i], z[i]);` | exit 1 | names | 3710 | wrong |
| mul_last_dropped | mul | `for i in 0..z.len().saturating_sub(1) {` | exit 1 | a goal | 176 | wrong |
| mul_swapped | mul | `z[i] = y[i].mul(x[i]);` | exit 1 | a goal | 0 | equivalent |
| scale_skipped | scale | `y[i] = y[i].mul(1.0);` | exit 1 | a goal | 5798 | wrong |
| scale_add | scale | `y[i] = y[i].add(v);` | exit 1 | names | 5544 | wrong |
| scale_div | scale | `y[i] = y[i].div(v);` | exit 1 | names | 5433 | wrong |
| scale_twice | scale | `y[i] = y[i].mul(v).mul(v);` | exit 1 | a goal | 5074 | wrong |
| scale_v_squared | scale | `y[i] = v.mul(v);` | exit 1 | names | 5568 | wrong |
| scale_first | scale | `y[i] = y[0].mul(v);` | exit 1 | a goal | 5481 | wrong |
| scale_last_dropped | scale | `for i in 0..y.len().saturating_sub(1) {` | exit 1 | a goal | 168 | wrong |
| scale_swapped | scale | `y[i] = v.mul(y[i]);` | exit 1 | a goal | 0 | equivalent |
| inadd_sub | add_inplace | `z[i] = z[i].sub(y[i]);` | exit 1 | names | 7777 | wrong |
| inadd_untouched | add_inplace | `z[i] = z[i];` | exit 1 | names | 8302 | wrong |
| inadd_twice | add_inplace | `z[i] = z[i].add(y[i]).add(y[i]);` | exit 1 | a goal | 7462 | wrong |
| inadd_z_twice | add_inplace | `z[i] = z[i].add(z[i]);` | exit 1 | names | 11578 | wrong |
| inadd_overwritten | add_inplace | `z[i] = z[if i == 0 { 0 } else { i - 1 }].add(y[i]);` | exit 1 | a goal | 11069 | wrong |
| inadd_z_next | add_inplace | `z[i] = z[(i + 1) % z.len()].add(y[i]);` | exit 1 | a goal | 9556 | wrong |
| inadd_y_next | add_inplace | `z[i] = z[i].add(y[(i + 1) % y.len()]);` | exit 1 | a goal | 8061 | wrong |
| inadd_plus_zero | add_inplace | `z[i] = z[i].add(y[i]).add(0.0);` | exit 1 | a goal | 2 | wrong |
| inadd_last_dropped | add_inplace | `for i in 0..z.len().saturating_sub(1) {` | exit 1 | a goal | 261 | wrong |
| inadd_first_dropped | add_inplace | `for i in 1..z.len() {` | exit 1 | a goal | 266 | wrong |
| inadd_swapped | add_inplace | `z[i] = y[i].add(z[i]);` | exit 1 | a goal | 0 | equivalent |
| inmul_add | mul_inplace | `z[i] = z[i].add(y[i]);` | exit 1 | names | 11089 | wrong |
| inmul_zero | mul_inplace | `z[i] = 0.0;` | exit 1 | names | 11977 | wrong |
| inmul_twice | mul_inplace | `z[i] = z[i].mul(y[i]).mul(y[i]);` | exit 1 | a goal | 10036 | wrong |
| inmul_z_twice | mul_inplace | `z[i] = z[i].mul(z[i]);` | exit 1 | names | 11279 | wrong |
| inmul_overwritten | mul_inplace | `z[i] = z[if i == 0 { 0 } else { i - 1 }].mul(y[i]);` | exit 1 | a goal | 11035 | wrong |
| inmul_y_before | mul_inplace | `z[i] = z[i].mul(y[if i == 0 { 0 } else { i - 1 }]);` | exit 1 | a goal | 9189 | wrong |
| inmul_fused_zero | mul_inplace | `z[i] = z[i].mul_add(y[i], 0.0);` | exit 1 | names | 263 | wrong |
| inmul_last_dropped | mul_inplace | `for i in 0..z.len().saturating_sub(1) {` | exit 1 | a goal | 323 | wrong |
| inmul_swapped | mul_inplace | `z[i] = y[i].mul(z[i]);` | exit 1 | a goal | 0 | equivalent |

## The pattern: a loop over slices with a postcondition for each element

Copy `ZippedTo`, `MappedTo` or `UpdatedTo` (`proofs/Invariants.antt`), `proofs/Loops.antt`, and `Zipped` or `Mapped` (`specs/Lib.antt`).
All are for any relation P between an index's inputs and its output.

1. The spec is `Zipped P xs ys zs`: equal lengths, and `P x y z` for the elements at each index. Name P in `specs/`.
   Clauses that follow from one strongest P get `zipped_weaken`, so the loop is proved once.
2. The code is `for i in 0..z.len() { z[i] = f(x[i], y[i]); }`. It needs no measure.
3. The invariant is `loop-i = λ now. ZippedTo P now.i now.i-end now.x.now now.y.now now.args.z.old now.z.old`: P holds
   below i, the range ends at the length, and the length is unchanged. `now.args.z.old` is the output on entry. In place, use
   `MappedTo` (one input) or `UpdatedTo` (a second input), which add that nothing has changed from i on. That is what shows that the
   loop reads an element's first value. Their steps are `mapped_step` and `updated_step`.
4. `auto` proves the start, the bounds and the termination. Two goals are left:
   - `loop-i-preserved`: `zipped_step P known.loop-i.invariant known.loop-i-test.is NEXT HERE`. NEXT is
     `grind_qf only (known.loop-i-test.is, known.len.range)`, for the `(i + 1) % address_space` in the goal. HERE proves P
     for the element just written, from its callee's `ensures`. `same_element` joins `known.element-x.is` to any other
     element at i.
   - `returns-clause-…`: `zipped_end P known.loop-i.invariant known.loop-i-test.is …`, moved along `known.end-z`, since the
     goal speaks of `args.z.new`.
5. For floats, `known.ranges-x.value.0` says that an element is a 32-bit value, and `rounded_same`
   (`RattleSep.Proofs.Floats`) then removes the `rounded` that an operator's contract puts around each operand.

`proofs/Values.antt` has what other kernels may want: `rounds_of_round` (a rounding is finite with value `fl`, or overflows),
and from the operators' contracts to `val` and `fl` for `add` and `mul` on f32, with no range to prove.
