# Common JEE Math Mistakes & Pitfalls

## Algebra Mistakes
1. **Sign errors in quadratic formula**: Forgetting the ± or miscalculating the discriminant.
   - Always compute D = b² - 4ac separately first.
2. **Incorrect factoring**: a² + b² ≠ (a + b)² — missing the 2ab term.
3. **Log domain errors**: log(x) is only defined for x > 0. Don't forget to check domain.
4. **Dividing by a variable without checking if it's zero**: x/x = 1 only if x ≠ 0.
5. **AP/GP confusion**: Mixing up formulas for sum and nth term.

## Probability Mistakes
1. **Not checking independence**: Assuming P(A ∩ B) = P(A)P(B) without verifying independence.
2. **Overcounting in combinations**: Forgetting to divide by repeated arrangements.
3. **Conditional probability confusion**: P(A|B) ≠ P(B|A) in general.
4. **Forgetting complement method**: Sometimes P(A) = 1 - P(A') is much easier.
5. **Misapplying Bayes' theorem**: Forgetting to normalize by total probability.

## Calculus Mistakes
1. **L'Hôpital misuse**: Only applies to 0/0 or ∞/∞ forms. Don't use for other indeterminate forms directly.
2. **Chain rule omission**: Forgetting the inner derivative in d/dx[f(g(x))].
3. **Integration constant**: Always add +C for indefinite integrals.
4. **Max/min without verifying**: Critical point may be saddle point; always check second derivative.
5. **Limit substitution errors**: Check if substitution gives indeterminate form before applying rules.

## Linear Algebra Mistakes
1. **Matrix multiplication order**: AB ≠ BA in general.
2. **Determinant sign errors**: Track cofactor signs carefully in row/column expansion.
3. **Inverse existence**: Always check det(A) ≠ 0 before computing inverse.
4. **Eigenvalue computation**: Don't forget to subtract λI, not just λ.
5. **Rank miscalculation**: Ensure complete row reduction before counting non-zero rows.

## General JEE Tips
- **Read the question twice**: Many errors come from misreading what's asked.
- **Check units and dimensions**: If the answer has wrong units, the approach is wrong.
- **Verify with substitution**: Plug your answer back into the original equation.
- **Consider edge cases**: What happens when x = 0, x → ∞, n = 1?
- **Use approximation**: If exact computation is complex, estimate to eliminate wrong options.
