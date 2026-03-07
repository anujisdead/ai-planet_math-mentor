# Calculus — Limits, Derivatives & Optimization

## Limits
### Standard Limits
- lim(x→0) sin(x)/x = 1
- lim(x→0) (1 - cos(x))/x² = 1/2
- lim(x→0) tan(x)/x = 1
- lim(x→0) (eˣ - 1)/x = 1
- lim(x→0) ln(1+x)/x = 1
- lim(x→∞) (1 + 1/x)ˣ = e
- lim(x→0) (1 + x)^(1/x) = e
- lim(x→0) (aˣ - 1)/x = ln(a)

### L'Hôpital's Rule
If lim f(x)/g(x) gives 0/0 or ∞/∞, then:
lim f(x)/g(x) = lim f'(x)/g'(x)

### Squeeze (Sandwich) Theorem
If g(x) ≤ f(x) ≤ h(x) and lim g(x) = lim h(x) = L, then lim f(x) = L.

## Derivatives
### Basic Rules
- d/dx (xⁿ) = nxⁿ⁻¹
- d/dx (eˣ) = eˣ
- d/dx (aˣ) = aˣ ln(a)
- d/dx (ln x) = 1/x
- d/dx (sin x) = cos x
- d/dx (cos x) = -sin x
- d/dx (tan x) = sec²x

### Product Rule
d/dx [f(x)g(x)] = f'(x)g(x) + f(x)g'(x)

### Quotient Rule
d/dx [f(x)/g(x)] = [f'(x)g(x) - f(x)g'(x)] / [g(x)]²

### Chain Rule
d/dx [f(g(x))] = f'(g(x)) × g'(x)

## Applications of Derivatives
### Maxima & Minima
1. Find f'(x) = 0 → critical points
2. Second derivative test:
   - f''(x) > 0 → local minimum
   - f''(x) < 0 → local maximum
   - f''(x) = 0 → inconclusive (use first derivative test)

### Rate of Change
dy/dx represents the rate of change of y with respect to x.

### Tangent & Normal
- Slope of tangent at (a, f(a)): m = f'(a)
- Equation: y - f(a) = f'(a)(x - a)
- Slope of normal: -1/f'(a)

## Integration (Basic)
- ∫ xⁿ dx = x^(n+1)/(n+1) + C (n ≠ -1)
- ∫ 1/x dx = ln|x| + C
- ∫ eˣ dx = eˣ + C
- ∫ sin x dx = -cos x + C
- ∫ cos x dx = sin x + C

### Definite Integral
∫ₐᵇ f(x) dx = F(b) - F(a) where F'(x) = f(x)
