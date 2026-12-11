# lyapunov-map

Pictures of where order turns into chaos, computed in C++ on the CPU and in CUDA on the GPU.

## The idea

- **A map** is a rule that turns one number into the next, for example `x → r·x·(1 − x)`. Apply it again and again and you get a sequence, called an **orbit**.
- For some values of `r` the orbit settles into a repeating pattern. For others it never repeats, and two starts that differ in the tenth decimal place end up completely different after a few dozen steps. That is **chaos**.
- **The Lyapunov exponent** measures it: on average, by what factor does a tiny gap between two starts grow each step? It is reported as a logarithm, so above 0 means the gap grows (chaos) and below 0 means it shrinks (order).
- This program works out that number for every pixel. Each pixel is one choice of the rule's two settings, so a picture is a map of which settings are chaotic.

**Colours:** red is chaos, blue is order, white is the edge between them, grey means the numbers ran off to infinity.

## Pictures

**One setting, many values.** The rule `x → r·x·(1 − x)`, with `r` from 2.5 on the left to 4 on the right. Each column shows the values `x` keeps visiting once it has settled. One value splits into 2, then 4, then 8, then a cloud: chaos. The band along the bottom is the exponent's sign, blue for order and red for chaos. The white gaps inside the cloud are windows where order returns.

![Bifurcation diagram of the logistic map](assets/bifurcation.png)

**Two settings, one picture.** The same rule, but `r` alternates between two values, `a` on even steps and `b` on odd steps. Horizontal: `a` from 2 to 4. Vertical: `b` from 4 at the top to 2 at the bottom. The right picture zooms into a small square of the left one: the detail does not run out.

| Whole plane | Zoomed in |
|---|---|
| ![Alternating logistic map](assets/lyapunov.png) | ![Zoom into the alternating logistic map](assets/zoom.png) |

**A rule in two dimensions.** The Hénon map moves a point `(x, y)` to `(1 − a·x² + y, b·x)`. Left: one orbit at `a = 1.4`, `b = 0.3`. It never repeats, yet it stays on this thin curved shape, a *strange attractor*. Right: the exponent for every `a` from 0 to 2 (horizontal) and `b` from 0.5 at the top to −0.5 at the bottom.

| One orbit | Exponent over the plane |
|---|---|
| ![Henon attractor](assets/henon.png) | ![Lyapunov map of the Henon map](assets/henon_map.png) |

**Islands of order.** Inside the chaotic red region sit small blue islands, nicknamed *shrimps*. This one is `a` from 1.4 to 1.6 and `b` from 0.3 at the top to 0.1 at the bottom. Smaller copies of the same shape appear along its edges.

![A shrimp in the Henon map](assets/henon_zoom.png)

**Rules that flow in time.** Here the state changes smoothly instead of in steps, following equations for its rate of change. Left: the Lorenz system, a simplified model of air convection (Lorenz, 1963), seen from the side. Right: a weight on a spring with two resting positions, pushed back and forth. Horizontal: push strength from 0 to 0.8. Vertical: push frequency from 1.8 at the top to 0.6 at the bottom.

| Lorenz attractor | Pushed double-well spring |
|---|---|
| ![Lorenz attractor](assets/lorenz.png) | ![Lyapunov map of the Duffing oscillator](assets/duffing_map.png) |

## Build and run

Needs CMake, Ninja and a C++20 compiler. The GPU program is built only when the CUDA toolkit is found.

```
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
build/lyapmap      # writes the pictures above into the current folder
build/lyapgpu      # GPU version of the Henon map, compared pixel by pixel with the CPU
ctest --test-dir build
```
