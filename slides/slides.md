---
marp: true
theme: default
paginate: true
math: katex
title: Seam Carving for Content-Aware Image Resizing
style: |
  section { font-size: 22px; }
  section img { max-width: 100%; max-height: 290px; }
  section p:has(> img) { text-align: center; }
---

<!-- _paginate: false -->

# Seam Carving for Content-Aware Image Resizing

A from-scratch NumPy implementation of Avidan & Shamir (2007)

INF605 Fundamentals of Image Processing · Dr. Batuhan Hangün
Turkish-German University · Fall 2026

Ahsen · Emre · Mirza · Furkan · Berkay

<!-- Cover. One sentence: we resize images by removing or inserting the least important paths of pixels, and we wrote every step ourselves in NumPy. -->

---

## Flow

1. **Ahsen**: the problem, the energy map as a gradient (Week 5), operators and noise
2. **Emre**: the cheapest seam with dynamic programming, runtime
3. **Mirza**: shrinking, comparison with scaling and cropping, energy preservation
4. **Furkan**: enlarging, where it bends lines, limits with people and the protect mask
5. **Berkay**: object removal with masks, live demo, conclusion

<!-- The talk follows the pipeline: energy, seam, removal, insertion, masks. Each person presents the part they implemented. -->

---

## Resizing Without Losing Content

- Scaling squeezes everything; cropping throws the edges away
- Seam carving removes a connected path of low-energy pixels, one per row
- Repeat k times: width shrinks by k, important content stays
- We implemented it from scratch in NumPy: energy, DP, shrink, enlarge, object removal

![Width −25 % on `manzara_01_ahsen` with five energy operators: the house and the willow stay](../results/figures/d1_carved_manzara_01_ahsen.png)

<!-- An image often has to fit a different aspect ratio. Scaling makes people thin, cropping cuts them off. Seam carving removes a path from top to bottom that bends around important content and goes through flat areas like sky or water. Here the photo lost a quarter of its width with five different energies, and the house and the willow keep their shape. Everything you will see is our own NumPy code. -->

---

## The Energy Map Is a Gradient

- $e = |\partial I/\partial r| + |\partial I/\partial c|$: the paper's Eq. 1 is $M \approx |g_x| + |g_y|$ from Week 5, slide 56
- Derivatives with our own `correlate2d`: sum of products, loop over the 9 kernel weights only
- Kernels sum to 0, so flat regions get zero energy and seams pass there
- Float64 first (uint8 wraps), reflect padding (zero padding makes a fake edge)

![Energy maps of `mimari_01_ahsen`: forward difference, Roberts, Sobel, Scharr, Laplacian](../results/figures/d1_energy_maps_mimari_01_ahsen.png)

<!-- The energy tells us which pixels are cheap to remove. The paper's formula is exactly the gradient magnitude approximation from Week 5. We wrote the filtering ourselves and checked it against OpenCV to nine decimals. Because derivative kernels sum to zero, the sky is black here and the façade is bright, so seams avoid the building. Two traps: uint8 subtraction wraps around, and zero padding turns the image border into an edge. -->

---

## Which Operator, and What About Noise?

- Sobel and Scharr keep the most energy (+16 % to +18 %), Laplacian the least (+6 % to +11 %)
- Default: Sobel, grey, L1; colour sum and blur cost 2–4× more time for no gain
- Salt-and-pepper noise scatters the seams; a 3 × 3 median filter doubles the overlap with the clean seams (0.23 → 0.50)
- Gaussian noise: pre-blur helps a little (0.25 → 0.29)

![Salt-and-pepper noise: energy and seams for clean, noisy, Gaussian pre-blur and median pre-filter](../results/figures/d8_noise_saltpepper.png)

<!-- D1 compared five operators on three photos. Sobel and Scharr keep the most content; the Laplacian, a second derivative, keeps the least, so we use Sobel. D8 adds noise from Week 6. Every salt-and-pepper dot looks like an edge and the seams scatter across the sky. A median filter before the energy cleans the map and brings the seams back; averaging does not. That is the lecture's rule: median for impulse noise. -->

---

## Finding the Cheapest Seam

- A vertical seam is an 8-connected path with one pixel per row (Week 3, slides 38–40)
- $M(r, c) = e(r, c) + \min\big(M(r-1, c-1),\, M(r-1, c),\, M(r-1, c+1)\big)$, then backtrack from the smallest value in the last row
- One seam costs $O(H \cdot W)$; ties go to the leftmost column
- Greedy (orange, dashed) costs 13, DP (blue) costs 7; greedy from the bottom row also misses (8)

![Top-down greedy seam (cost 13) and DP seam (cost 7) on the 3 × 4 example, with the energy e and the cumulative cost M](../results/figures/d6_dp_example.png)

<!-- One pixel per row, at most one column sideways: an 8-connected path from Week 3. M of a pixel is the cheapest way to reach it from the top. Each cell looks only at the three cells above, so one seam is one pass. Greedy, the orange path, takes the cheap top pixel and gets stuck: cost 13. DP keeps every column open and backtracks from the smallest M in the last row: the blue path, cost 7. -->

---

## Runtime

- The Python loop runs over rows only; each row is one NumPy step: shift, stack, `argmin`
- Horizontal seams reuse the same code on the transposed image
- One seam at 600 × 800: 20.9 ms, of which the DP is 8.4 ms; 43 ns per pixel, linear
- Vectorised DP against nested loops at 600 × 800: 8.4 ms against 179 ms, 21 times faster

![Runtime (D6): time per seam by step, 25 % width reduction, loops against vectorised DP](../results/figures/d6_runtime.png)

<!-- The slow way is two nested Python loops over rows and columns. We loop only over rows: shift the row above left and right, stack the three copies and take one argmin, so NumPy picks the best parent for every column at once. That makes the DP 21 times faster at 600 by 800. Time per seam grows linearly with the number of pixels, as the paper says. -->

---

## Shrinking: One Seam at a Time

- Each step: energy → minimum seam (DP) → remove it, width −1
- The energy is recomputed after every seam: new neighbours, new gradients
- An index map remembers each pixel's original column, so we know which step removed it
- Height: transpose, shrink the width, transpose back

![The 200 seams removed at −25 %, drawn on the original (D2)](../results/figures/d2_seams_manzara_01_mirza.png)

<!-- To make an image k pixels narrower we remove k seams, one after another. After each removal, pixels that were two columns apart become neighbours, so we compute the energy again. Removed pixels lose their position, so we cut an index map together with the image; at the end we know for every original pixel which seam removed it. That is how we draw all seams on the original. Height uses the same code on the transposed image. -->

---

## Against Scaling and Cropping

- 13 photos, width −10, −25, −50 %, four methods
- Landscapes: seam carving clearly best; it removes sky and water and keeps the windmills
- People: smooth skin has low energy, so seams cross faces → a protection mask is needed
- Buildings: fine up to −25 %, straight lines break at −50 %

![Width −50 %: original, seam carving, scaling, centre crop, best crop (D2)](../results/figures/d2_shrink_manzara_01_mirza_50.png)

<!-- Scaling squeezes everything evenly, and cropping throws whole sides away. Seam carving removes what is least visible. On landscapes it wins clearly: all windmills keep their shape. On portraits it fails, because a face is smoother than the background, so the face gets narrower first. Buildings survive moderate shrinking but bend at half width. Seam carving is not always best; it depends on where the energy is. -->

---

## How Much Content Survives?

- Measure: mean ORIGINAL energy of the kept pixels (paper Fig. 3)
- Random removal keeps it unchanged; content-aware removal raises it
- At −50 %: per-row pixels +68 %, seams +41 %, columns +15 %, best crop +6 %
- Pixel removal wins the number but destroys the image

![Mean energy of kept pixels against the removed width (D3)](../results/figures/d3_energy_preservation_mimari_01_ahsen.png)

<!-- We measure how much energy stays in the image, using the energy before any removal. On both test photos the order is the same as in the paper. Removing each row's weakest pixels scores highest, but rows no longer fit together and the picture smears. Seam carving is second while keeping the image coherent, which is the paper's point. A high score does not guarantee a good image. -->

---

## Enlarging: Insert the Seams You Would Remove

- Naive: find the best seam, duplicate it, repeat: the same seam wins every time
- Result: all 400 new columns pile up in one smeared band
- k-seam: take the first k seams shrinking would remove, duplicate them all at once
- New pixel = mean of the seam pixel and its right neighbour; originals untouched

![`manzara_01_furkan` +50 %: original, naive, k-seam, scaling](../results/figures/d4_enlarge_manzara_01_furkan.png)

<!-- Enlarging is seam removal run backwards. If we duplicate only the best seam, the copy is smooth and gets chosen again, so one band is stretched, top right. Instead we ask the shrinking code which 400 seams it would remove, already in original coordinates, and insert a new pixel next to each. The new columns spread over the whole frame; the poles still get wider, a little less than with scaling. -->

---

## Where Enlarging Bends Lines

- k-seam +50 % on the monument: the straight diagonal edge becomes a curve
- Scaling keeps it straight, because it stretches everything evenly
- +75 % in one step or in two steps (max 50 % each) looked similar here
- k-seam +50 %: 10.4 s; naive: 18.6 s; scaling: under 0.01 s

![`mimari_01_furkan` +75 %: one step, two steps, scaling](../results/figures/d4_staged_mimari_01_furkan.png)

<!-- Seams avoid high energy, but a long diagonal edge cannot be avoided, so many seams cross it and every crossing shifts the line by a pixel. That is why the edge bends. The paper splits enlargements above 50 % into several steps; on our photos the two-step result looked like the one-step result, so we report that honestly. Run times come from our D4 table. -->

---

## Limits: People, Lines and the Protect Mask

- Without a mask, 30–52 % of the protected person pixels were removed
- Protect mask: large positive energy, so seams go around the person: 0 pixels removed
- The cost moves to the background: the city is squeezed, the tower bends
- Dense photos at −30 % looked close to scaling: no clear failure

![`insan_01_emre` −30 %: original, seam carving, scaling, with protect mask](../results/figures/d7_limits_insan_01_emre.png)

<!-- The paper names two limits: content that is too dense and a layout that blocks the seams. Without help, the seams ran straight through the person and her face became narrow. With the protect mask not a single protected pixel was removed, but the seams had to go somewhere: the city behind her is squeezed and the tower on the right bends. A mask protects only what you paint. -->

---

## Removing an Object with a Mask

- Paint a removal mask (green) and, optionally, a protection mask (red)
- Before every seam: removal pixels get $-R$, protected pixels get $+P$; the DP is unchanged
- $R > 2Hm$ and $P > H(R + m)$ with $m = \max|e|$: the weights always dominate the energy
- Obelisk: 61 vertical seams in 1.2 s, then 61 seams inserted to restore the size

![Input, masks, object removed, size restored (D5)](../results/figures/d5_object_removal_nesne_01_berkay.png)

<!-- Object removal reuses everything before it. We only change the energy: pixels to remove become very cheap, pixels to keep very expensive. The weights are not fixed numbers; they come from the energy map, so one more removal pixel always wins and one protected pixel always loses. We pick the direction needing fewer seams, carve until no green pixel is left, then insert the same number of seams. -->

---

## Protection Wins

- The fountain next to the obelisk is painted as protected
- 13 base pixels touch the pool rim: no seam reaches them without crossing it
- First version: 708 seams, the image nearly gone, 278 protected pixels cut
- Fix: stop when a seam removes no green pixel; keep those 13 pixels

![Removal without and with the protection mask (D5)](../results/figures/d5_protect_nesne_01_berkay.png)

<!-- Protection costs more than all the removal can gain, so seams refuse to touch the fountain. Our first version did not notice when the last green pixels were trapped behind the red rim: it kept carving 708 seams until the image was a narrow strip and even cut the fountain. Now, when the cheapest seam removes no green pixel, we stop and keep those few pixels. Protection wins, as the user asked. -->

---

## Where Traces Remain

- Five scenes, 23 to 95 seams, under 2 s each; gravel and stone hide the seams
- A mask that misses the outline leaves it: the earring's dark edge becomes a crease
- Growing the mask by 5 pixels (max filter, Week 6) removes most of it: 114 seams
- Seams bend structures they cross; every seam runs through the whole image

![Removal mask as painted and grown by 5 pixels (D5)](../results/figures/d5_dilate_nesne_01_ahsen.png)

<!-- On textured backgrounds the result is clean. Problems come from the mask and from structure. If the dark outline of the earring is not painted, it stays behind as a crease; dilating the mask by five pixels fixes most of it at the cost of 19 more seams. A curved table edge crossed by the seams gets a kink. This is not inpainting: the whole picture is rearranged. -->

---

## Live Demo

![Shrinking: seams accumulate in removal order, then the result](../results/figures/demo_shrink.gif) ![Object removal: mask, seams removed one by one, size restored](../results/figures/demo_object_removal.gif)

- Left: `manzara_01_mirza`, width −40 % (320 seams), windmills keep their shape
- Right: `nesne_01_emre`, 94 vertical seams remove the statue head, 94 inserted seams restore the size

<!-- Run the commands in slides/demo.md. If the terminal fails, these two GIFs are the fallback: every frame is a real output of our code. Left, the red seams are drawn in the order they were removed; they gather in the sky and water. Right, the green mask is removed seam by seam, then the width is restored. -->

---

## Conclusion

- Seam carving works where the image has room to lose: landscapes, textured backgrounds
- It has no notion of meaning or structure: faces need a protect mask, edges bend
- Masks steer the same DP: four of five objects removed completely, protection always wins
- Next: forward energy, optimal seam order, real-time multi-size images

![Width −50 %: original, seam carving, scaling, centre crop, best crop (D2)](../results/figures/d2_shrink_manzara_01_mirza_50.png)

<!-- To close: the method is simple, one energy, one DP, one loop, and it is strong exactly where the image has room to lose. It fails where meaning is not in the gradient, like faces, or where structure crosses the seams, like straight lines. Masks fix the first only partly. Forward energy would address the bent edges. -->

---

## Who Did What

- **Ahsen**: filtering and energy (`filters.py`, `energy.py`), D1 and D8, introduction and course connection
- **Emre**: repository and CI, DP seam search (`seam.py`), `resize.py`, `run_all`, D6 runtime
- **Mirza**: shrinking (`carve.py`), baselines, integration tests, D2 and D3
- **Furkan**: enlarging (`enlarge.py`), dataset preparation, D4 and D7
- **Berkay**: object removal (`object_removal.py`), `viz.py`, mask painter, D5

Code, figures and report: https://github.com/aemref/Seam-carving-Avidan-Shamir-2007-

<!-- Thank you. Each line summarises report/contributions. Questions. -->
