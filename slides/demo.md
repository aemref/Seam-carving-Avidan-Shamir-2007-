# Live demo script

> **Note.** The command line interface (`python -m seamcarving ...`) is being implemented in a
> parallel branch (`emre/dalga-3-cli`). The commands below follow the contract syntax in
> `gorevler/*.md` §2.5; check them once that branch is merged. Until then, steps 1–5 fail with
> `NotImplementedError` and the fallbacks are shown instead. `--dw` and `--dh` are signed
> (negative shrinks, per Mirza's task file), so `resize` uses `--width` to avoid any doubt; if
> `seams` ends up taking an unsigned seam count, write `--dw 200` in step 2.

Total: about 4 minutes, of which about 25 s is computation. Times were measured with the
library functions behind each command on a MacBook (photos 800 px wide); the D2 laptop was about
four times slower, so allow up to 20 s per step on a slower machine.

## Before the talk

```
cd <repository root>
source .venv/bin/activate          # Windows: .venv\Scripts\activate
mkdir -p demo_out                   # demo outputs; do not commit this folder
python tools/make_demo_gif.py       # rebuild the fallback GIFs (about 25 s)
```

Open `results/figures/` in the image viewer, so every fallback is one click away. Run every
step once before the talk.

## Steps

| # | What it shows | Command | Expected output | Time |
|---|---|---|---|---|
| 1 | The energy map is a gradient | `python -m seamcarving energy data/images/mimari_01_ahsen.jpg demo_out/energy.png --method sobel` | Grey (H, W) image: façade bright, sky black | < 1 s |
| 2 | Which seams are cheapest | `python -m seamcarving seams data/images/manzara_01_mirza.jpg demo_out/seams.png --dw -200` | The original with the 200 seams of −25 % in red, mostly in sky and water | ~4 s |
| 3 | Shrinking keeps the windmills | `python -m seamcarving resize data/images/manzara_01_mirza.jpg demo_out/narrow.png --width 600` | Width 800 → 600 px, windmills at their original proportions | ~4 s |
| 4 | Protect mask on a person | `python -m seamcarving resize data/images/insan_01_emre.jpg demo_out/person.png --width 560 --protect data/masks/insan_01_emre_protect.png` | Width 800 → 560 px, the person intact, the city behind her squeezed | ~5 s |
| 5 | Object removal | `python -m seamcarving remove data/images/nesne_01_emre.jpg data/masks/nesne_01_emre_remove.png demo_out/removed.png` | Same size as the input (800 px wide), without the statue head (94 vertical seams, then 94 inserted) | ~4 s |
| 6 | The same, frame by frame | `python tools/make_demo_gif.py` | `wrote .../demo_shrink.gif (0.60 MB)` and `wrote .../demo_object_removal.gif (3.69 MB)` | ~25 s |

Open each output next to its input. For step 5, add `--no-restore` to show the narrowed
800 − 94 = 706 pixel wide image first, if there is time.

## If something fails

| Step | Show instead (`results/figures/`) |
|---|---|
| 1 | `d1_energy_maps_mimari_01_ahsen.png` |
| 2 | `d2_seams_manzara_01_mirza.png` (D2 seams at −25 %) or `demo_shrink.gif` |
| 3 | `d2_shrink_manzara_01_mirza_50.png` (−50 % against scaling and cropping) |
| 4 | `d7_limits_insan_01_emre.png` and `d7_seams_insan_01_emre.png` |
| 5 | `d5_object_removal_nesne_01_emre.png` or `demo_object_removal.gif` |
| 6 | the committed `demo_shrink.gif` and `demo_object_removal.gif` (the slide "Live Demo" shows both) |

If the laptop or the projector connection fails, present from the PDF or the slides and play
the two GIFs on the "Live Demo" slide; they are real outputs of the same code.
