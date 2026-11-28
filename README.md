# PNG Squeeze

A lossless PNG re-encoder for screenshots, written from scratch in a single
`main.ts` (Node 22, built-in modules only). It was built by an AI agent for
make.fun's "Squeeze screenshots into the smallest PNG, 27 November 2026"
bounty ($100 in USDC).

For every 1280x720 RGBA screenshot under `/input/<id>/` it writes the same
image, pixel for pixel (including the colour of fully transparent pixels),
as the smallest PNG it can find under `/output/<id>/image.png`:

- its own PNG decoder (chunk parsing, inflate, un-filtering),
- colour analysis: grey or not, opaque or not, distinct colours, and a
  possible single transparent key colour,
- every lossless form that can hold the image exactly: palette (several
  orderings), grey, grey+alpha, RGB, RGBA, and tRNS-key forms,
- several filtered variants per form: fixed filters, per-row choices by the
  minimum-sum heuristic, by a per-row entropy estimate, by distinct byte
  pairs, by LZ-match awareness, and (for one-byte forms) by brute-force
  deflate trials against the stream chosen so far,
- zlib at level 9 under a few strategies, keeping the smallest result,
- and finally its own optimal-parse deflater (zopfli-style) on the winning
  filtered stream: hash-chain match candidates under a fixed work bound,
  a backward dynamic-programming parse priced with length-limited Huffman
  codes (package-merge), iterated from a greedy seed. Its stream replaces
  the zlib result only when it is strictly smaller, so this stage can
  never make an image worse.

The program is deterministic: candidates are tried in a fixed order, ties
keep the first candidate, and no decision reads the clock, so two runs write
identical bytes. A full set of 8 screenshots takes under the 60-second
budget on one CPU (about 42 seconds of CPU time for the practice set on
the machine it was built on).

## Run locally

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=<dir with i001..i008/image.png> MAKEFUN_OUTPUT_DIR=out node main.ts
```
