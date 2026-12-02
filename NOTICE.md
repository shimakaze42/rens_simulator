# Third-party material

The source code in this repository is MIT (see [LICENSE](LICENSE)). The items
below are not, and the MIT grant does not extend to them.

## Depth Pro 2 (Apple)

- **Weights**: `apple/DepthPro2-{S,B,L,H}` and `apple/DepthPro2-focal`, downloaded at
  runtime from the Hugging Face Hub (B is the default without a GPU).
- **Package**: <https://github.com/apple-aiml-research/ml-depth-pro-2>, installed
  from source by the setup steps in the README.

Both are released under the
[Apple Machine Learning Research Model Licence](https://github.com/apple-aiml-research/ml-depth-pro-2/blob/main/LICENSE_MODEL),
which permits **non-commercial scientific research and academic development
only**. Nothing here grants rights to the weights or to that package, and
running this app commercially would need a separate licence from Apple.

## Sample image

The upstream project ships Apple's example photo (`static/sample.jpg`) and renders
made from it. They are research-use material and are **not** included in this
repository; the "Try a sample" button has been removed.

## Measurements

The optical-vignetting and light-falloff numbers in `docs/LENS_MODEL.md` were
measured from test images published in Phillip Reeve's review of the
Leica Noctilux-M 50mm f/0.95 ASPH
(<https://phillipreeve.net/blog/review-leica-50mm-0-95-noctilux-m-asph/>).
Only the derived numbers are used; none of the images are included.
