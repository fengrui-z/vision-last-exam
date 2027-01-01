# Reproducing the sculpture pairs

The submitted PNGs come directly from Vision Hard-Bench v7, coral_chiral_01.
The original manifest omitted the scene seed. Seed 17101 reproduces the
geometry and camera alignment of all sixteen views. The original generator
is split into scene sampling (geometry.py) and rendering (render.py).

Run `python audit.py` here with NumPy and Pillow. For each pair it prints
the relative transform B Aᵀ rounded to six decimals, the label, determinant
and three silhouette intersection-over-union scores. The reference solution
uses these transforms to compute the sign without loading the generator.

The audit casts a ray at every eighth pixel along each axis and compares
the predicted silhouette to the warm foreground (red > blue) in the PNG.
The first two scores check A and B. The third uses B with the local x axis
reversed and the same pose and camera. This control checks registration
at that pose. Other poses are outside its scope. The approximate symmetry
filter in geometry.py compares 60 centerline samples with their reflections
under 72 rotations. Neither test establishes uniqueness over all poses.

To render fresh images, also install PyTorch and run `python render.py`
here. It uses CUDA if available and writes to a local coral_chiral folder.
Floating-point operations and film grain may differ across devices.
Only the original PNGs are copied into the solver environment.
