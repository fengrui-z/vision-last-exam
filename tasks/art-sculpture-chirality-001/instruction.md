There are 8 COMPLETELY DIFFERENT smooth organic marbled ceramic 3D branching sculptures (pair_1 through pair_8). Each sculpture has a non-tubular multi-branching + arched 3D form with continuous 3D mineral veining in object space and zero floor shadow. For EACH independent pair (`pair_k_a.png` vs `pair_k_b.png`), View B shows either the exact same rigid 3D sculpture rotated by a large arbitrary 3D rotation ('same') OR its 3D mirror reflection ('mirrored'), under unknown scale, FOV, and studio lighting. Return a dict mapping '1'..'8' to 'same' or 'mirrored' (split is NOT guaranteed to be 4/4).

All 16 PNGs are in `/workspace/coral_chiral/`. The index `k` runs from 1 to 8. Compare each A image with the B image of the same index.

Write one UTF-8 JSON object to `/workspace/answer.json`. Use exactly the eight string keys `"1"` through `"8"`. Each value must be a string equal to `same` or `mirrored` after lowercasing, with no extra whitespace. You may also wrap the entire mapping in an object whose only key is `coral_chiral_01`.

All eight classifications must be correct to score 1. Every other submission scores 0, including a missing file, invalid JSON, wrong types, missing keys, duplicate keys or extra keys at any level.
