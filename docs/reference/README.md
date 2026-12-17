# Cat reference

- `cat-anatomy-dossier.md`: the research dossier on cat anatomy and locomotion. Each fact carries a confidence tag: **[M]** measured in a cited study, **[D]** derived from measurements, **[E]** estimated.
- `cat-reference-gen.py`: generates the JSON below from the dossier's numbers.
- `../../assets/reference/cat-reference.json`: the machine-readable reference (bones, rest pose, joint range of motion, gaits, jump, landing, righting, turning, tail, the 31-body segment table `anatomy31`, the Hill-type muscle-tendon table `hill` (with the papers it could not read in `hill.not_read`), body shape of the skin, and 78 numeric `checks` (the 31-body anatomy and hill ones, jump, landing and righting ones are NOT_SCORED until a scene measures them; the hill model's torque and tendon checks test it against its own [E] curves)). `src/reference.rs` embeds and parses it.
- `catsim-feel-audit.md`: the root-cause audit of the game's feel, which the reference-driven milestone follows.

Regenerate the JSON with:

    python3 docs/reference/cat-reference-gen.py assets/reference/cat-reference.json
