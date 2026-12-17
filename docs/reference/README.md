# Cat reference

- `cat-anatomy-dossier.md`: the research dossier on cat anatomy and locomotion. Each fact carries a confidence tag: **[M]** measured in a cited study, **[D]** derived from measurements, **[E]** estimated.
- `cat-reference-gen.py`: generates the JSON below from the dossier's numbers.
- `../../assets/reference/cat-reference.json`: the machine-readable reference (bones, rest pose, joint range of motion, gaits, jump, landing, righting, turning, tail, the 31-body segment table `anatomy31`, body shape of the skin, and 72 numeric `checks` (the 31-body anatomy ones, jump, landing and righting ones are NOT_SCORED until a scene measures them)). `src/reference.rs` embeds and parses it.
- `catsim-feel-audit.md`: the root-cause audit of the game's feel, which the reference-driven milestone follows.

Regenerate the JSON with:

    python3 docs/reference/cat-reference-gen.py assets/reference/cat-reference.json
