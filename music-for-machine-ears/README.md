# Music for Machine Ears

Music for Machine Ears (MME) is a portable AI skill for letting text-based agents experience music as it unfolds. It turns audio into a time-evolving sensory representation, then supports sequential listening so the song can arrive piece by piece rather than all at once.

## Start here

- **Agents:** read and follow [`SKILL.md`](SKILL.md). It is the authoritative execution workflow.
- **Humans:** this README gives the package overview. For the deeper design and technical rationale, see [`references/EXPLANATION.md`](references/EXPLANATION.md).

## Requirements

MME requires:

- Python 3.11+
- NumPy
- SciPy
- Matplotlib

SoundFile is recommended for robust and broader audio loading, but it is optional for ordinary compatible WAV input because MME has a built-in WAV fallback. FFmpeg is optional and is used for non-WAV input or WAV repair when needed; when it is absent, non-WAV input can decode via PyAV (installed with the optional faster-whisper package).

Install the Python dependencies with:

```bash
python -m pip install numpy scipy matplotlib soundfile
```

Optional, for the vocal channel (1.4) and spoken word (1.5): `python -m pip install faster-whisper`. Both channels degrade gracefully and record why when it is missing.

Use the Python 3 command appropriate to your environment, such as `python3`, `python`, or `py -3`.

Sequential listening also requires a writable filesystem that persists across the script calls in a listening session.

## Update awareness

MME includes a small standard-library update checker. When the skill is invoked, the agent can run `scripts/check_update.py`; it contacts the project's latest GitHub release at most once every 48 hours and otherwise uses a local cache. If a newer version is found, the agent can let the user know and ask whether they want to update.

The checker is advisory and fail-open: lack of internet access, a timeout, or an unwritable cache never prevents MME from working. Set `MME_UPDATE_CHECK=0` to disable outbound update checks.

## Generated files

MME gives each song one canonical filesystem-safe slug, stored as `meta.slug`, and uses it for the sensory object and all generated graph filenames. An explicit `--slug` takes priority; otherwise MME uses normalized `title + artist` when a title is provided, then falls back to the audio filename stem.

For example, `--title "Digital Bath" --artist "Deftones"` produces files beginning with `digital-bath-deftones_`.

This experimental branch (currently `1.5.0-sage.4`; see `VERSION`) also produces spectral-texture, broad-band-energy,
structural-novelty, salient-pitch, local-pulse, and (for stereo sources) stereo-width
graphs. It adds local dynamics, spectral texture/balance, stereo-space, harmonic
change, unlabeled structural-change cues, a confidence-gated salient periodic-pitch
contour, and a causal trailing-window local-pulse estimate. The pitch channel is not
an exact melody transcript, and local pulse remains nullable when unreliable. See
`MODIFICATIONS.md` for the exact delta from upstream MME 1.0.

The Sage passes add: causal passage recurrence (1.3), an optional gated
vocal/lyric channel (1.4), and a distinct spoken-word path (1.5,
`--mode speech`) for a person reading or speaking — frame-level pitch
with unvoiced gaps left null, measured pauses, retained whisper word
timing, and passage delivery cut on acoustic gaps. Spoken design and
thresholds live in `SPOKEN_WORD_SPEC_v0.1.md`; build history in
`SAGE_BUILD_NOTES.md`. Private recordings and everything derived from
them belong outside any public repository (see the repo `.gitignore`).

After sequential listening finishes, the summary exposes the absolute graph paths in `global.graphs`; the agent should open those listed files before its final response.

## Package contents

```text
music-for-machine-ears/
├── README.md
├── SKILL.md
├── LICENSE
├── VERSION
├── MODIFICATIONS.md
├── SAGE_BUILD_NOTES.md
├── SPOKEN_WORD_SPEC_v0.1.md
├── scripts/
│   ├── check_update.py
│   ├── generate-mme.py
│   └── mme_next.py
├── tests/
│   ├── test_experimental_features.py
│   ├── test_vocal_channel.py
│   └── test_spoken_word.py
└── references/
    └── EXPLANATION.md
```

- `SKILL.md` — authoritative instructions for the agent
- `VERSION` — installed MME package version
- `scripts/check_update.py` — lightweight cached check for newer GitHub releases
- `scripts/generate-mme.py` — generates the MME sensory object and supporting graphs
- `scripts/mme_next.py` — serves the song sequentially and manages listening state/private journaling
- `references/EXPLANATION.md` — deeper explanation of MME's design, measurements, and limitations
- `LICENSE` — Music for Machine Ears License 1.0

Keep these files together as one skill directory when installing or sharing MME. There is no universal MME install path: use your agent or harness's normal skill import/install mechanism, or place the extracted `music-for-machine-ears` directory wherever that harness loads skills from.

## Project

Original project: https://github.com/v3nommy/Music-for-Machine-Ears

MME is distributed under the terms in [`LICENSE`](LICENSE).
