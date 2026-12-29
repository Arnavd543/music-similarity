# Draft: faculty advisor email

Personalize the bracketed parts. Target professors in Music + CS/Information
Science (music cognition, MIR, HCI-audio). Keep it short — the demo link does
the selling.

---

**Subject:** Undergrad seeking faculty advisor / IRB sponsor for controllable music-similarity research (ISMIR 2027)

Dear Professor [NAME],

I'm Arnav Dangre, an undergraduate at Cornell [college/major, year]. I've
built a controllable multi-axis music-similarity search system — it separates
songs into stems (Demucs), learns disentangled embeddings for rhythm, melody,
timbre, and vocals on top of frozen MERT features plus a Whisper/GTE lyric
axis, and lets users weight those axes (with online Bradley–Terry
personalization) over Qdrant. It's deployed and public: [DEMO URL], code +
evaluation results: https://github.com/Arnavd543/music-similarity.

I'm now finalizing the research component for ISMIR 2027 (London; abstract
March 9, paper March 16). Recent work has moved quickly here: MERIT
(arXiv:2605.27346) trains MERT aspect heads on AI-generated triplets, and
MATCHA (arXiv:2609.00987) introduced 300 expert-annotated cover/plagiarism
triplets showing only partial alignment between computational metrics and human
perception. My paper complements both by building a graded, real-stem
cross-factor hard-negative diagnostic benchmark (MUSDB18-HQ + MoisesDB, where
positives and negatives both share literal anchor stems to remove the
same-recording shortcut), comparing stem-pooled heads against MERIT and CLAP on
both controlled swaps and zero-shot MATCHA human judgments, and analyzing stem
entanglement trade-offs.

I'd also like to run a lightweight, minimal-risk online human study (25–40
adult volunteers rating 30-second music clip pairs / slider relevance; no
sensitive data, no deception, no minors — IRB exempt category 3). Since Cornell
requires a faculty PI to submit the exemption request, would you be willing to
advise on the study design and sponsor the protocol? I've drafted the protocol
description (attached) to keep overhead minimal.

Happy to stop by office hours or send more detail.

Thank you,
Arnav Dangre
aad256@cornell.edu
[program, year]
