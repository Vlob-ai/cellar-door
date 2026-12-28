# Sources and rights

The MIT license covers original project contributions. The underlying public-domain works are outside that grant. Public-domain status below is for the United States. Check local law where you distribute.

## Public-domain passages

Each entry in bucket1.json carries its own attribution. The reference distribution uses these editions from Project Gutenberg.

| Passage numbers | Work |
|---|---|
| 1 to 10 | Virginia Woolf, [Mrs. Dalloway](https://www.gutenberg.org/ebooks/71865), 1925 |
| 11 to 18 | Katherine Mansfield, [The Garden Party and Other Stories](https://www.gutenberg.org/ebooks/1429), 1922 |
| 19 to 25 | Jean Toomer, [Cane](https://www.gutenberg.org/ebooks/60093), 1923 |

Two brief literary anchors in frozen/dev.json also fall outside the MIT grant.

- DEV-B4d-A01 is from John Donne, A Hymn to God the Father.
- DEV-B4d-A02 is from William Shakespeare, Romeo and Juliet, Act III, scene 1, Mercutio.

For the `CD-PD26-750` blind-comparison validation corpus documented in `cpb_v2/README.md` (an evaluation test piece for how language models flatten prose cadence during retelling and how that transformation is detected), public-domain Library of Congress material (`Chronicling America` and `Free to Use and Reuse` digital collections) was used for the nonfiction arm alongside pre-2018 public-domain fiction. Raw corpus excerpts are omitted from this distribution.

## Traditional material and new fixtures

The short Peter Piper, seashells and woodchuck fragments in `cpb_scorers.py` are traditional tongue twisters used to detect stock wording. Familiar folk jokes in Dev are included as recognition probes. The project claims no exclusive rights to those expressions.

The twelve items in `fixtures/layered12.json` and the synthetic docent, engineer and critic records are release examples. The separate v1.2 sentinel essays are project fixtures. The attributed reference passages above remain outside the project license.

## Research references

The synonym substitution diagnostic draws on the method of [Pun Unintended](https://aclanthology.org/2025.emnlp-main.1419/) and its PunBreak benchmark. The eight scored foils and paired intact controls were written for this release. No upstream dataset is bundled. Only the altered text is presented to the subject.

## External resources

Obtain CMUdict, g2p_en, SUBTLEX-US, Brysbaert concreteness norms, WordNet, USF free association norms, GloVe, MiniLM, inference binaries and base model weights separately under their own terms. The asset manifest lists checksums. The optional vector preparation utility downloads a Stanford archive prefix only when explicitly run.
