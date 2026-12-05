# Kipling's "If—": how it became a kids' song and video

*A step-by-step walkthrough, from a grown men's poem to a song and a picture book video for girls about 7 to 14. Words, analysis and pictures by EngrStudent and Grok.*

This repo shows the whole path in seven steps, with code you can run for steps 2 to 5:

| # | Step | Where |
|---|---|---|
| 1 | The poem | [below](#1-the-poem) · `data/poem.txt` |
| 2 | Split into clauses | `pipeline.py`, `walkthrough.ipynb` |
| 3 | Embeddings and a loss-kernel stand-in | same |
| 4 | The network graph | `figures/clause_graph.svg` |
| 5 | Louvain clustering into five colors | `figures/clusters.svg`, `data/cluster_table.md` |
| 6 | Translation: grown-man meaning → kid meaning → song line → scene | [below](#6-translation-adult-meaning--kid-meaning--song--scene) · `stills/` |
| 7 | From song to video | [below](#7-from-song-to-video) |

**The one-sentence version.** We let a language model tell us which of Kipling's 32 lines "feel alike", found five natural groups, read what each group is about, and wrote one small kid-sized song unit for each, then turned each unit into a scene.


## Watch and listen

- Video: [Kipling_if](https://youtu.be/322enjxkCVE) (about 5 minutes 40 seconds)
- Song: [Kipling_if on Suno](https://suno.com/song/8d7d3682-855e-41d4-b474-18649ee4a388)

The song was made with [Suno](https://suno.com). The pictures were drawn with an image generator, then split into layers and moved as paper cut-outs by code.


## Run it

```bash
python -m venv venv && . venv/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python pipeline.py --verify --stability     # builds data/ and figures/, then checks against reference/
jupyter notebook walkthrough.ipynb           # the same steps, narrated, with figures inline
```
The first run downloads a small model (`sentence-transformers/all-MiniLM-L6-v2`, about 90 MB; revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` was used). After that it runs offline in a few seconds on a laptop CPU. `--verify` exits with an error if the five groups ever stop matching the original analysis stored in `reference/`.

---

## 1. The poem

Rudyard Kipling's "If—" (1910) is in the public domain. It is 32 lines, one very long sentence of conditions ("If you can… if you can… ") that ends: *"Yours is the Earth and everything that's in it, / And—which is more—you'll be a Man, my son!"*

It is advice from one generation of men to the next: stay calm under blame, don't be ruled by praise or loss, keep going when you're spent. The full text is in [`data/poem.txt`](data/poem.txt).

**The problem.** The message is lovely and the packaging is wrong for a girl of 7 (or 14): kings, winnings, pitch-and-toss, "be a Man". We wanted to keep what the poem *teaches* and change everything about how it is *said*. To do that without just guessing, we first asked: **what are the poem's actual ideas, and how do its lines group together?**

## 2. Split the poem into clauses

We cut the poem into its 32 printed lines and treat each as a "clause", the thing we compare. Lines are not always whole thoughts (line 2 only makes sense after line 1), but they are a clean, repeatable unit. Code: `load_clauses()`.

## 3. Embeddings, and the "loss kernel" stand-in

*Plain words for a curious adult.*

- **Embedding.** A small language model reads each line and returns 384 numbers. Think of it as a pin on a map of meaning: lines that say similar things land near each other. The model reads each line alone, so it is good at topic and wording, weaker at Kipling's argument across lines.
- **Cosine similarity.** For two pins, ask how closely the arrows from the origin point the same way: 1 = identical, 0 = unrelated. Between different lines of the poem it ranges from about −0.02 to 0.52 (average 0.20), so no two lines are near-duplicates. The most alike pair is lines 19 and 20 ("And lose, and start again…" / "And never breathe a word about your loss").
- **Temperature.** Raw similarities all look about the same, so we sharpen them with a *temperature* (0.5 here) and normalise each row. Low temperature: only close neighbours matter. High: everything counts a little.

**What is the *loss kernel*, and why is this only a stand-in?** The [Loss Kernel](https://arxiv.org/abs/2509.26537) (Adam, Furman, Hoogland, 2025) is a way to ask a *trained neural network* which of its examples it treats as "the same kind of thing". You nudge the network's internal settings a little, in ways that don't hurt it, many times over; each time you record how much the network's error on every example moves. Two examples whose errors rise and fall together are tied together in the network's eyes. That table of "moves together" is the kernel.

We did **not** run that. There is no trained network and no nudging. We borrowed the *idea*, "similarity as a model sees it, sharpened with a temperature", and used the cheap substitute: sentence-embedding similarity. So everything below is **loss-kernel-inspired**, not a loss-kernel result.

![similarity matrix](figures/kernel_heatmap.svg)

*The matrix of "how alike" every pair of lines is (a line with itself is left blank). On the right the lines are reordered by group: brighter blocks along the diagonal show lines that belong together. The effect is real but modest. The average soft-similarity of two lines in the same group is 0.0316 versus 0.0270 for lines in different groups.*

## 4. The network graph

Each line becomes a **node**. We draw a **link** between two lines only if their similarity is in the strongest 15% of all pairs (the 85th percentile; with all links drawn the picture is a solid ball). That leaves 56 links among 32 lines.

![clause graph](figures/clause_graph.svg)

*Dark lines join lines inside the same group (38 of the 56 links); light ones cross between groups (18).*

## 5. Louvain clustering into five colors

**Louvain** is a community-finding method. Start with every line alone, then keep merging neighbours whenever it makes the groups more tightly linked inside than the graph would predict by chance. We never tell it how many groups; it settled on **five**. (It has a random element, so we fix the seed at 42 to get the same answer every time.)

Louvain only says "group 0, 1, 2…". The color names are the song's five *units*, and matching each group to a unit was a **human reading of what the lines have in common**, not something the code computes:

| Group | Unit | What the lines are about |
|---|---|---|
| 4 | 🟥 RED | community of others; owned by none |
| 1 | 🟦 BLUE | keep going when you're running on empty |
| 0 | 🟨 YELLOW | don't become what hurts you |
| 2 | 🟩 GREEN | build with what's left |
| 3 | 🟧 ORANGE | the crowd's verdict doesn't name you |

![the five clusters](figures/clusters.svg)

The same table in text form is in [`data/cluster_table.md`](data/cluster_table.md).

**Does the code reproduce the original analysis?** Yes. The notebook and `pipeline.py` regenerate the same embeddings (max difference under 1e-9, which is just rounding in the stored copy), the same similarity matrix, and exactly the same five groups of lines with the same group numbers as the original run kept in `reference/`.

**How much should you trust five groups? Less than the picture suggests.** We reran Louvain with 50 different seeds: 9 of 50 gave exactly these five groups; the rest gave 3 to 5 groups, usually close variants (mean adjusted Rand index 0.71 against ours, lowest 0.24). The cores are stable, the edges are soft. Also: 32 lines is a small sample, the model reads lines in isolation, and the 85th-percentile cut and tau = 0.5 were choices. Some lines fit their group's theme loosely (line 1, "keep your head", sits with the "keep going" group; line 32, "be a Man, my son", sits there too, and has no kid-sized translation at all). Read the colors as a **lens that organised the song**, not a measurement of what Kipling meant.

---

## 6. Translation: adult meaning → kid meaning → song → scene

For each color we wrote four things: what Kipling's lines mean for a grown man, what the same idea is in a child's day, a short song unit, and a scene for the video.

**Rules we gave ourselves** (from a short design "bible" we kept):
1. **Same shape as the poem.** Every unit uses Kipling's "If you can…" grammar ("If the rest is really earned, you can sit and watch the sun").
2. **Shrink the stakes, keep the idea.** Kings → a stage. Winnings → tape and blocks. Hatred → someone knocking over your tower.
3. **Ask, don't demand.** Kipling's ending tells you what you'll become. Each unit instead asks a question ("Do you give them back the hurt or breathe, and walk away?") and the singer answers *"Yes, I can try."* Trying is enough.
4. **Warm, never preachy.** No "good job" or scores, no "better/best/improve", and about five good moments for every hard one. A design rule we kept in mind: walking away and telling someone counts as strength, not weakness.
5. **Ages 7 to 14.** The lesson should last for decades, so a second voice, an older girl "farther along", appears at the start ("I can see your light from here") and near the end ("I am made of what you chose").
6. **Order.** The five units are sung GREEN, BLUE, YELLOW, RED, ORANGE, with a short chorus ("Same light, farther along") after BLUE and RED and a big one at the end.

### 🟥 RED

**Kipling's lines in this group:** 3, 4, 24, 28 ("trust yourself when all men doubt you / but make allowance for their doubting too"; "the Will which says: Hold on!"; "all men count with you, but none too much")

**Grown-man meaning.** Be part of a community without being owned by it. Hear the doubt and blame others put on you, own the part that is truly yours, keep the part that is truly yours, and stay on good terms. Don't let anyone, even a friend, be the centre that decides who you are.

**Kid meaning (girls about 7 to 14).** Friends say you did it wrong, and you're sure you did it right. What now? Listen. If some of it is yours, say so. If some of it is yours to keep, keep it. And stay their friend.

**How the translation was done.** The grown-up version is about *men and reputation*. The kid version keeps the same shape (trust yourself, allow for their doubt) but shrinks the stakes to a drawing at a table. Kipling's "all men count with you, but none too much" became "still a friend to them". This unit's wording was settled first and kept unchanged; the other four were shaped to match its form.

<details><summary>The song unit (as sung)</summary>

> Your friends say you did it wrong
> and you're sure you did it right.
> Do you nod and go along
> or stand and hold your light?
> If the wrong is really yours,
> you can hear it, say it's so.
> If the right is really yours,
> you can keep it, not let go.
> Can you hold it, just for now?
> *Yes, I can try.*
> You stay, still a friend to them.
> You don't run and you don't hide.
> Sometimes they look back again
> and know you're on their side.

</details>

**The scene.** Friends gather around a drawing at a low table, one pointing, all kind faces. She kneels at her side of the drawing. Nobody is the villain: the question is what *she* does with the feedback.

![RED scene](stills/red_s46.svg)

### 🟦 BLUE

**Kipling's lines in this group:** 1, 5, 9, 10, 23, 31, 32 ("keep your head"; "wait and not be tired by waiting"; "dream, think, and don't be mastered"; "hold on when there is nothing in you"; "yours is the Earth")

**Grown-man meaning.** Stay present and keep moving when you are empty. Waiting isn't the hard part; becoming worn out, bitter or hopeless is. Don't let a dream or a thought become so big that you stop moving. Giving up hope is a betrayal of yourself.

**Kid meaning (girls about 7 to 14).** It's the end of a long day and your feet are tired. Is it okay to rest? Yes, if the rest is earned. Then: one breath, one more step. Slowly is still going.

**How the translation was done.** Kipling's "hold on when there is nothing in you except the Will" is a heavy thing to ask of a child, so it became *permission*: rest if you've earned it, then "take step one". We removed the pressure and kept the direction.

<details><summary>The song unit (as sung)</summary>

> The sun is low and golden,
> and you've come so far today.
> Do you stop and rest your feet
> or go a little way?
> If the rest is really earned,
> you can sit and watch the sun.
> If the road is really yours,
> you can walk it, take step one.
> Stop and breathe,
> then step again?
> *Yes, I can try.*
> You rest, and when you're ready,
> then you go on, nice and slow.
> Sometimes, lighter, more and more,
> you feel the golden glow.

</details>

**The scene.** A golden-hour road winding over hills; she stands by a rock with tired feet and a long shadow, and the road goes on ahead.

![BLUE scene](stills/blue_s19.svg)

### 🟨 YELLOW

**Kipling's lines in this group:** 2, 6, 7, 8, 12, 13, 15, 19, 20 ("don't deal in lies"; "don't give way to hating"; "treat those two impostors just the same"; "bear to hear the truth you've spoken twisted"; "lose, and start again")

**Grown-man meaning.** Don't become what hurts you. If you are lied about, don't become a liar; if you are hated, don't become a hater; if you lose, begin again and don't complain. Triumph and disaster are both impostors: feelings about what happened, not who you are.

**Kid meaning (girls about 7 to 14).** Someone wrecks the tower you built. Do you give the hurt back, or breathe and walk away? Tell a friend how it felt. Breathe until the mad begins to melt.

**How the translation was done.** This is the biggest translation jump: lies, hate and ruin became *one knocked-over tower*. The rule is the same (don't pass the hurt on), but the kid version adds something the poem lacks: telling a friend how it felt is part of being strong.

<details><summary>The song unit (as sung)</summary>

> And you built a tower tall,
> and a kid just wrecked your day.
> Do you give them back the hurt
> or breathe, and walk away?
> If a friend is really near,
> you can tell them how it felt.
> If your breath is really deep,
> it lets the mad begin to melt.
> Can you try it, just for now?
> *Yes, I can try.*
> You can speak up, soft and kind,
> and you hum a quiet song.
> Sometimes, when it's dinner time,
> you're feeling calm and strong.

</details>

**The scene.** Another child runs past and bumps her block tower; it tips over slowly in pieces. The next shots show the other child sorry and small, and a friend nearby.

![YELLOW scene](stills/yellow_s33.svg)

### 🟩 GREEN

**Kipling's lines in this group:** 16, 18, 21, 22, 27, 30 ("stoop and build 'em up with worn-out tools"; "risk it on one turn"; "force your heart and nerve and sinew to serve your turn"; "sixty seconds' worth of distance run")

**Grown-man meaning.** Build with what's left. When what you gave your life to is broken, you don't need new tools or a fresh start; you stoop and use the worn-out ones, and you spend your effort fully.

**Kid meaning (girls about 7 to 14).** You have a box of tape, a few small pieces and a bold plan. You don't have to start over; you can use the bits you've got, build low and wide, rest, then build with pride. Sometimes sticks can reach the sky.

**How the translation was done.** "Worn-out tools" turned into "bits of tape" and "small bits": the same idea (make do with little), a child's scale. The heavy "force your sinew" became "if your hands are working hard, you can rest, then build."

<details><summary>The song unit (as sung)</summary>

> In a box are bits of tape,
> and a plan that's kind of bold.
> Do you let it fall apart
> or make it stand and hold?
> If the bits are really small,
> you can build it low and wide.
> If your hands are working hard,
> you can rest, then build with pride.
> Can you try a little more?
> *Yes, I can try.*
> You can use the bits you've got,
> and you build it, wall by wall.
> Sometimes, sticks can reach the sky,
> it's strong, and stands up tall.

</details>

**The scene.** A playroom: she kneels on a round rug building a tower of blocks. A window frames the older girl at a distance, quietly there.

![GREEN scene](stills/green_s11.svg)

### 🟧 ORANGE

**Kipling's lines in this group:** 11, 14, 17, 25, 26, 29 ("meet Triumph and Disaster"; "truth twisted by knaves to make a trap for fools"; "talk with crowds and keep your virtue"; "walk with Kings, nor lose the common touch"; "the unforgiving minute")

**Grown-man meaning.** What people say about you, praise or scorn, is not who you are. Stay the same person with a crowd or with kings, and in a winning moment or a losing one.

**Kid meaning (girls about 7 to 14).** When they cheer so loud it feels great, do you change to make them clap, or stay you, loud and clear? And if the room is still, hum a song that's true. Sometimes, when you hold your ground, they start to hum it too.

**How the translation was done.** "Crowds and Kings" became a school-stage kind of crowd. The line we kept as a deliberate exception to a "no clap or audience cue" rule was "make them clap", because it is the clearest kid-sized picture of *approval you could chase*.

<details><summary>The song unit (as sung)</summary>

> When you shine, they cheer so loud,
> and it feels so good to hear.
> Do you change to make them clap
> or stay you, loud and clear?
> If the cheers are really loud,
> you can smile and still be you.
> If the room is really still,
> you can hum a song that's true.
> Can you hum it, soft and low?
> *Yes, I can try.*
> You listen, and you stay you,
> and you keep the song that's true.
> Sometimes, when you hold your ground,
> they start to hum it, too.

</details>

**The scene.** A small stage with red curtains and bunting. She stands alone on the rug and listens, calm.

![ORANGE scene](stills/orange_s64.svg)


### The chorus and the closing
Between units the song returns to one image: **"Same light, farther along."** A lantern glows up the road, held by the older girl who has walked this way before, "so being slow is fine." Near the end she speaks as the future self: *"I am made of what you chose, and the tries you thought were small, they have kept me safe and warm, I saw them, one and all."* The lantern became a small heart-shaped **locket on a chain**; in the video it opens, and the scenes light up one by one inside it.

## 7. From song to video

The song was made with Suno. The pictures were drawn with an image generator, then split into layers and animated as **paper cut-outs moved by code**:

1. **Character sheets first.** Each girl got a reference sheet (turnaround, wardrobe and props, lighting and weather, expressions, with a neutral face) so every drawing looks like the same person. The older girl is the same face as the younger one, taller, with relaxed hair and a teen-age version of the same colors. Neither has a name; we call them *the younger girl* and *the older girl*.

   ![younger girl](stills/character_sheet_younger_girl.svg)
   ![older girl](stills/character_sheet_older_girl.svg)

2. **Drawings, then layers.** Each scene is a generated illustration, split into layers (body, arms, props, background).
3. **Code moves the layers.** Small scripts slide, rotate and bend the layers frame by frame, so it looks like paper puppets. This is free to render and fully repeatable. The catch: bending an arm by code can distort hands, so the fix is *redrawing* in-between hand poses rather than stretching one.
4. **Check, fix, re-render.** We scanned frames for odd hands, replaced those shots, and re-rendered the scenes with the final character sheet.

The finished video has 84 shots and runs about 5 minutes 40 seconds. It is not included here.

---

## Repo map

| Path | What |
|---|---|
| `README.md` | this tour |
| `LICENSE` | CC BY-NC 4.0 (full legal code) |
| `pipeline.py` | steps 2 to 5 as small functions plus a command line |
| `walkthrough.ipynb` | the same steps, narrated, with outputs saved |
| `requirements.txt` | pinned versions |
| `data/` | `poem.txt` (input) and generated `clauses.json`, `summary.json`, `cluster_table.md`, `stability.json`, `verify_report.json` (running the pipeline also writes `embeddings.npy` and `soft_sim_tau0.5.npy`, which are not committed) |
| `figures/` | `clause_graph.svg`, `clusters.svg`, `kernel_heatmap.svg` (running the pipeline also writes PNG copies, not committed) |
| `reference/` | outputs of the original analysis (clauses, summary, embeddings and similarity as CSV), for `--verify` |
| `stills/` | one scene per color and the two character turnarounds (pictures stored as SVG wrappers) |

## Credits and notes
- Poem: Rudyard Kipling, "If—" (1910), public domain.
- Analysis, song, video and this walkthrough: EngrStudent and Grok.
- Embedding model: `all-MiniLM-L6-v2` (sentence-transformers, Apache-2.0). Method inspiration: *The Loss Kernel* (arXiv:2509.26537).

## License

Copyright © 2026 EngrStudent and Grok.

The contents of this repository (text, figures, stills, lyrics, and code) are licensed under [Creative Commons Attribution-NonCommercial 4.0 International](https://creativecommons.org/licenses/by-nc/4.0/) (CC BY-NC 4.0). You may share and adapt the work with credit, but not for commercial use. The full legal text is in [`LICENSE`](LICENSE).

Kipling's "If—" (1910) is in the public domain and is not covered by this license.

The linked [video](https://youtu.be/322enjxkCVE) and [Suno song](https://suno.com/song/8d7d3682-855e-41d4-b474-18649ee4a388) are part of the same project and are also shared under CC BY-NC 4.0.
