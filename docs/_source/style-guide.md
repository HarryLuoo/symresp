# Style guide for symresp-docs

This guide fixes the form of every page of `docs/symresp-docs.html`: the kinds of page, the headings of each kind, the visual elements, the voice and the vocabulary.

**The first rule is to repeat nothing.** A sentence, a heading, a visual element, a title or a file appears only if it carries information that the reader does not already have on the page or one link away. The rule removes repetition; it never shortens a unit of information. A definition, an equation, a step or a table row stays whole.

## 1. The kinds of page

We follow Diátaxis (diataxis.fr): a page is one of four kinds and does one job. The site holds the first three; the fourth, explanation, is the physics guide `study/symresp-paper/symresp_physics_guide.pdf`, which the entry page links.

| kind | reader | holds | does not hold | title |
|---|---|---|---|---|
| tutorial | learns by doing | steps that work every time, each with a result the reader sees | derivations, options, discussion | the material and the two ends of the run |
| how-to guide | knows the tool, has a goal | the actions that reach the goal | teaching, physics | "How to …" |
| reference | looks up a fact while working | exact, complete facts | derivations, instructions | the name of the function, program or object |
| explanation | studies, away from the tool | the physics and the reasons | calls, steps | the physics guide (PDF) |

The entry page, which shows the map of the calculation, is the one page outside the four kinds.

The menu groups the pages by kind, and the form of the title shows the kind, so a page carries no label for its kind. A page that needs content of another kind links to it at the point of need. No page has a section of links ("See also", "Next steps"): the inline links and the menu already give them.

## 2. The parts of a page, in order

| page | parts | form taken from |
|---|---|---|
| tutorial | opening; Before you begin; numbered steps; What we supplied by hand | the RuO₂ lesson; The Good Docs Project's tutorial template without its Background, Summary and Next steps |
| how-to guide | opening; Before you begin, only when something must exist first; numbered steps | The Good Docs Project's how-to template without its See also |
| reference: function, program | one-sentence summary; on a program page a list of its version, its location, the function that calls it and the documents that describe it; Physics; Parameters; Returns; Example; Check; Limits | numpydoc, with Physics, Check and Limits added |
| reference: object | one-sentence summary; Attributes; Example | the numpydoc standard for a class |
| reference: table page | one-sentence summary; the table | Conventions: quantity, our convention, where it matters, source. Validation cases: case, source and page, what must agree, status |
| entry page | opening; the map | the existing map |

What each part holds:

- **Opening.** One to three sentences: what the page gives the reader. On a tutorial it also says which inputs a person supplies.
- **A step** (tutorial, how-to). One or two sentences, the call, the output, and one bullet per printed item that says what the item is.
- **What we supplied by hand** (tutorial). The inputs that the tool did not choose.
- **Physics** (reference). The formula or condition that defines the output, each symbol named, with its citation. No derivation.
- **Parameters, Returns, Attributes** (reference). Per item: name, type and shape, unit, meaning.
- **Example** (reference). One call that runs with the variables of the tutorial; the infobox links to the tutorial step that defines them. A check of the printed output by hand may follow the call; the derivation of the method does not. On a program page: the smallest input and output that the program's authors print.
- **Check** (reference). A test with a known answer and the source of that answer. On a program page: the printed results that we must reproduce, each with its status.
- **Limits** (reference). What the function or program does not do, does not check, or leaves to us.
- **A section of an explanation.** A statement first, in a statement block when later text uses it, and its derivation directly beneath.
- **Sources** (explanation). Each source once, in full.

The text of a function page or an object page is the comment block of that function or class in `code/symresp/`. Every other page is one Markdown file in the folder of its kind: `docs/_source/tutorial/`, `how-to/` or `reference/`. Section 6 says how a page is typed.

## 3. Visual elements

Each element has one look on every page.

| element | look | where |
|---|---|---|
| heading | title, and section headings with a maroon rule | every page |
| step number | "Step n" above the heading of a step | tutorial, how-to |
| code block | grey, solid rule at the left | tutorial, how-to, reference |
| output | dashed rule at the left, the word "output" | under a code block |
| table | ruled, bold header | every page |
| signature | the call with its arguments, under the title | function page |
| infobox | pale yellow, under the summary: stage, callers, callees, source file; on an object page, the functions that produce and use it | function page, object page |
| statement block | pale yellow, with a label | explanation |
| derivation | folded beneath its statement; opens on a click | explanation |
| map | the chain as boxes and arrows | the entry page |

Three things are plain text, with no element of their own:

- **Citation.** After the claim: (Zhang et al. 2022, p. 8, Eq. (13)). A statement of ours ends with (ours).
- **Status.** One of three words, in a table column or on the map. *Supported*: a stored run uses it. *Experimental*: the code exists, and no stored run uses it on the input it is meant for. *Not implemented*: no code. A validation case is *done*, with the file that holds the run, or *not run*.
- **Links.** A function name in `code` links to its page. Any other link is the title of the page it opens.

Mathematics is drawn when the page is built. Every Python block runs when the page is built, and the build stops if a block fails.

## 4. Voice

The voice follows `taste.md` in `.claude/skills/html-notes/`. Five of its rules change with the kind of page; every other rule applies to every page as written.

| rule of taste.md | tutorial | how-to | reference | explanation |
|---|---|---|---|---|
| §1 the actual actor is the subject | "we" | a step is a command ("Run …"), since the reader acts | the function or program is the subject; a list item may be a phrase without a verb | "we" for our derivations, authors by name |
| §2 define each term at first use | applies | a link in place of a definition | the symbol is named, without motivation | applies |
| §2 physics serves the code | one or two sentences per step | no physics; a link | the defining formula only | does not apply: the page has no code |
| §3 the derivation as one block | no derivation | no derivation | no derivation; a link | applies |
| §4 before a table, say what we compare; after it, what matters | applies | applies | does not apply: the summary sentence and the header of the table are enough | applies |

One exception to §4 of taste.md, which keeps errata of a source out of our writing: the difference from Roig et al.'s Fig. 6 is stated in the tutorial and in Validation cases because Harry asked for it.

## 5. Vocabulary

A page uses the term in the first column and no other word for the same thing. Each term is the one that the field or the named source uses.

| term | meaning | the term comes from |
|---|---|---|
| symmetry operation | a rotation or reflection with a translation, with or without time reversal, that maps the crystal onto itself | crystallography; spglib |
| magnetic space group | the set of all symmetry operations of a crystal with its magnetic moments | crystallography; spglib |
| orbit | the set of atoms that the symmetry operations map onto each other | crystallography ("crystallographic orbit"); MagneticTB asks for one atom of each orbit under the option name `wyckoffposition` |
| orbital | an atomic orbital on one atom; with spin, a spin-up and a spin-down copy | quantum mechanics; MagneticTB ("basis functions") |
| state | one row of the matrix of the model: an orbital, or with spin one of its two copies | quantum mechanics |
| tight-binding model | the Hamiltonian written with hopping amplitudes between orbitals | solid-state physics; the MagneticTB paper |
| hopping amplitude, on-site energy | the matrix element of the Hamiltonian between two orbitals; between an orbital and itself | solid-state physics |
| parameter | a number in the tight-binding model that symmetry leaves free | the MagneticTB paper |
| n-th neighbours | the pairs of atoms at the n-th shortest distance | the MagneticTB paper |
| Wannier centre | the position of an orbital in a Wannier90 model | Wannier90 (`_centres.xyz`) |
| response tensor | the coefficients that relate a response to an applied field | linear-response theory |
| anomalous Hall conductivity, Berry curvature | as in [Conventions](#reference-conventions) | WannierBerri; Roig et al. 2024 |
| validation case | a printed result that the tool must reproduce | verification and validation of scientific software |
| stage | one of the five parts of the calculation, from the structure file to the response | the existing map |

## 6. How a page is typed

| what | how |
|---|---|
| title and sections | `# Title` on the first line, then the opening; `## Heading` for each section; `## 1. Heading` for step 1 of a tutorial or a how-to guide |
| mathematics | `$…$` in a line; `$$…$$` on lines of its own for a display |
| a call that the build runs | a fenced block that opens with ```` ```python ````. All Python blocks of all pages run in one session, the tutorial's first, from the folder `resources/symresp-runs/`; a later page may use the tutorial's variables |
| text shown as code and not run | a fenced block with any other word: ```` ```sh ````, ```` ```text ````, ```` ```json ```` |
| statement block | a line `::: statement Statement 1 (name)`, the text, a line `:::` |
| derivation | directly after its statement block: a line `::: derivation`, the text, a line `:::` |
| table | a Markdown table with a header row |
| link to a page | `[title of the page](#id)`; the id is the kind and the file name: `#tutorial-ruo2`, `#how-to-install`, `#reference-magnetictb`, `#reference-conventions` |
| link to a function or an object | its name in backticks, `allowed_tensors` or `sr.allowed_tensors`; the build adds the link |
| citation | plain text after the claim, as in Section 3 |
| object page | the comment block of the class: one sentence, then `## Attributes`, then `## Example` |
