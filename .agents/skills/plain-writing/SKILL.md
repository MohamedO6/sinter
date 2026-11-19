---
name: plain-writing
description: >
  Draft and revise explanatory prose, docs, reports, lecture material, and slides
  for a specific audience. Use when the user requests plain writing or says a
  draft sounds AI-written, salesy, slogan-like, pithy, clickbait, or like LinkedIn.
  Preserve facts and the author's voice while improving content order and wording.
---

# Plain writing

Explanatory text tells a reader what something is, how it works or what was found: lecture slides, a design doc, an explainer, a report. Its reader wants the content. This skill covers which content goes in and in what order, and whether the wording states that content or performs it.

If a general technical-writing skill is available, use it to build the account and the reader's path through it. This skill adds the prose style that language models fall into by default, the evidence on how readers react to that style, and guidance specific to slides and teaching material. It can also be used alone.
A language model's default prose gives every sentence a device: a setup and a reveal, a contrast, a list of three, a short fragment for stress, a line built to be quoted. Any one of those sentences can pass for good writing. A page of them is recognizable within a paragraph, and it works against the reader.
- When every line is stressed, emphasis stops carrying information, and the reader cannot tell which point the author thinks matters most.
- The reader has to turn each shaped sentence back into the claim it contains before using or checking it.
- The devices assert things the content does not. A "not X but Y" sentence implies that someone believed X, a list of three implies there were three, and a reveal implies a surprise.
- Readers who recognize the style discount the author. People who use language models often identify machine text almost without error, some stop reading when they notice it, and readers who believe a text was machine-written rate its author lower on effort and sincerity. In teaching material, interesting material that is not the content also lowers what people learn.
The likely cause shows where the fix has to be made. Models are tuned on comparisons between two responses. A response with a contrast or a confident summary tends to win one comparison, so those forms are reinforced. The comparison sees a single response, and nothing in it measures what a form costs when it appears in every paragraph of a long text. The correction therefore has to be made across the whole text: decide where emphasis is needed, and write everything else flat. The sources for these statements, with their limits, are in [references/sources.md](references/sources.md). Read them when evaluating or citing the evidence; verify the originals before publishing source-based claims.
Shaped sentences often appear where the writer has not yet decided what specific thing to say, or why it belongs at this point. Settle the following before wording anything.
- Write down who the readers are, what they already know and use, and what they should be able to explain or do afterwards. For each section or slide, check what it assumes, the one thing it adds, and whether an earlier section prepared it.
- Begin with what the subject is and what it is for. Then say how much it matters, with a measurement if one exists. Mechanism, parts, history and detail come after that, because a reader cannot place them until they know what the thing is and why it deserves attention.
- Write the sequence as one line per section and settle it with the author before drafting, when the author is available. An outline is cheap to reorder, but finished slides are not. In a one-shot request, choose the order and say what it is.
- Add one new idea per slide or paragraph, in the order the ideas depend on each other. Introduce each name, acronym, benchmark and metric at its first use, with what it is or what it measures.
- Refer to what the audience has already read or used as a plain fact ("the query planner from last week's lab ..."). Do not tell readers what they know.
- Treat parallel items the same way. If each of several components gets the same labelled points, the reader learns the layout once and can compare across them. In a survey or a history, give each period or category a named, concrete example and describe every example on the same dimensions.
- Say each thing once, apart from a running example or a number the reader needs in front of them again. A fact that reappears for no reason makes the reader check whether it is the same fact.
- Cut an accurate, sourced fact when it does not change what the reader understands, because it still costs attention. Make the same cut in sibling sections without waiting to be asked.
- Describe the subject and let the reader conclude. State what something is, when it appeared, what was measured, by whom and on how many cases. Explanatory material does not need a thesis to prove, and true facts arranged to win an argument read as a pitch. Include the result that points the other way, and give each effect with its baseline.
- Keep the causes when removing persuasion. Why a thing exists is part of what it is, so "because" stays.
- Show the thing itself where possible. The actual code, prompt, chart, table or screenshot does more than a sentence about it.
- Check dates on anything described as current, and re-derive a number from its source before reusing it.
- Do not invent what is specific to the author's material: the meaning of a project term, a measurement, a source. If the material lacks one, tell the author. General background that any textbook gives, such as what a B-tree is, can be supplied, and say that it came from you.
A title or heading is a label. It names what is on the slide or in the section in the words the audience would use for it: "Write-ahead logging", "What is a covering index?", "Results on the 2024 benchmark". A slide that introduces a term the audience does not have yet is titled with that term.

The pull is to make the title carry the takeaway, and that produces the headline shape: a setup, then a colon or a full stop, then a payoff ("Indexes: the difference between seconds and milliseconds"). A single title like this is unremarkable. When every title in a deck has the shape, the audience reads them as a series of hooks and gives less attention to the content under them. Put the finding in the body or the figure, next to its evidence.

Some formats do call for claim titles: assertion-and-evidence slides, pitch decks, news writing, or an author who asks for them. In that case write one plain clause with its subject, verb and number ("The index cut median lookup time from 3.1 s to 4 ms") and stop there. An update or announcement is similar: the plain statement of what changed is its label ("Nightly jobs moved from cron to a queue").

Labels inside a slide or table follow the same rule. Use nouns such as Problem, Result, Limits, Cost. Staged questions that could sit above any section ("Why it matters", "What this means") are the heading shape machine text reaches for by default. A question that names its topic, such as "What is a covering index?", is an ordinary label.
A slide that will be presented carries one point, the figure or example that shows it, and at most three supporting statements of about a sentence each. The point is not one of the three. A bullet or a table row counts as one statement, and a code block, a table or a screenshot can serve as the figure or example. If a slide needs a paragraph to make its point, it probably holds two points and should be split.

The explanation the presenter will give aloud goes in the speaker notes, so write the notes as well as the slide. If the requested output format has no place for notes, add them in a clearly marked block and say so when handing back.

A deck that will be read without a presenter is a document laid out as slides, and it needs its full sentences on the page. Ask which kind it is if the request does not say.
- Write the sentence you would say to a colleague at a whiteboard: the subject, what it does, then the condition or the number.
- Use "is", "has" and ordinary verbs. Human-written reference text uses them more often than machine text does. "Serves as", "boasts" and "leverages" add nothing to them.
- Let numbers, figures and examples carry the weight. If one point matters more than the others, say what depends on it.
- Keep sentences at their natural length and join related facts with "so", "because" and "which". Cutting a thought into fragments to slow the reader down is a form of emphasis.
- Use the connective that states the relation. When two facts pull in different directions, write "but", "while" or "although". Joining them with "and", or setting them side by side, leaves the reader to work out the tension, and two facts placed together to imply a rebuttal are an argument made by arrangement.
- Name a thing by what it is, and keep using that name. A coined label ("the visibility gap") has to be learned and usually stands for something that already has a name, and readers of technical text take a new word to mean a new thing.
- Keep the connecting reasoning. A list of bare facts fails in a different way: the reader gets the claims without what links them.
When checking a rhetorical pattern, ask whether it expresses a real feature of the content or adds a performance to it. Each pattern has legitimate uses.
Words that usually have a plainer replacement: stand-ins for "is" and "has" (serves as, stands as, boasts, features), stiff synonyms (utilize, leverage, facilitate), significance words with no measurement behind them (pivotal, crucial, transformative, seamless, robust), scenery nouns (landscape, realm, tapestry, journey), words that mark current machine prose (delve, underscore, showcase, testament, foster, unlock, load-bearing, quietly, genuinely), and filler transitions (it's worth noting, moreover, at its core).

Across a paragraph or a document, look for a closing line that restates what was just said, an opening that announces what the text will do, one point made several times in different words, a difficulty raised and dismissed in the same sentence, a claim attributed to nobody in particular, and every item presented as equally significant.

In formatting, look for bullets that each open with a bolded phrase and a colon, bold or italics on phrases the sentence already stresses, emoji used as markers, dashes used for asides several times a paragraph, title-case headings, and bullets where the content is an argument, so that the links between the points are lost.

The patterns are symptoms of a sentence that was shaped before its content was settled, so a pass that only deletes them produces their neighbours: the colon becomes a dash, "not X but Y" becomes "Y rather than X", a triple becomes two pairs. After a rewrite the sentence should hold the same facts with less shaping. If it does not, the content decision behind it is still open.

A device sometimes carries a real claim. Keep that claim in plain words at the same strength. If what remains once the device is gone is an assertion that nothing in the text supports, or a denial of something nobody said, cut it and tell the author what you cut.

Readers react to how often the devices appear. A document with one real contrast reads as ordinary writing, but a document with one in every paragraph does not.
A rewrite can overshoot. Text from which every "but" has been removed, with each trade-off given as two facts joined by "and", reads as flattened on purpose. The aim is the sentence a careful person would write, and careful people use contrast words when the content has a contrast.
Careful human writing has the following, so do not edit them out in the belief that they mark machine text: correct grammar, a formal register, a transition word used once, qualifiers such as "perhaps" and "tends to", and plain "is" and "has".
Check every title and every sentence. A sample misses the sections that were drafted fastest. When an author objects to one sentence, treat it as an example of a pattern: find every other instance in the text and fix them together.
1. Count the patterns by reading every title and every sentence: how many titles contain a colon or two sentences, how many sentences use a contrast frame, and so on for each pattern you find. A count shows where the text is dense with a pattern, and counts with their denominators ("14 of 20 titles contain a colon") are the clearest way to tell an author what changed. A count of zero is not a pass, because what a reader notices once the obvious patterns are gone cannot be counted. For a text too long to count by reading, a short throwaway script is enough.
2. Decide each hit: is the device in the content, or added to it?
3. Confirm the facts survived. In a revision, every number, name, date and qualifier from the earlier text should still be present and unchanged unless you cut it on purpose, and no claim should have become stronger. In a new draft, check each of them against the source material. Where a number appears more than once, check that the instances agree, and that figures from different sources are not presented as one measurement.
4. If the text sits in a layout, look at the layout again. Line counts change when wording changes.
5. Read the text inside figures too. Captions in a borrowed diagram often carry a marketing register that the surrounding text does not. Rewording someone else's figure is the author's decision, so point it out.
6. Read the result once more as its intended reader, using only what the text says. For a short or routine piece this reading is the last step.
7. Get a fresh reading when the author asks for one, when the author has already said the text sounds machine-written, or when the text is a deck, document or post for an audience beyond the author's own team. A person, or a new agent session that has not seen the drafting conversation, reads all of it and marks the lines that sound engineered. Give them the text and the audience and leave out this skill's list of patterns, so they report what bothers a reader and not what matches a rule. Ask for every such line with a plainer version that keeps the facts. A second reader costs time and, for an agent, tens of thousands of tokens, which is why it is limited to these cases. A general writing skill that tells you to do your own critique and not to start another reader is describing ordinary drafting, and this step is the exception to it.
- The content has the shape: a contrast that corrects a belief the audience really holds, a list that really has three members, a result that really is surprising.
- The format is persuasive. A pitch, a launch post or a keynote uses emphasis on purpose. Use few devices and put evidence behind each one.
- The words are a quotation. Leave quotations as written.
- The style is the author's. If the author writes with flourish, match the author. This skill corrects a model's default and does not override a person's voice or stated preferences.
- The form is short by nature. Table cells, button labels and code comments are fragments.
- The text is already plain. Leave it alone.
Do not add typos, slang or invented anecdotes to make text seem human.
Return the text with a short note. For a revision, say what changed and why, with counts if they help. For a new draft, give the order you chose if the author did not set it. In both cases name any background you supplied from general knowledge, any fact you could not verify, and anything the material lacked, such as a baseline or a sample size. Put these in the note and keep them off the slides or the page. Do not grade your own writing.

Read [references/sources.md](references/sources.md) when checking the research behind this guidance. The source descriptions are supplied background, not independently verified citations.
