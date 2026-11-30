# Greek verb lemmatisation: how well does spaCy handle irregular verbs?

## Research question
How accurately do spaCy's Greek models (`el_core_news_sm` and `el_core_news_lg`)
lemmatise verb forms, and does accuracy depend on verb type
(regular, stem change, suppletive)?

## Hypothesis
Accuracy is highest for regular verbs and lowest for suppletive verbs
(e.g. τρώω → έφαγα), because suppletive forms share no stem with the lemma.

## Method
- Hand-labelled test set in `data/test_set.csv`: sentence, target word,
  accepted lemma(s), verb type.
- Each model lemmatises the sentence; I compare the lemma of the target word
  to the accepted list.
- Two input conditions: original case vs lowercased.
- Extra metrics: how often the model returns the word unchanged, and how
  often it does not tag the word as a VERB.
- Run with `python evaluate.py`.

## Data
Test sentences and gold lemmas come from the Universal Dependencies Greek
treebanks: UD Greek GUD (CC BY-SA 4.0, fiction) and the test split of
UD Greek GDT (CC BY-NC-SA 3.0, news/wiki/parliament). I used only data that
spaCy's Greek models were not trained on (spaCy lists GDT v2.8 as a source,
so GDT train/dev were excluded).

132 verb forms: 48 regular, 60 stem_change, 24 suppletive. Irregular verbs
were chosen on purpose; only perfective forms were targeted, because that
is where irregular stems appear.

## Results (preliminary: type labels not yet manually verified)
Perfective forms only:

| Model | regular | stem_change | suppletive |
|-------|---------|-------------|------------|
| sm    | 13/26 (50%) | 5/60 (8%) | 8/24 (33%) |
| lg    | 11/26 (42%) | 7/60 (12%) | 8/24 (33%) |

- Irregular stem-change forms are rarely lemmatised correctly; the models
  mostly return the word unchanged.
- The larger model is not better at lemmatisation.
- The suppletive score is driven by λέω/λέγω (7 of 8 correct answers).

## Limitations
- Type labels are assigned per verb, not checked per row.
- Some verbs have very few rows.
- Passive forms accept both -ω and -ομαι lemmas (my assumption).
- Verbs only, one gold lemma convention (the treebanks').
