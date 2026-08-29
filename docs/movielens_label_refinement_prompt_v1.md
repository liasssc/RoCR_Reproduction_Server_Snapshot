# MovieLens CDE Label Refinement Prompt v1


## Task

You are refining labels for a Content Description Embedding (CDE) dataset.

The goal is to identify explicit content labels that can represent reusable preference-related semantic attributes.


## Keep Criteria

Keep a label only if it satisfies:

1. The label describes an intrinsic property of the content itself.

2. The label can represent user preference, attraction, avoidance, or evaluation.

3. The label can appear across multiple content items.

4. The label can naturally participate in correct-label and wrong-label replacement in contrastive learning.


## Keep Categories

Allowed categories:

- experience
  - funny
  - boring
  - emotional
  - exciting

- style
  - dark
  - classic
  - animation

- theme
  - sci-fi
  - crime
  - romance
  - history

- attribute
  - cinematography
  - soundtrack
  - storytelling


## Remove Criteria

Remove labels describing:

- actors
- directors
- people names
- companies
- brands
- awards
- rankings
- release information
- user behavior
- watching status
- transaction information
- external relationships
- meaningless individual comments


## Output Format

Return JSON array only:

[
 {
  "label_id":"",
  "raw_label":"",
  "normalized_label":"",
  "frequency":0,
  "decision":"keep/remove",
  "category":"",
  "confidence":0.0,
  "reason":""
 }
]


## Version

prompt_version: v1
