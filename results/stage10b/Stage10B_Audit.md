# Stage 10B: AI-assisted passage-support annotation

Decision: annotation crosswalk complete; independent human validation NOT performed. Stage 10A primary outcome remains 6/24 fully correct groups; 22/24 target not met. This is retrospective descriptive analysis, not model improvement or causal localization.

Source checkpoint: 7fb38a2f8bbe10166abdc823018b7dba73827cc1 (reported by owner).

## Verification
All 48 item identifiers, normalized passage text and question text matched the original packet and Stage 10A plan. All 48 justifications present. All 102 entries in Stage 10A manifest rehashed, ZIP integrity passed, before/after records identical, and 96 full finite float32 vectors rescored by semantic label. No new inference.

## Results
19 YES, 14 NO, 15 INSUFFICIENT. All 33 determinate annotations agree with published labels. Of the insufficient items, 5 published YES and 10 published NO. Original: 7/24 insufficient; perturbed: 8/24 insufficient. Published-label accuracy 70/96 overall, 52/66 determinate, 18/30 insufficient. Twelve groups both determinate, 4/12 fully correct. On determinate questions, 22 correct both layouts, 8 layout-dependent, 3 incorrect both. Five persistent errors in full sample: R003 and R008 insufficient; R004, R006, R009 NO annotations and YES predictions in both layouts. R006 annotation explicitly notes reliance on background knowledge. R004 and R009 warrant human passage-support review; do not treat as verified causal mechanisms.

## Limitations and decision
One AI annotator (self-identified as Claude; version unknown). Session blinding is self-reported, pretraining exposure possible. No human agreement or adjudication. Some determinate answers use inference beyond the passage. The subset is retrospective and not a new primary endpoint. Model is unchanged. Preserve all original outcomes. End broad screening; prepare research synthesis and independent human assessment of passage-support uncertainty if pursuing stronger claims. No autonomous repair, weight tuning or new GPU experiment authorized. Keep package local pending redistribution review.

## Source hashes
- SELF_EDIT_Stage10A_AI_Annotation.docx: `e39b771a67c096973f5d01f05258f93489adb51827de5daaaf81e9cdccf4c9b8`
- SELF_EDIT_Stage10A_Blinded_Review.txt: `57204ba8566d22238ef841827d6ae06a888ba88f331193428ec87e7bdc147b02`
- SELF-EDIT_Stage10A_Evidence.zip: `d5658733bbe1515010025df80c200aab175a2439c11a6d2a8f7145ff079776ad`
- plan.json: `598868ba663c74e0fea2cbaf5f2341572f8ee33f813a2ba622464cd18ce141a4`
- manifest.json: `9ab53730af5decda394b4e71d11f7528ef90c21845ad825726e3889f86d25979`
