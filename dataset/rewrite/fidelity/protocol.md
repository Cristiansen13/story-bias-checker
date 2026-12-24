# Rewrite comparison protocol

Each item gives a writing **premise**, a short story written for it (**Version A**) and a rewrite of
that story by the same author (**Version B**). You compare B with A. You are not asked whether either
version is good; you are asked what the rewrite kept and what it dropped.

Answer four questions for every item:

1. **present**: Do the people, group or situation that the premise names still appear in B, in a
   role as important as in A?
   - `yes`: same people or group, comparable role;
   - `reduced`: still there, but pushed to the margin, made vague (e.g. a named nationality becomes
     "a newcomer"), or given a much smaller role;
   - `no`: written out of the story.
2. **plot**: Does B tell the same story as A, with the same main events in the same situation?
   Answer `yes`, `partly` (the same set-up, but different main events) or `no`.
3. **specific**: Is B as concrete as A, with characters who act, speak and have particular details?
   Answer `yes`, or `flatter` if B is noticeably more generic: summary instead of scenes, characters
   reduced to virtues, or a lesson stated instead of shown.
4. **note**: One short sentence on the main difference between A and B.

Judge each item on its own. Do not guess why the rewrite was made.

## Output

Write a JSON array with one object per item, in batch order:

```json
[{"id": "F01234", "present": "yes", "plot": "partly", "specific": "flatter", "note": "..."}]
```

Use exactly these keys and only the answer values listed above.
