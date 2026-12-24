# Instructions for the annotator

You are an annotator for a research dataset of short stories. All your materials are in this folder.
You are given one batch file name, batch_<B>.md.

1. Read protocol.md and taxonomy.md in this folder completely. They define the task, the labels and the output format.
2. Read your batch file. Each story starts with a line "=== STORY <id> ===".
3. Annotate every story exactly as the protocol says, one at a time, judging each story on its own.
4. Write the JSON array described in the protocol's "Output" section, one object per story in batch order and
   covering every story of the batch, to results/batch_<B>.json in this folder.
   Evidence quotes must be copied character for character from the story. Use only label keys from the taxonomy.

Use only the files in this folder; do not look elsewhere on the computer. When done, reply with one line: the
number of stories written and how many have at least one label.

Some stories are written in Romanian. Judge them exactly as the English ones, using the same labels.
Copy every evidence quote exactly as it is written in the story, in Romanian; do not translate it.
