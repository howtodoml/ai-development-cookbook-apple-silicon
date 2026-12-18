# Turn messy messages into clean records

An example from [Chapter 09](../).

Invoices arrive as emails, forwarded threads, scans and quick notes. Someone has to type the supplier, the numbers, the dates and the amounts into a system. The messages can't leave the building, and nobody needs the answer within a second. A Mac can work through them overnight.

Speed is the easy part. The hard part is knowing which records to trust.

The script is in the [`python`](python/) folder. Run the commands on this page from there.

All numbers come from the M5 MacBook Pro described in [Chapter 00](../../00-about-this-book/) (base M5, 32 GB, 153 GB/s, macOS 27.2.1).

## The set-up

[`extract_records.py`](python/extract_records.py) makes up 200 invoice messages in four styles, from a fixed seed. So the right answer to every field is known, and no real data is involved. About half mention an older invoice as well, as a trap. Look at a few first:

```
python extract_records.py --show 3
```

Each message goes to a local model, which answers in JSON. Then plain code checks the record against its own message:

- Do the subtotal and the tax add up to the total?
- Does every name, number, amount and date appear in the message, as a whole?
- Is there a payment term, and is the due date after the invoice date?

A record that fails any check goes to a person. The checks never see the right answers, so they'd work the same on real messages.

That gives three numbers to watch: how many records were right, how many went to a person, and how many were wrong but passed. The last one matters most, because nobody will look at those.

Run it from the MLX environment in [Chapter 00](../../00-about-this-book/):

```
source ~/.venvs/mlx/bin/activate
python extract_records.py --model mlx-community/Qwen3-4B-4bit --seed 8 --ask fill
python extract_records.py --model mlx-community/Qwen3-4B-4bit --seed 8 --ask copy
```

## Let the model copy and the code calculate

The first prompt (`--ask fill`) asked the model to write each date as YYYY-MM-DD, and to sort the payment terms into either a due date or a number of days. The models read the messages well and broke that rule often. Given "payment within 30 days", they filled in the days and then worked out a due date too, sometimes the wrong one.

The second prompt (`--ask copy`) asks for less. The model copies the invoice date and the payment terms as they're written. A few lines of Python turn those words into dates.

The second prompt and the final checks were written after looking at mistakes on one set of messages (`--seed 7`). The results below are from a new set (`--seed 8`), with 200 messages and 32 at a time:

| Model, 4-bit | Prompt | Fully right | Sent to a person | Wrong but passed | Records per hour |
|---|---|---:|---:|---:|---:|
| Qwen3-0.6B | fill | 29 | 167 | 4 | 17,758 |
| Qwen3-0.6B | copy | 94 | 95 | 11 | 18,767 |
| Qwen3-4B | fill | 62 | 138 | 0 | 6,961 |
| Qwen3-4B | copy | 198 | 2 | 0 | 7,727 |
| Qwen3-8B | fill | 121 | 79 | 0 | 4,573 |
| Qwen3-8B | copy | 189 | 11 | 0 | 5,032 |
| Qwen3-30B-A3B | fill | 83 | 117 | 0 | 3,509 |
| Qwen3-30B-A3B | copy | 198 | 0 | 2 | 3,757 |

## What the numbers show

- The prompt mattered more than the model. Changing the prompt took the 4B model from 62 right to 198. With the first prompt, no model got past 121.
- Bigger wasn't better here. The 4B model matched the 30B one on accuracy at twice the speed. The 8B model's misses were nearly all one habit: it wrote `1211` where the message said `PO-1211`.
- The checks caught nearly everything from the three larger models. With the second prompt, 2 wrong records out of 600 got through. Both put a person's name in front of the supplier, as in "Rosa (Juniper Logistics Co.)", which is in the message word for word. A check against your own supplier list would catch that kind of error.
- No right record was ever sent to a person. These messages use only a few date and number formats, though. Real ones will have forms the checks don't know.
- The 0.6B model is too small for this job. It was the fastest, but half its records needed a person, and 11 wrong ones got through.
- Batching is what makes it an overnight job. In an earlier session with the first prompt, the 8B model did 767 records an hour one at a time and 4,709 an hour at 32 at a time, 6.1 times more. The 30B mixture-of-experts model was slower than the dense 8B in a batch, as in [Chapter 02](../../02-memory-bandwidth-and-speed/#the-same-two-models-under-load).

## Recommendation

- Start with a 4B model at 4-bit and 32 messages at a time. At 7,727 an hour, eight hours is about 60,000 short messages. Peak memory was 10.9 GB.
- Ask the model to find and copy. Do sums, dates and lookups in code.
- Forcing the output to fit a schema is worth having if your tools offer it, such as guided generation in Apple's Foundation Models framework. It prevents broken JSON and missing fields. It can't tell you that a value is wrong, so keep the checks. With the second prompt, the three larger models returned usable JSON all 600 times anyway.
- Write the checks before you tune the prompt. They tell you which records to trust, and they go on working after you change the model.
- Count the wrong records that passed, on messages you've labelled by hand. Use a fresh set after every change, or you'll be measuring how well you fixed the old one.
- These messages are tidier than real ones. Expect lower scores, and more records sent to a person, on your own.
