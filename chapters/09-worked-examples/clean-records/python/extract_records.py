"""Turn messy invoice messages into checked records, many at a time.

The messages are made up from a fixed seed, so the right answer to every field
is known. Each one is sent to a local model, which answers in JSON. Plain code
then checks each record against its own message: do the sums add up, and does
every value appear in the text? Records that fail go to a person. The script
reports how many records were right, how many the checks caught, and how many
were wrong and got through.

--ask sets who handles the dates:
    fill   the model rewrites each date and sorts the payment terms into
           a due date or a number of days
    copy   the model copies the words, and code works out the dates

Usage:
    python extract_records.py --show 3
    python extract_records.py --model mlx-community/Qwen3-8B-4bit
        [--ask copy] [--records 200] [--batch 32] [--seed 7] [--out results.json]

For the Swift version, which has its own checks but no right answers:
    python extract_records.py --seed 8 --write messages.json
    python extract_records.py --seed 8 --score answers.json

Written against mlx-lm 0.32.2.
"""

import argparse
import json
import random
import re
import statistics
import time
from datetime import date, timedelta

KEYS = {
    "fill": ["supplier", "invoice_number", "po_number", "invoice_date", "due_date",
             "payment_days", "currency", "subtotal", "tax", "total"],
    "copy": ["supplier", "invoice_number", "po_number", "invoice_date", "terms",
             "currency", "subtotal", "tax", "total"],
}
AMOUNTS = ["subtotal", "tax", "total"]

DATES = {
    "fill": """invoice_date: the date of the invoice, as YYYY-MM-DD
due_date: the due date as YYYY-MM-DD, only if a date is written, otherwise null
payment_days: the payment term in days, only if a number of days is written, otherwise null""",
    "copy": """invoice_date: the date of the invoice, copied exactly as it is written
terms: the words that say when payment is due, copied exactly as they are written""",
}
INSTRUCTIONS = """Read the message and fill in one JSON object with exactly these keys:
supplier: the company that sent the invoice
invoice_number: the number of the invoice being sent now
po_number: the purchase order number, or null if there isn't one
{dates}
currency: the three-letter currency code
subtotal: the amount before tax, as a number
tax: the tax amount, as a number
total: the amount of this invoice including tax, as a number
Reply with the JSON object only.

Message:
"""

MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
WRITTEN_DATE = re.compile(
    r"(?P<y>\d{4})-(?P<m>\d\d)-(?P<d>\d\d)"
    r"|(?P<d2>\d{1,2}) (?P<m2>[A-Z][a-z]{2})[a-z]* (?P<y2>\d{4}|\d\d)"
    r"|(?P<m3>[A-Z][a-z]{2})[a-z]* (?P<d3>\d{1,2}), (?P<y3>\d{4})")

FIRST = "Alder Birch Cobalt Dunmore Eastgate Fennel Granite Harrow Juniper Kestrel".split()
SECOND = "Packaging|Tool Hire|Print Works|Logistics|Office Supply|Electrical|Catering|Signs".split("|")
ENDING = ["Ltd", "Inc.", "GmbH", "& Sons", "Co."]
PEOPLE = "Dana Marek Priti Tomas Yusuf Elena Colin Mei Rosa Anders".split()


def write_date(rng, d):
    return rng.choice([
        f"{d.day} {d:%B %Y}", f"{d:%b} {d.day}, {d.year}", d.isoformat(),
        f"{d.day} {d:%b} {d:%y}" if d.day > 12 else f"{d.day} {d:%b %Y}"])


def write_amount(cents, european):
    text = f"{cents / 100:,.2f}"
    return text.translate(str.maketrans(",.", ".,")) if european else text


def make_record(rng):
    supplier = f"{rng.choice(FIRST)} {rng.choice(SECOND)} {rng.choice(ENDING)}"
    issued = date(2026, 1, 5) + timedelta(days=rng.randrange(300))
    days = rng.choice([14, 30, 45, 60])
    as_days = rng.random() < 0.5
    subtotal = rng.randrange(4_000, 900_000)
    tax = round(subtotal * rng.choice([0.05, 0.13, 0.19, 0.20]))
    prefix = rng.choice(["INV-", "", "2026/", "R"])
    number = rng.randrange(10_000, 99_000)
    truth = {
        "supplier": supplier,
        "invoice_number": f"{prefix}{number}",
        "po_number": f"PO-{rng.randrange(1000, 9999)}" if rng.random() < 0.6 else None,
        "invoice_date": issued.isoformat(),
        "due_date": None if as_days else (issued + timedelta(days=days)).isoformat(),
        "payment_days": days if as_days else None,
        "currency": rng.choice(["EUR", "USD", "CAD", "GBP"]),
        "subtotal": subtotal / 100,
        "tax": tax / 100,
        "total": (subtotal + tax) / 100,
    }
    european = truth["currency"] == "EUR" and rng.random() < 0.7
    cur = truth["currency"]
    net, vat, gross = (write_amount(c, european) for c in (subtotal, tax, subtotal + tax))
    older = write_amount(rng.randrange(4_000, 900_000), european)
    old_number = f"{prefix}{number - rng.randrange(20, 900)}"
    on = write_date(rng, issued)
    due = (f"payment within {days} days" if as_days
           else f"due {write_date(rng, date.fromisoformat(truth['due_date']))}")
    po = truth["po_number"]
    who, other = rng.sample(PEOPLE, 2)
    inv = truth["invoice_number"]
    extra = rng.choice([
        f"Invoice {old_number} for {cur} {older} is still open, please check.",
        f"This replaces {old_number}, which had the wrong amount ({older}).",
        f"Thanks for paying {old_number} last month.", "", ""])

    style = rng.randrange(4)
    if style == 0:
        text = (f"Subject: Invoice {inv}\n\nHello {other},\n\nplease find our invoice {inv} "
                f"dated {on}.\n\nNet amount: {net} {cur}\nTax: {vat} {cur}\n"
                f"Amount payable: {gross} {cur}\n"
                + (f"Your order: {po}\n" if po else "")
                + f"\nTerms: {due}.\n{extra}\n\nKind regards\n{who}\n{supplier}\n"
                  f"Tel. 0{rng.randrange(200, 999)} {rng.randrange(100000, 999999)}")
    elif style == 1:
        text = (f"hi {other}, can you book this one?\n\n> From: {who} ({supplier})\n"
                f"> Sent: {on}\n> \n> As agreed on the phone here's the bill, no. {inv}, same "
                f"date as this mail.\n> {cur} {net} plus {cur} {vat} tax, so {cur} {gross} all "
                f"in.\n> {due}" + (f", ref {po}" if po else "")
                + (f"\n> {extra}" if extra else "") + f"\n> {who}\n\nthx")
    elif style == 2:
        rows = [("INVOICE", inv), ("DATE", on), ("P.O.", po or "-"), ("SUB TOTAL", net),
                ("TAX", vat), ("TOTAL " + cur, gross), ("TERMS", due)]
        text = (f"{supplier.upper()}\n" + "\n".join(
            f"{k}{' ' * rng.randrange(1, 14)}{v}" for k, v in rows)
            + (f"\nNOTE  {extra}" if extra else "") + "\n(scanned copy, page 1 of 1)")
    else:
        text = (f"{who} from {supplier} here. Total on {inv} comes to {gross} {cur}, that's "
                f"{net} before tax and {vat} tax. Invoice went out {on}, {due}."
                + (f" It's against {po}." if po else " There was no PO for this one.")
                + (f" {extra}" if extra else ""))
    return text, truth


def make_records(n, seed=7):
    rng = random.Random(seed)
    return [make_record(rng) for _ in range(n)]


def parse(answer, ask):
    """The JSON object in the answer, or None if there isn't a usable one."""
    found = re.search(r"\{.*\}", answer, re.S)
    try:
        record = json.loads(found.group(0)) if found else None
    except json.JSONDecodeError:
        return None
    if not isinstance(record, dict) or set(record) != set(KEYS[ask]):
        return None
    return record


def read_date(words):
    """The first date written in the words, or None."""
    m = WRITTEN_DATE.search(str(words))
    if not m:
        return None
    year, month, day = next(
        (m[f"y{n}"], m[f"m{n}"], m[f"d{n}"]) for n in ("", "2", "3") if m[f"y{n}"])
    month = int(month) if month.isdigit() else MONTHS.index(month) + 1 if month in MONTHS else 0
    try:
        return date(int(year) + (2000 if len(year) == 2 else 0), month, int(day))
    except ValueError:
        return None


def work_out_dates(record):
    """Turn copied words into the invoice date, due date and payment days."""
    issued, terms = read_date(record["invoice_date"]), str(record["terms"])
    due, days = read_date(terms), re.search(r"(\d+) days", terms)
    return {
        "invoice_date": issued.isoformat() if issued else None,
        "due_date": due.isoformat() if due else None,
        "payment_days": int(days[1]) if days and not due else None,
    }


def same(field, got, want):
    if want is None or got is None:
        return got is want
    if field in AMOUNTS:
        return isinstance(got, (int, float)) and abs(got - want) < 0.005
    return str(got).strip().casefold() == str(want).casefold()


def appears(value, text):
    """True if the value is in the message as a whole, not as part of a longer one."""
    words = re.escape(" ".join(str(value).split()))
    return re.search(rf"(?<![\w/-]){words}(?![\w/-])", " ".join(text.split()), re.I) is not None


def problems(record, text):
    """Check a record using only the message it came from."""
    if record is None:
        return ["no usable JSON"]
    found = []
    if not all(isinstance(record[f], (int, float)) for f in AMOUNTS):
        found.append("an amount isn't a number")
    else:
        if abs(record["subtotal"] + record["tax"] - record["total"]) >= 0.005:
            found.append("the sums don't add up")
        written = {re.sub(r"\D", "", m).lstrip("0") for m in re.findall(r"\d[\d.,]*", text)}
        found += [f"{f} isn't in the message" for f in AMOUNTS
                  if f"{record[f] * 100:.0f}" not in written]
    for f in ("supplier", "invoice_number", "currency"):
        if not record[f] or not appears(record[f], text):
            found.append(f"{f} isn't in the message")
    if record["po_number"] and not appears(record["po_number"], text):
        found.append("po_number isn't in the message")
    if "terms" in record:
        found += [f"{f} isn't in the message" for f in ("invoice_date", "terms")
                  if not record[f] or not appears(record[f], text)]
        record = record | work_out_dates(record)
    elif not all(re.fullmatch(r"\d{4}-\d\d-\d\d", str(record[f]))
                 for f in ("invoice_date", "due_date") if record[f]):
        found.append("a date isn't written as YYYY-MM-DD")
    if (record["due_date"] is None) == (record["payment_days"] is None):
        found.append("needs a due date or a payment term, not both or neither")
    if record["payment_days"] is not None and not appears(f"{record['payment_days']} days", text):
        found.append("payment_days isn't in the message")
    issued, due = read_date(record["invoice_date"]), read_date(record["due_date"])
    if not issued or (record["due_date"] and not due):
        found.append("a date can't be read")
    else:
        in_message = {read_date(m[0]) for m in WRITTEN_DATE.finditer(text)}
        if due and due <= issued:
            found.append("due date isn't after the invoice date")
        if not {d for d in (issued, due) if d} <= in_message:
            found.append("a date isn't in the message")
    return found


def score(records, answers, ask):
    right = {f: 0 for f in KEYS["fill"]}
    counts = {"usable_json": 0, "all_fields_right": 0, "sent_to_a_person": 0,
              "right_but_sent": 0, "wrong_but_passed": 0}
    misses = []
    for (text, truth), answer in zip(records, answers):
        record = parse(answer, ask)
        flags = problems(record, text)
        if record and ask == "copy":
            record |= work_out_dates(record)
        wrong = [f for f in right
                 if record is None or not same(f, record[f], truth[f])]
        for f in right:
            right[f] += f not in wrong
        counts["usable_json"] += record is not None
        counts["all_fields_right"] += not wrong
        counts["sent_to_a_person"] += bool(flags)
        counts["right_but_sent"] += bool(flags) and not wrong
        counts["wrong_but_passed"] += bool(wrong) and not flags
        if wrong or flags:
            misses.append({"text": text, "answer": answer, "flags": flags,
                           "wrong": {f: [record[f] if record else None, truth[f]]
                                     for f in wrong}})
    return counts, right, misses


def score_file(path, records):
    """Score answers made elsewhere, and compare that program's flags with these checks."""
    with open(path) as f:
        result = json.load(f)
    rows = result.pop("records")
    if [row["text"] for row in rows] != [text for text, _ in records]:
        raise SystemExit("These answers are for other messages. Check --seed and --records.")
    counts, right, _ = score(records, [row["answer"] for row in rows], "copy")
    agree = sum(row["flags"] == problems(parse(row["answer"], "copy"), row["text"])
                for row in rows)
    return result | {"records": len(rows),
                     "records_per_hour": round(3600 * len(rows) / result["seconds"]),
                     "same_flags": agree, **counts, "right": right}


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--show", type=int, help="print this many messages and stop")
    ap.add_argument("--write", help="write the messages to this JSON file and stop")
    ap.add_argument("--score", help="score a JSON file of answers from the Swift version")
    ap.add_argument("--model")
    ap.add_argument("--ask", choices=KEYS, default="copy")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--records", type=int, default=200)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-tokens", type=int, default=300)
    ap.add_argument("--examples", type=int, default=0, help="print this many misses")
    ap.add_argument("--out", help="write scores and misses to this JSON file")
    args = ap.parse_args()

    if args.show:
        for text, truth in make_records(args.show, args.seed):
            print(f"{text}\n\n{json.dumps(truth, indent=1)}\n{'-' * 60}")
        return
    if args.write:
        with open(args.write, "w") as f:
            json.dump([text for text, _ in make_records(args.records, args.seed)], f, indent=1)
        return
    if args.score:
        print(json.dumps(score_file(args.score, make_records(args.records, args.seed))))
        return
    if not args.model:
        ap.error("give --model, --show, --write or --score")

    import mlx.core as mx
    from mlx_lm import batch_generate, load

    model, tokenizer = load(args.model)
    records = make_records(args.records, args.seed)
    instructions = INSTRUCTIONS.format(dates=DATES[args.ask])
    prompts = [tokenizer.apply_chat_template(
        [{"role": "user", "content": instructions + text}],
        add_generation_prompt=True, enable_thinking=False) for text, _ in records]

    def ask(batch_of_prompts):
        return batch_generate(
            model, tokenizer, batch_of_prompts, max_tokens=args.max_tokens,
            completion_batch_size=args.batch, prefill_batch_size=min(8, args.batch))

    ask(prompts[:args.batch])  # warm-up
    mx.reset_peak_memory()
    start = time.perf_counter()
    reply = ask(prompts)
    seconds = time.perf_counter() - start

    counts, right, misses = score(records, reply.texts, args.ask)
    n = len(records)
    result = {
        "model": args.model, "ask": args.ask, "seed": args.seed, "records": n, "batch": args.batch,
        "seconds": round(seconds, 1), "records_per_hour": round(3600 * n / seconds),
        "median_prompt_tokens": statistics.median(map(len, prompts)),
        "answer_tokens": reply.stats.generation_tokens,
        "peak_gb": round(mx.get_peak_memory() / 1e9, 2), **counts, "right": right}
    print(json.dumps(result), flush=True)
    for m in misses[:args.examples]:
        print(json.dumps({"wrong": m["wrong"], "flags": m["flags"]}))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result | {"misses": misses}, f, indent=1)


if __name__ == "__main__":
    main()
