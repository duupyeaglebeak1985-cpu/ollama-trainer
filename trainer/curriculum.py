import csv
import os
from datetime import date, timedelta

from .tools import _DATA as LOOKUP_DATA
from .tools import convert_units, python_eval

CATEGORIES = [
    "Math & Arithmetic",
    "Text Analysis",
    "Knowledge Lookup",
    "File Sandbox",
    "Unit Conversion",
    "Date & Time",
    "Number Bases & Sorting",
    "Python 3",
    "CLI & Lubuntu",
]

MIN_COUNT = 5
MAX_COUNT = 100
DEFAULT_COUNT = 10

SANDBOX_DIR = os.path.join(os.path.dirname(__file__), "sandbox_files")


def _load_csv(name):
    with open(os.path.join(SANDBOX_DIR, name), encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


_INVENTORY = _load_csv("inventory.csv")
_EXPENSES = _load_csv("expenses.csv")
_SERVERS = _load_csv("servers.csv")

_HANDCRAFTED = {
    "Math & Arithmetic": [
        {
            "id": "math-1",
            "category": "Math & Arithmetic",
            "prompt": "What is 237 * 46?",
            "expected": [10902],
            "grader": "numeric",
            "required_tools": ["calculator"],
        },
        {
            "id": "math-2",
            "category": "Math & Arithmetic",
            "prompt": "Evaluate (144 / 6) + 17 ** 2 and give me the resulting number.",
            "expected": [313],
            "grader": "numeric",
            "required_tools": ["calculator"],
        },
        {
            "id": "math-3",
            "category": "Math & Arithmetic",
            "prompt": "What is 15% of 480?",
            "expected": [72],
            "grader": "numeric",
            "required_tools": ["calculator"],
        },
        {
            "id": "math-4",
            "category": "Math & Arithmetic",
            "prompt": "What is the square root of 841, rounded to the nearest whole number?",
            "expected": [29],
            "grader": "numeric",
            "required_tools": ["calculator"],
        },
        {
            "id": "math-5",
            "category": "Math & Arithmetic",
            "prompt": "A train travels for 3.5 hours at a constant speed of 87 km/h. How many kilometers does it cover?",
            "expected": [304.5],
            "grader": "numeric",
            "required_tools": ["calculator"],
        },
    ],
    "Text Analysis": [
        {
            "id": "text-1",
            "category": "Text Analysis",
            "prompt": "How many words are in this sentence: 'The quick brown fox jumps over the lazy dog'?",
            "expected": [9],
            "grader": "numeric",
            "required_tools": ["text_stats"],
        },
        {
            "id": "text-2",
            "category": "Text Analysis",
            "prompt": "Reverse the string 'tool calling' and tell me the result.",
            "expected": ["gnillac loot"],
            "grader": "contains",
            "required_tools": ["text_stats"],
        },
        {
            "id": "text-3",
            "category": "Text Analysis",
            "prompt": "How many characters (including spaces) are in the string 'sandbox evaluation'?",
            "expected": [18],
            "grader": "numeric",
            "required_tools": ["text_stats"],
        },
        {
            "id": "text-4",
            "category": "Text Analysis",
            "prompt": "How many unique words are in this list: 'apple banana apple cherry banana date'?",
            "expected": [4],
            "grader": "numeric",
            "required_tools": ["text_stats"],
        },
        {
            "id": "text-5",
            "category": "Text Analysis",
            "prompt": "Convert the sentence 'Ollama runs local models' to uppercase and show me the result.",
            "expected": ["ollama runs local models"],
            "grader": "contains",
            "required_tools": ["text_stats"],
        },
    ],
    "Knowledge Lookup": [
        {
            "id": "know-1",
            "category": "Knowledge Lookup",
            "prompt": "What is the capital of Australia? Use your lookup tool rather than answering from memory.",
            "expected": ["Canberra"],
            "grader": "contains",
            "required_tools": ["lookup"],
        },
        {
            "id": "know-2",
            "category": "Knowledge Lookup",
            "prompt": "According to the planets dataset in your lookup tool, how many moons does Saturn have?",
            "expected": [146],
            "grader": "numeric",
            "required_tools": ["lookup"],
        },
        {
            "id": "know-3",
            "category": "Knowledge Lookup",
            "prompt": "What is the atomic number of gold (element symbol Au)? Use the lookup tool.",
            "expected": [79],
            "grader": "numeric",
            "required_tools": ["lookup"],
        },
        {
            "id": "know-4",
            "category": "Knowledge Lookup",
            "prompt": "Which planet in the lookup tool's planets dataset is closest to the Sun?",
            "expected": ["mercury"],
            "grader": "contains",
            "required_tools": ["lookup"],
        },
        {
            "id": "know-5",
            "category": "Knowledge Lookup",
            "prompt": "What is the capital of Kenya? Use the lookup tool.",
            "expected": ["Nairobi"],
            "grader": "contains",
            "required_tools": ["lookup"],
        },
    ],
    "File Sandbox": [
        {
            "id": "file-1",
            "category": "File Sandbox",
            "prompt": "Using the file sandbox, find inventory.csv and calculate the total value of all stapler stock (quantity times unit_price).",
            "expected": [161.5],
            "grader": "numeric",
            "required_tools": ["read_file", "calculator"],
        },
        {
            "id": "file-2",
            "category": "File Sandbox",
            "prompt": "Using the file sandbox, find inventory.csv and calculate the total number of units in stock across all items.",
            "expected": [208],
            "grader": "numeric",
            "required_tools": ["read_file", "calculator"],
        },
        {
            "id": "file-3",
            "category": "File Sandbox",
            "prompt": "Using the file sandbox, which item in inventory.csv has the highest unit price?",
            "expected": ["whiteboard"],
            "grader": "contains",
            "required_tools": ["read_file"],
        },
        {
            "id": "file-4",
            "category": "File Sandbox",
            "prompt": "Using the file sandbox, read meeting_notes.txt and tell me who is responsible for drafting the Q3 budget review.",
            "expected": ["priya"],
            "grader": "contains",
            "required_tools": ["read_file"],
        },
        {
            "id": "file-5",
            "category": "File Sandbox",
            "prompt": "Using the file sandbox, read team.txt and tell me which phone extension I should dial to reach the Finance Manager.",
            "expected": ["202"],
            "grader": "contains",
            "required_tools": ["read_file"],
        },
    ],
}

_FILE_FACTS = [
    (
        "According to meeting_notes.txt, who is responsible for drafting the Q3 budget review?",
        ["priya"],
        "contains",
        ["read_file"],
    ),
    (
        "According to meeting_notes.txt, who should publish the updated product roadmap and by when?",
        ["sofia", "july 30"],
        "contains",
        ["read_file"],
    ),
    (
        "According to meeting_notes.txt, who is migrating the backup server and by when?",
        ["marco", "july 22"],
        "contains",
        ["read_file"],
    ),
    (
        "According to meeting_notes.txt, what is the date of the next meeting?",
        ["july 15"],
        "contains",
        ["read_file"],
    ),
    (
        "Using team.txt, which extension should I dial to reach the Support Lead?",
        ["201"],
        "contains",
        ["read_file"],
    ),
    (
        "Using team.txt, which extension belongs to the Ops Engineer?",
        ["203"],
        "contains",
        ["read_file"],
    ),
    (
        "Using team.txt, what is Sofia Rossi's role?",
        ["product manager"],
        "contains",
        ["read_file"],
    ),
    (
        "Using team.txt, how many people are listed in total?",
        [4],
        "numeric",
        ["read_file", "calculator"],
    ),
]

_DS_CACHE = None


def _coding_datasets():
    global _DS_CACHE
    if _DS_CACHE is None:
        from .datasets import all_datasets

        _DS_CACHE = all_datasets()
    return _DS_CACHE


def refresh_datasets():
    global _DS_CACHE
    _DS_CACHE = None


_TEXT_WORDS = [
    "alpha", "bravo", "charlie", "delta", "echo", "foxtrot",
    "golf", "hotel", "india", "juliet", "kilo", "lima",
]

_LENGTH_PAIRS = [
    ("km", "mi"), ("mi", "km"), ("m", "ft"), ("ft", "m"),
    ("cm", "in"), ("in", "cm"), ("km", "m"), ("yd", "m"),
]
_WEIGHT_PAIRS = [
    ("kg", "lb"), ("lb", "kg"), ("g", "oz"), ("oz", "g"),
    ("kg", "g"), ("lb", "oz"),
]
_TEMP_PAIRS = [("c", "f"), ("f", "c"), ("c", "k"), ("k", "c")]
_BASES = [(2, "binary", "b"), (8, "octal", "o"), (16, "hexadecimal", "x")]


def _q(prefix, i, category, prompt, expected, grader, required_tools, tolerance=None):
    question = {
        "id": f"{prefix}-{i}",
        "category": category,
        "prompt": prompt,
        "expected": expected,
        "grader": grader,
        "required_tools": required_tools,
    }
    if tolerance is not None:
        question["tolerance"] = tolerance
    return question


def _gen_math(i):
    if i <= 5:
        return dict(_HANDCRAFTED["Math & Arithmetic"][i - 1])
    variant = i % 4
    if variant == 0:
        a = 13 + (i * 7) % 87
        b = 12 + (i * 11) % 89
        return _q("math", i, "Math & Arithmetic", f"What is {a} * {b}?", [a * b], "numeric", ["calculator"])
    if variant == 1:
        p = 5 + 5 * ((i * 3) % 19)
        v = 100 * (1 + (i * 7) % 9)
        return _q("math", i, "Math & Arithmetic", f"What is {p}% of {v}?", [p * v // 100], "numeric", ["calculator"])
    if variant == 2:
        k = 12 + (i * 7) % 88
        return _q("math", i, "Math & Arithmetic", f"What is the square root of {k * k}, rounded to the nearest whole number?", [k], "numeric", ["calculator"])
    hours = 1.5 + 0.5 * ((i * 3) % 7)
    speed = 45 + (i * 11) % 130
    return _q("math", i, "Math & Arithmetic", f"A train travels for {hours:g} hours at a constant speed of {speed} km/h. How many kilometers does it cover?", [round(hours * speed, 2)], "numeric", ["calculator"])


def _gen_text(i):
    if i <= 5:
        return dict(_HANDCRAFTED["Text Analysis"][i - 1])
    idx = i - 6
    variant = idx % 5
    if variant == 4:
        base = [_TEXT_WORDS[(idx + k) % len(_TEXT_WORDS)] for k in range(6)]
        words = base + base[:2]
        sentence = " ".join(words)
        return _q("text", i, "Text Analysis", f"How many unique words are in this list: '{sentence}'?", [6], "numeric", ["text_stats"])
    n = 5 + idx % 8
    words = [_TEXT_WORDS[(idx * 3 + k * 5) % len(_TEXT_WORDS)] for k in range(n)]
    sentence = " ".join(words)
    if variant == 0:
        return _q("text", i, "Text Analysis", f"How many words are in this sentence: '{sentence}'?", [n], "numeric", ["text_stats"])
    if variant == 1:
        return _q("text", i, "Text Analysis", f"How many characters (including spaces) are in the string '{sentence}'?", [len(sentence)], "numeric", ["text_stats"])
    if variant == 2:
        return _q("text", i, "Text Analysis", f"Reverse the string '{sentence}' and tell me the result.", [sentence[::-1]], "contains", ["text_stats"])
    return _q("text", i, "Text Analysis", f"Convert the sentence '{sentence}' to uppercase and show me the result.", [sentence.upper()], "contains", ["text_stats"])


def _gen_knowledge(i):
    if i <= 5:
        return dict(_HANDCRAFTED["Knowledge Lookup"][i - 1])
    idx = i - 6
    capitals = sorted(LOOKUP_DATA["capitals"].items())
    planets = sorted(LOOKUP_DATA["planets"].items())
    elements = sorted(LOOKUP_DATA["elements"].items())
    country, capital = capitals[idx % len(capitals)]
    planet, stats = planets[idx % len(planets)]
    symbol, element = elements[idx % len(elements)]
    combo = idx % 3
    if combo == 0:
        prompt = (
            f"Using the lookup tool, answer both parts: what is the capital of {country}? "
            f"And how many moons does the planet {planet} have?"
        )
        return _q("know", i, "Knowledge Lookup", prompt, [capital, str(stats["moons"])], "contains", ["lookup"])
    if combo == 1:
        prompt = (
            f"Using the lookup tool, answer both parts: what is the capital of {country}? "
            f"And what is the atomic number of the element with symbol {symbol.upper()}?"
        )
        return _q("know", i, "Knowledge Lookup", prompt, [capital, str(element["atomic_number"])], "contains", ["lookup"])
    prompt = (
        f"Using the lookup tool, answer both parts: how many moons does the planet {planet} have? "
        f"And what is the atomic number of the element with symbol {symbol.upper()}?"
    )
    return _q("know", i, "Knowledge Lookup", prompt, [str(stats["moons"]), str(element["atomic_number"])], "contains", ["lookup"])


def _gen_file(i):
    if i <= 5:
        return dict(_HANDCRAFTED["File Sandbox"][i - 1])
    idx = i - 6
    variant = idx % 6
    if variant == 0:
        row = _INVENTORY[idx % len(_INVENTORY)]
        total = int(row["quantity"]) * float(row["unit_price"])
        prompt = (
            f"Using the file sandbox, read inventory.csv and calculate the total value of all "
            f"{row['item']} stock (quantity times unit_price)."
        )
        return _q("file", i, "File Sandbox", prompt, [round(total, 2)], "numeric", ["read_file", "calculator"])
    if variant == 1:
        if idx % 2 == 0:
            total = sum(int(r["quantity"]) for r in _INVENTORY)
            prompt = "Using the file sandbox, read inventory.csv and calculate the total number of units in stock across all items."
            return _q("file", i, "File Sandbox", prompt, [total], "numeric", ["read_file", "calculator"])
        total = round(sum(int(r["quantity"]) * float(r["unit_price"]) for r in _INVENTORY), 2)
        prompt = "Using the file sandbox, read inventory.csv and calculate the total value of the entire stock (sum of quantity times unit_price for every item)."
        return _q("file", i, "File Sandbox", prompt, [total], "numeric", ["read_file", "calculator"], tolerance=0.01)
    if variant == 2:
        if idx % 2 == 0:
            best = max(_INVENTORY, key=lambda r: float(r["unit_price"]))
            prompt = "Using the file sandbox, which item in inventory.csv has the highest unit price?"
        else:
            best = min(_INVENTORY, key=lambda r: float(r["unit_price"]))
            prompt = "Using the file sandbox, which item in inventory.csv has the lowest unit price?"
        return _q("file", i, "File Sandbox", prompt, [best["item"]], "contains", ["read_file"])
    if variant == 3:
        categories = sorted({r["category"] for r in _EXPENSES})
        category = categories[idx % len(categories)]
        total = round(sum(float(r["amount"]) for r in _EXPENSES if r["category"] == category), 2)
        prompt = (
            f"Using the file sandbox, read expenses.csv and calculate the total amount spent "
            f"in the '{category}' category."
        )
        return _q("file", i, "File Sandbox", prompt, [total], "numeric", ["read_file", "calculator"], tolerance=0.01)
    if variant == 4:
        sub = idx % 3
        if sub == 0:
            total = sum(int(r["cores"]) for r in _SERVERS if r["status"] == "online")
            prompt = "Using the file sandbox, read servers.csv and calculate the total number of CPU cores across all online servers."
            return _q("file", i, "File Sandbox", prompt, [total], "numeric", ["read_file", "calculator"])
        if sub == 1:
            total = sum(int(r["ram_gb"]) for r in _SERVERS if r["status"] == "online")
            prompt = "Using the file sandbox, read servers.csv and calculate the total RAM in GB across all online servers."
            return _q("file", i, "File Sandbox", prompt, [total], "numeric", ["read_file", "calculator"])
        count = sum(1 for r in _SERVERS if r["status"] == "offline")
        prompt = "Using the file sandbox, read servers.csv and tell me how many servers are offline."
        return _q("file", i, "File Sandbox", prompt, [count], "numeric", ["read_file"])
    prompt, expected, grader, required = _FILE_FACTS[idx % len(_FILE_FACTS)]
    return _q("file", i, "File Sandbox", prompt, expected, grader, required)


def _gen_unit(i):
    idx = i - 1
    variant = idx % 3
    if variant == 0:
        value = 2 + (idx * 7) % 250
        from_unit, to_unit = _LENGTH_PAIRS[idx % len(_LENGTH_PAIRS)]
        prompt = (
            f"Use the unit_convert tool to convert {value} {from_unit} to {to_unit}. "
            f"Report the result rounded to two decimal places."
        )
    elif variant == 1:
        value = 1 + (idx * 5) % 180
        from_unit, to_unit = _WEIGHT_PAIRS[idx % len(_WEIGHT_PAIRS)]
        prompt = (
            f"Use the unit_convert tool to convert {value} {from_unit} to {to_unit}. "
            f"Report the result rounded to two decimal places."
        )
    else:
        value = -20 + (idx * 7) % 80
        from_unit, to_unit = _TEMP_PAIRS[idx % len(_TEMP_PAIRS)]
        prompt = (
            f"Use the unit_convert tool to convert {value} degrees {from_unit.upper()} "
            f"to degrees {to_unit.upper()}. Report the result rounded to one decimal place."
        )
    expected = round(convert_units(value, from_unit, to_unit), 4)
    tolerance = max(0.05, abs(expected) * 0.01)
    return _q("unit", i, "Unit Conversion", prompt, [expected], "numeric", ["unit_convert"], tolerance=tolerance)


def _gen_date(i):
    idx = i - 1
    year = 2024 + idx % 3
    month = 1 + (idx * 5) % 12
    day = 1 + (idx * 3) % 28
    delta = 15 + (idx * 13) % 75
    base = date(year, month, day)
    before = idx % 2 == 1
    target = base - timedelta(days=delta) if before else base + timedelta(days=delta)
    direction = "before" if before else "after"
    prompt = (
        f"Use the date_shift tool: what calendar date is {delta} days {direction} "
        f"{base.isoformat()}? Give the answer in YYYY-MM-DD format."
    )
    expected = [target.isoformat()]
    if idx % 3 == 2:
        prompt += " Also include the full weekday name (e.g. Monday)."
        expected.append(target.strftime("%A").lower())
    return _q("date", i, "Date & Time", prompt, expected, "contains", ["date_shift"])


def _gen_bases(i):
    idx = i - 1
    if idx % 2 == 0:
        n = 97 + (idx * 41) % 9000
        base, name, fmt = _BASES[(idx // 2) % 3]
        digits = format(n, fmt)
        prompt = f"Use the base_convert tool to convert the number {n} to {name}. Reply with the digits only."
        return _q("base", i, "Number Bases & Sorting", prompt, [digits], "contains", ["base_convert"])
    values = sorted(((idx * 13 + j * 97) % 997) + 1 for j in range(7))
    presented = values[3:] + values[:3]
    ask = ("smallest", "largest", "median", "second largest")[idx % 4]
    if ask == "smallest":
        expected = values[0]
    elif ask == "largest":
        expected = values[-1]
    elif ask == "median":
        expected = values[3]
    else:
        expected = values[-2]
    prompt = (
        f"Use the sort_numbers tool on this list: {', '.join(map(str, presented))}. "
        f"What is the {ask} number in the list?"
    )
    return _q("sort", i, "Number Bases & Sorting", prompt, [expected], "numeric", ["sort_numbers"])


def _py_expr(idx):
    kind = idx % 5
    a = 3 + (idx * 7) % 40
    b = 2 + (idx * 11) % 30
    c = 1 + (idx * 5) % 25
    words = ["ollama", "lubuntu", "python", "agent", "toolkit", "sandbox", "dataset", "terminal"]
    word = words[idx % len(words)]
    k = 2 + (idx * 3) % 9
    values = [(idx * 13 + j * 29) % 100 + 1 for j in range(5)]
    if kind == 0:
        return f"{a} * {b} + {c}"
    if kind == 1:
        return f"len('{word}' * {k})"
    if kind == 2:
        return f"sorted({values})[0]"
    if kind == 3:
        return f"sum({values}) - {c}"
    return f"max({values}) - min({values})"


def _gen_python(i):
    idx = i - 1
    variant = idx % 4
    datasets = _coding_datasets()
    if variant in (0, 3):
        expression = _py_expr(idx)
        value = python_eval(expression)
        if variant == 0:
            prompt = f"Use the python_eval tool to compute the value of the Python expression `{expression}`."
        else:
            prompt = f"What does the Python expression `{expression}` evaluate to? Use the python_eval tool."
        return _q("py", i, "Python 3", prompt, [value], "numeric", ["python_eval"])
    if variant == 1:
        entries = sorted(datasets.get("python_builtins", {}).items())
        if entries:
            name, description = entries[idx % len(entries)]
            prompt = (
                f"According to the python_builtins dataset, what does the built-in `{name}` do? "
                f"Quote the dataset description."
            )
            return _q("py", i, "Python 3", prompt, [description], "contains", ["lookup"])
    entries = sorted(datasets.get("python_errors", {}).items())
    name, description = entries[idx % max(1, len(entries))]
    prompt = (
        f"According to the python_errors dataset, what does `{name}` typically indicate? "
        f"Quote the dataset description."
    )
    return _q("py", i, "Python 3", prompt, [description], "contains", ["lookup"])


def _gen_cli(i):
    idx = i - 1
    variant = idx % 4
    datasets = _coding_datasets()
    if variant == 0:
        entries = sorted(datasets.get("cli_commands", {}).items())
        command, description = entries[idx % max(1, len(entries))]
        phrase = description.rstrip(".").strip()
        if phrase:
            phrase = phrase[0].lower() + phrase[1:]
        prompt = f"Which Linux command is used to {phrase}? Answer with just the command name."
        return _q("cli", i, "CLI & Lubuntu", prompt, [command], "contains", ["lookup"])
    if variant == 1:
        entries = sorted(datasets.get("cli_commands", {}).items())
        command, description = entries[(idx // 2) % max(1, len(entries))]
        prompt = (
            f"According to the cli_commands dataset, what does the command `{command}` do? "
            f"Quote the dataset description."
        )
        return _q("cli", i, "CLI & Lubuntu", prompt, [description], "contains", ["lookup"])
    if variant == 2:
        entries = sorted(datasets.get("apt_cli", {}).items())
        subcommand, description = entries[idx % max(1, len(entries))]
        prompt = (
            f"According to the apt_cli dataset, what does `apt {subcommand}` do? "
            f"Quote the dataset description."
        )
        return _q("cli", i, "CLI & Lubuntu", prompt, [description], "contains", ["lookup"])
    entries = sorted(datasets.get("lubuntu", {}).items())
    component, value = entries[idx % max(1, len(entries))]
    prompt = f"What is the default {component} in Lubuntu, according to the lubuntu dataset?"
    return _q("cli", i, "CLI & Lubuntu", prompt, [value], "contains", ["lookup"])


_GENERATORS = {
    "Math & Arithmetic": _gen_math,
    "Text Analysis": _gen_text,
    "Knowledge Lookup": _gen_knowledge,
    "File Sandbox": _gen_file,
    "Unit Conversion": _gen_unit,
    "Date & Time": _gen_date,
    "Number Bases & Sorting": _gen_bases,
    "Python 3": _gen_python,
    "CLI & Lubuntu": _gen_cli,
}


def build_questions(count=DEFAULT_COUNT):
    count = max(MIN_COUNT, min(MAX_COUNT, int(count)))
    questions = []
    for category in CATEGORIES:
        generator = _GENERATORS[category]
        for i in range(1, count + 1):
            questions.append(generator(i))
    return questions


def questions_for_category(questions, category):
    return [q for q in questions if q["category"] == category]
