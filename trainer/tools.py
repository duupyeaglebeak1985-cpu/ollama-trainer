import ast
import inspect
import json
import math
import os
from datetime import date, timedelta

SANDBOX_DIR = os.path.join(os.path.dirname(__file__), "sandbox_files")

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": (
                "Evaluate an arithmetic expression. Supports +, -, *, /, //, %, **, "
                "parentheses and the functions sqrt, abs, round, pow, min, max."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "The arithmetic expression to evaluate, e.g. '237 * 46'.",
                    }
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "text_stats",
            "description": (
                "Compute statistics for a text string: word_count, char_count, "
                "unique_word_count, reversed and uppercase versions."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "The text to analyze."}
                },
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup",
            "description": (
                "Look up a fact in a built-in dataset. Datasets: 'capitals' "
                "(country -> capital), 'planets' (planet -> moons, distance_million_km), "
                "'elements' (element symbol -> name, atomic_number)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "dataset": {
                        "type": "string",
                        "description": "One of: capitals, planets, elements.",
                    },
                    "key": {
                        "type": "string",
                        "description": "The key to look up, e.g. 'france' or 'saturn' or 'au'.",
                    },
                },
                "required": ["dataset", "key"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "unit_convert",
            "description": (
                "Convert a value between units. Length: mm, cm, m, km, in, ft, yd, mi. "
                "Weight: mg, g, kg, lb, oz. Temperature: c, f, k."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "value": {"type": "number", "description": "The numeric value to convert."},
                    "from_unit": {"type": "string", "description": "Source unit, e.g. 'km' or 'c'."},
                    "to_unit": {"type": "string", "description": "Target unit, e.g. 'mi' or 'f'."},
                },
                "required": ["value", "from_unit", "to_unit"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "date_shift",
            "description": (
                "Shift a calendar date by a number of days (negative shifts backwards) "
                "and return the resulting date with its weekday."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "year": {"type": "integer", "description": "Year of the base date, e.g. 2025."},
                    "month": {"type": "integer", "description": "Month of the base date, 1-12."},
                    "day": {"type": "integer", "description": "Day of the base date, 1-31."},
                    "delta_days": {"type": "integer", "description": "Days to shift; can be negative."},
                },
                "required": ["year", "month", "day", "delta_days"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "base_convert",
            "description": "Convert an integer to binary (2), octal (8) or hexadecimal (16).",
            "parameters": {
                "type": "object",
                "properties": {
                    "number": {"type": "integer", "description": "The integer to convert."},
                    "to_base": {"type": "integer", "description": "Target base: 2, 8 or 16."},
                },
                "required": ["number", "to_base"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "sort_numbers",
            "description": (
                "Sort a list of numbers in ascending order and return the sorted list. "
                "Accepts a JSON array or a comma/space separated string of numbers."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "numbers": {
                        "description": "Array of numbers, or a string like '3, 17, 42, 5'.",
                    },
                },
                "required": ["numbers"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List the files available in the file sandbox.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the contents of a file from the file sandbox.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "File name, e.g. 'inventory.csv'."}
                },
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "count_lines",
            "description": "Count the number of lines in a file from the file sandbox.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "File name, e.g. 'team.txt'."}
                },
                "required": ["name"],
            },
        },
    },
]

_DATA = {
    "capitals": {
        "australia": "Canberra",
        "brazil": "Brasilia",
        "canada": "Ottawa",
        "france": "Paris",
        "japan": "Tokyo",
        "kenya": "Nairobi",
    },
    "planets": {
        "mercury": {"moons": 0, "distance_million_km": 57.9},
        "venus": {"moons": 0, "distance_million_km": 108.2},
        "earth": {"moons": 1, "distance_million_km": 149.6},
        "mars": {"moons": 2, "distance_million_km": 227.9},
        "jupiter": {"moons": 95, "distance_million_km": 778.5},
        "saturn": {"moons": 146, "distance_million_km": 1434.0},
        "uranus": {"moons": 28, "distance_million_km": 2871.0},
        "neptune": {"moons": 16, "distance_million_km": 4495.0},
    },
    "elements": {
        "au": {"name": "Gold", "atomic_number": 79},
        "fe": {"name": "Iron", "atomic_number": 26},
        "he": {"name": "Helium", "atomic_number": 2},
        "k": {"name": "Potassium", "atomic_number": 19},
        "o": {"name": "Oxygen", "atomic_number": 8},
    },
}

_FUNCS = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "pow": pow,
    "min": min,
    "max": max,
}

LENGTH_TO_M = {
    "mm": 0.001,
    "cm": 0.01,
    "m": 1.0,
    "km": 1000.0,
    "in": 0.0254,
    "ft": 0.3048,
    "yd": 0.9144,
    "mi": 1609.344,
}

WEIGHT_TO_G = {
    "mg": 0.001,
    "g": 1.0,
    "kg": 1000.0,
    "lb": 453.59237,
    "oz": 28.349523125,
}


def convert_units(value, from_unit, to_unit):
    f = str(from_unit).lower().strip()
    t = str(to_unit).lower().strip()
    v = float(value)
    if f in LENGTH_TO_M and t in LENGTH_TO_M:
        return v * LENGTH_TO_M[f] / LENGTH_TO_M[t]
    if f in WEIGHT_TO_G and t in WEIGHT_TO_G:
        return v * WEIGHT_TO_G[f] / WEIGHT_TO_G[t]
    temps = {"c", "f", "k"}
    if f in temps and t in temps:
        if f == "c":
            celsius = v
        elif f == "f":
            celsius = (v - 32) * 5 / 9
        else:
            celsius = v - 273.15
        if t == "c":
            return celsius
        if t == "f":
            return celsius * 9 / 5 + 32
        return celsius + 273.15
    raise ValueError(f"Cannot convert from '{from_unit}' to '{to_unit}'.")


def unit_convert(value, from_unit, to_unit):
    result = convert_units(value, from_unit, to_unit)
    return f"{value} {from_unit} = {result:g} {to_unit}"


def date_shift(year, month, day, delta_days):
    base = date(int(year), int(month), int(day))
    target = base + timedelta(days=int(delta_days))
    return f"{target.isoformat()} ({target.strftime('%A')})"


def base_convert(number, to_base):
    n = int(number)
    b = int(to_base)
    if b not in (2, 8, 16):
        raise ValueError("to_base must be 2, 8 or 16")
    digits = format(n, {2: "b", 8: "o", 16: "x"}[b])
    prefix = {2: "0b", 8: "0o", 16: "0x"}[b]
    return f"{n} in base {b} is {digits} ({prefix}{digits})"


def sort_numbers(numbers):
    if isinstance(numbers, str):
        numbers = numbers.replace("[", " ").replace("]", " ").replace(",", " ").split()
    return json.dumps({"sorted": sorted(float(x) for x in numbers)})


def calculator(expression):
    node = ast.parse(str(expression), mode="eval")
    value = _eval(node)
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value)


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        raise ValueError("only numeric constants are allowed")
    if isinstance(node, ast.BinOp):
        left, right = _eval(node.left), _eval(node.right)
        op = type(node.op)
        if op is ast.Add:
            return left + right
        if op is ast.Sub:
            return left - right
        if op is ast.Mult:
            return left * right
        if op is ast.Div:
            return left / right
        if op is ast.FloorDiv:
            return left // right
        if op is ast.Mod:
            return left % right
        if op is ast.Pow:
            return left ** right
        raise ValueError("unsupported operator")
    if isinstance(node, ast.UnaryOp):
        value = _eval(node.operand)
        if isinstance(node.op, ast.USub):
            return -value
        if isinstance(node.op, ast.UAdd):
            return value
        raise ValueError("unsupported operator")
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCS:
            raise ValueError("unsupported function")
        args = [_eval(arg) for arg in node.args]
        return _FUNCS[node.func.id](*args)
    if isinstance(node, (ast.Tuple, ast.List)):
        return [_eval(element) for element in node.elts]
    raise ValueError("unsupported expression")


def text_stats(text):
    text = str(text)
    words = text.split()
    unique = {w.strip(".,!?;:'\"").lower() for w in words if w.strip(".,!?;:'\"")}
    stats = {
        "word_count": len(words),
        "char_count": len(text),
        "unique_word_count": len(unique),
        "reversed": text[::-1],
        "uppercase": text.upper(),
    }
    return json.dumps(stats, ensure_ascii=False)


def lookup(dataset, key):
    data = _DATA.get(str(dataset).lower())
    if data is None:
        return f"Unknown dataset '{dataset}'. Available datasets: {', '.join(sorted(_DATA))}."
    entry = data.get(str(key).lower())
    if entry is None:
        return f"No entry for '{key}' in '{dataset}'. Available keys: {', '.join(sorted(data))}."
    if isinstance(entry, dict):
        return f"{key}: " + "; ".join(f"{k}={v}" for k, v in entry.items())
    return f"{key}: {entry}"


def _resolve(name):
    safe = os.path.basename(str(name))
    path = os.path.join(SANDBOX_DIR, safe)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"No sandbox file named '{safe}'. Use list_files first.")
    return path


def list_files():
    try:
        names = sorted(os.listdir(SANDBOX_DIR))
    except OSError as exc:
        return f"Error listing files: {exc}"
    if not names:
        return "The sandbox directory is empty."
    return "\n".join(
        f"{name} ({os.path.getsize(os.path.join(SANDBOX_DIR, name))} bytes)" for name in names
    )


def read_file(name):
    path = _resolve(name)
    with open(path, encoding="utf-8") as fh:
        return fh.read(4000)


def count_lines(name):
    path = _resolve(name)
    with open(path, encoding="utf-8") as fh:
        return str(sum(1 for _ in fh))


_EXECUTE = {
    "calculator": calculator,
    "text_stats": text_stats,
    "lookup": lookup,
    "unit_convert": unit_convert,
    "date_shift": date_shift,
    "base_convert": base_convert,
    "sort_numbers": sort_numbers,
    "list_files": list_files,
    "read_file": read_file,
    "count_lines": count_lines,
}


def execute_tool(name, args):
    func = _EXECUTE.get(name)
    if func is None:
        return f"Unknown tool '{name}'."
    signature = inspect.signature(func)
    kwargs = {k: v for k, v in (args or {}).items() if k in signature.parameters}
    return str(func(**kwargs))
