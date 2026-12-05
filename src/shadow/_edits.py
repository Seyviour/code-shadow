import ast
import builtins
import copy
import keyword
import random
import string
import symtable
from collections import defaultdict
from dataclasses import replace
import black
from .rendering import BLACK_LINE_LENGTH, TAB_SIZE, Shadow, extract, normalize, shadow

_BLOCK_NODES, _INTEGER_LIMIT, _LOOP_ITERATIONS, _LOOP_DEPTH = (64, 1000, 8, 2)
_DONOR_ATTEMPTS = 128
MAX_INSERTIONS = 16
MIN_LINE_LENGTH = 10
_NAMESPACE_ACCESS = {
    "__builtins__",
    "__dict__",
    "__code__",
    "__annotations__",
    "f_code",
    "f_locals",
    "f_globals",
    "f_builtins",
    "dir",
    "eval",
    "exec",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
    "_getframe",
    "currentframe",
    "settrace",
    "setprofile",
}


def spelling_sensitive_nodes(tree):
    roots = []
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr):
            roots.append(node)
        elif isinstance(node, (ast.AnnAssign, ast.arg)) and node.annotation is not None:
            roots.append(node.annotation)
        elif (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.returns is not None
        ):
            roots.append(node.returns)
        elif isinstance(node, ast.TypeAlias):
            roots.append(node.value)
    return {node for root in roots for node in ast.walk(root)}


def observes_namespace(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in _NAMESPACE_ACCESS:
            return True
        if isinstance(node, ast.Attribute) and node.attr in _NAMESPACE_ACCESS:
            return True
        if isinstance(node, ast.alias) and (
            node.name == "*" or node.name in _NAMESPACE_ACCESS
        ):
            return True
    return False


def _reflective(nodes):
    names = {"dir", "eval", "exec", "globals", "locals", "vars"}
    return any(
        (
            isinstance(node, ast.Name)
            and node.id in names
            or (isinstance(node, ast.Attribute) and node.attr in names)
            or (isinstance(node, ast.alias) and node.name in names)
            for node in nodes
        )
    )


def _symbols(table):
    scopes = {}

    def collect(scope):
        for symbol in scope.get_symbols():
            scopes.setdefault(symbol.get_name(), []).append((scope, symbol))
        for child in scope.get_children():
            collect(child)

    collect(table)
    return scopes


def _fresh_name(rng, reserved):
    while True:
        name = "".join(rng.choices(string.ascii_lowercase, k=rng.randint(2, 12)))
        if name not in reserved:
            reserved.add(name)
            return name


def format_type1(source, line_length, original=None):
    try:
        if original is None:
            original = ast.dump(ast.parse(source))
        formatted = black.format_str(source, mode=black.Mode(line_length=line_length))
        if original == ast.dump(ast.parse(formatted)):
            return formatted
    except (SyntaxError, black.InvalidInput):
        pass
    return source


def _type1(source, rng):
    return format_type1(source, rng.randint(40, BLACK_LINE_LENGTH))


def _type2(source, rng):
    try:
        tree = ast.parse(source)
        table = symtable.symtable(source, "<augmentation>", "exec")
    except SyntaxError:
        return source
    nodes = list(ast.walk(tree))
    if _reflective(nodes) or observes_namespace(tree):
        return source
    excluded = set()
    for node in nodes:
        if isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)):
            excluded.add(node.name)
        elif isinstance(node, ast.MatchMapping):
            excluded.add(node.rest)
    scopes = _symbols(table)
    reserved = set(scopes) | set(dir(builtins)) | set(keyword.kwlist)
    replacements = {}
    for name, occurrences in sorted(scopes.items()):
        if len(occurrences) != 1 or name in excluded or name.startswith("__"):
            continue
        scope, symbol = occurrences[0]
        if (
            scope.get_type() not in {"module", "function"}
            or name in dir(builtins)
            or (not symbol.is_assigned())
            or symbol.is_imported()
            or symbol.is_parameter()
            or symbol.is_namespace()
            or symbol.is_free()
            or symbol.is_nonlocal()
            or symbol.is_declared_global()
        ):
            continue
        replacements[name] = _fresh_name(rng, reserved)
    lines = source.encode("utf-8").splitlines(keepends=True)
    names = [
        node for node in nodes if isinstance(node, ast.Name) and node.id in replacements
    ]
    for node in sorted(names, key=lambda n: (n.lineno, n.col_offset), reverse=True):
        line = lines[node.lineno - 1]
        lines[node.lineno - 1] = (
            line[: node.col_offset]
            + replacements[node.id].encode("utf-8")
            + line[node.end_col_offset :]
        )
    renamed = b"".join(lines).decode("utf-8")
    for node in names:
        node.id = replacements[node.id]
    try:
        if ast.dump(tree) == ast.dump(ast.parse(renamed)):
            return renamed
    except SyntaxError:
        pass
    return source


def _insert_statements(source, tree, rng, addition):
    minimum = 0
    if tree.body and isinstance(tree.body[0], ast.Expr):
        value = tree.body[0].value
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            minimum = tree.body[0].end_lineno
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            minimum = max(minimum, node.end_lineno)
    lines = source.encode("utf-8").splitlines(keepends=True)
    boundaries = sorted(
        {node.end_lineno for node in tree.body if node.end_lineno >= minimum}
    )
    boundary = rng.choice(boundaries) if boundaries else len(lines)
    prefix = b"".join(lines[:boundary])
    if prefix and (not prefix.endswith(b"\n")):
        prefix += b"\n"
    return (prefix + addition.encode("utf-8") + b"".join(lines[boundary:])).decode(
        "utf-8"
    )


def _literal_assignments(source):
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    assignments = []
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            continue
        if any(
            (
                isinstance(value, (ast.Name, ast.Call, ast.Attribute))
                for value in ast.walk(node.value)
            )
        ):
            continue
        try:
            ast.literal_eval(node.value)
        except (ValueError, TypeError):
            continue
        assignments.append(node)
    return assignments


def _sample_donors(donors, rng, exclude):
    available = len(donors) - int(exclude is not None)
    for _ in range(_DONOR_ATTEMPTS):
        index = rng.randrange(available)
        if exclude is not None and index >= exclude:
            index += 1
        yield donors[index]


def _type3_assignments(source, rng, donors, exclude):
    if not donors:
        return source
    available = len(donors) - int(exclude is not None)
    if available <= 0:
        return source
    try:
        tree = ast.parse(source)
        table = symtable.symtable(source, "<augmentation>", "exec")
    except SyntaxError:
        return source
    if _reflective(ast.walk(tree)):
        return source
    reserved = set(_symbols(table)) | set(dir(builtins)) | set(keyword.kwlist)
    additions = []
    for _ in range(rng.randint(1, 3)):
        for donor in _sample_donors(donors, rng, exclude):
            candidates = [
                entry for entry in donor if reserved.isdisjoint(entry["names"])
            ]
            if candidates:
                break
        else:
            return source
        assignment = rng.choice(candidates)
        reserved.update(assignment["names"])
        additions.append(assignment["code"])
    return _insert_statements(source, tree, rng, "\n".join(additions) + "\n")


def _integer_literal(node):
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _integer_literal(node.operand)
        if value is not None:
            return -value if isinstance(node.op, ast.USub) else value
    return None


def _numeric_expression(node):
    literal = _integer_literal(node)
    if literal is not None:
        return abs(literal) <= _INTEGER_LIMIT
    if isinstance(node, ast.Name):
        return node.id != "range"
    if isinstance(node, ast.UnaryOp) and isinstance(
        node.op, (ast.UAdd, ast.USub, ast.Not)
    ):
        return _numeric_expression(node.operand)
    if isinstance(node, ast.BoolOp):
        return all((_numeric_expression(value) for value in node.values))
    if isinstance(node, ast.Compare):
        return all(
            (
                isinstance(op, (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE))
                for op in node.ops
            )
        ) and all(
            (_numeric_expression(value) for value in [node.left, *node.comparators])
        )
    if isinstance(node, ast.BinOp) and isinstance(
        node.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod)
    ):
        left, right = (_integer_literal(node.left), _integer_literal(node.right))
        if isinstance(node.op, ast.Mult) and left is None and (right is None):
            return False
        if isinstance(node.op, (ast.FloorDiv, ast.Mod)) and right in (None, 0):
            return False
        return _numeric_expression(node.left) and _numeric_expression(node.right)
    return False


def _numeric_ranges(block):
    nodes = list(ast.walk(block))
    if len(nodes) > _BLOCK_NODES:
        return None
    assigned = {
        node.id
        for node in nodes
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
    }
    loops = []

    def statements(body, depth=0):
        for node in body:
            match node:
                case ast.Assign(targets=[ast.Name(id=name)], value=value):
                    if name == "range" or not _numeric_expression(value):
                        return False
                case ast.AugAssign(target=ast.Name() as target, op=op, value=value):
                    if not _numeric_expression(
                        ast.BinOp(left=target, op=op, right=value)
                    ):
                        return False
                case ast.If(test=test, body=body, orelse=orelse):
                    if (
                        not _numeric_expression(test)
                        or not statements(body, depth)
                        or (not statements(orelse, depth))
                    ):
                        return False
                case ast.For(
                    target=ast.Name(id=name),
                    iter=ast.Call(func=ast.Name(id="range"), args=args, keywords=[]),
                    body=body,
                    orelse=orelse,
                ):
                    if (
                        name == "range"
                        or depth >= _LOOP_DEPTH
                        or (not 1 <= len(args) <= 3)
                    ):
                        return False
                    arguments = []
                    for arg in args:
                        if (
                            isinstance(arg, ast.Name)
                            and arg.id not in assigned
                            and (arg.id != "range")
                        ):
                            arguments.append(arg.id)
                        else:
                            value = _integer_literal(arg)
                            if value is None or abs(value) > _INTEGER_LIMIT:
                                return False
                            arguments.append(value)
                    loops.append(arguments)
                    if not statements(body, depth + 1) or not statements(
                        orelse, depth + 1
                    ):
                        return False
                case _:
                    return False
        return True

    return loops if statements([block]) else None


def _numeric_blocks(source):
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    candidates = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.For, ast.If)):
            loops = _numeric_ranges(node)
            if loops is not None:
                candidates.append((node, loops))
    return candidates


def build_insertions(source, seed):
    rng = random.Random(seed)
    reserved = set(dir(builtins)) | set(keyword.kwlist)
    insertions = {name: [] for name in DONOR_TRANSFORMS}
    for assignment in _literal_assignments(source):
        reserved.add(assignment.targets[0].id)
        name = _fresh_name(rng, reserved)
        assignment.targets[0].id = name
        insertions["type3_assignments"].append(
            {"code": ast.unparse(assignment), "names": [name], "uses_range": False}
        )
    for candidate, loops in _numeric_blocks(source):
        block = copy.deepcopy(candidate)
        nodes = list(ast.walk(block))
        name_nodes = [
            node for node in nodes if isinstance(node, ast.Name) and node.id != "range"
        ]
        names = {node.id for node in name_nodes}
        reads = {node.id for node in name_nodes if isinstance(node.ctx, ast.Load)}
        reads.update(
            (node.target.id for node in nodes if isinstance(node, ast.AugAssign))
        )
        inputs = {name: rng.randint(1, 3) for name in sorted(reads)}
        bounds = [
            [inputs[arg] if isinstance(arg, str) else arg for arg in args]
            for args in loops
        ]
        if any(
            (
                len(args) == 3 and args[2] == 0 or len(range(*args)) > _LOOP_ITERATIONS
                for args in bounds
            )
        ):
            continue
        reserved.update(names)
        replacements = {name: _fresh_name(rng, reserved) for name in sorted(names)}
        for node in name_nodes:
            node.id = replacements[node.id]
        initializers = [
            f"{replacements[name]} = {value}" for name, value in inputs.items()
        ]
        insertions["type3_statements"].append(
            {
                "code": "\n".join([*initializers, ast.unparse(block)]),
                "names": sorted(replacements.values()),
                "uses_range": bool(loops),
            }
        )
    return insertions


def _type3_statements(source, rng, donors, exclude):
    if not donors:
        return source
    available = len(donors) - int(exclude is not None)
    if available <= 0:
        return source
    try:
        tree = ast.parse(source)
        table = symtable.symtable(source, "<augmentation>", "exec")
    except SyntaxError:
        return source
    nodes = list(ast.walk(tree))
    if _reflective(nodes) or any(
        (
            isinstance(node, ast.ImportFrom)
            and any((alias.name == "*" for alias in node.names))
            for node in nodes
        )
    ):
        return source
    symbols = _symbols(table)
    range_rebound = any(
        (
            symbol.is_assigned() or symbol.is_imported() or symbol.is_parameter()
            for _, symbol in symbols.get("range", [])
        )
    ) or any(
        (
            isinstance(node, ast.Attribute)
            and node.attr == "range"
            and isinstance(node.ctx, (ast.Store, ast.Del))
            for node in nodes
        )
    )
    reserved = set(symbols) | set(dir(builtins)) | set(keyword.kwlist)
    for donor in _sample_donors(donors, rng, exclude):
        candidates = [
            entry
            for entry in donor
            if reserved.isdisjoint(entry["names"])
            and (not (entry["uses_range"] and range_rebound))
        ]
        if not candidates:
            continue
        entry = rng.choice(candidates)
        return _insert_statements(source, tree, rng, entry["code"] + "\n")
    return source


def _parse(source):
    try:
        return ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return None


def _verified(original, lines, expected):
    edited = b"".join(lines).decode("utf-8")
    parsed = _parse(edited)
    if parsed is None:
        return original
    try:
        compile(parsed, "<svajlenko>", "exec", dont_inherit=True)
        if ast.dump(parsed) == ast.dump(expected):
            return edited
    except (SyntaxError, ValueError, RecursionError):
        pass
    return original


def blank_line(source, rng):
    tree = _parse(source)
    if tree is None:
        return source
    boundaries = []
    for node in ast.walk(tree):
        for _, suite in ast.iter_fields(node):
            if (
                not isinstance(suite, list)
                or not suite
                or (not isinstance(suite[0], ast.stmt))
            ):
                continue
            for before, after in zip(suite, suite[1:]):
                decorators = getattr(after, "decorator_list", ())
                start = decorators[0].lineno if decorators else after.lineno
                if before.end_lineno + 1 == start:
                    boundaries.append(before.end_lineno)
    if not boundaries:
        return source
    lines = source.encode().splitlines(keepends=True)
    boundary = rng.choice(boundaries)
    previous = lines[boundary - 1]
    lines.insert(boundary, b"\r\n" if previous.endswith(b"\r\n") else previous[-1:])
    return _verified(source, lines, tree)


def _literal_ranges(tree):
    protected = spelling_sensitive_nodes(tree)
    scopes = (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    for scope in ast.walk(tree):
        if (
            isinstance(scope, scopes)
            and ast.get_docstring(scope, clean=False) is not None
        ):
            protected.add(scope.body[0].value)
    ranges = defaultdict(list)
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and type(node.value) in (int, float, complex, str)
            and (node not in protected)
            and (node.lineno == node.end_lineno)
        ):
            ranges[node.lineno - 1].append(
                (node.col_offset, node.end_col_offset, isinstance(node.value, str))
            )
    return ranges


def literal_view(
    source: str, *, normalize=normalize, number_width=1, string_width=3
) -> tuple[str, Shadow]:
    tree = _parse(source)
    ranges = _literal_ranges(tree) if tree is not None else {}
    if not ranges:
        return (source, normalize(extract(source)))
    lines = source.encode().splitlines(keepends=True)
    number = b"0" * number_width
    string_body = b"s" * (string_width - 2)
    number_categories = {}
    for row, literals in ranges.items():
        line, display = (lines[row], bytearray())
        previous = 0
        for start, stop, is_string in sorted(literals):
            display.extend(line[previous:start])
            spelling = line[start:stop]
            if is_string:
                quote = spelling.lstrip(b"rRuU")[:1]
                display.extend(quote + string_body + quote)
            else:
                col = len(display.decode().expandtabs(TAB_SIZE))
                number_categories[row, col] = extract(spelling.decode())[0].category
                display.extend(number)
                if line[stop : stop + 1] == b".":
                    display.extend(b" ")
            previous = stop
        display.extend(line[previous:])
        lines[row] = bytes(display)
    text = b"".join(lines).decode()
    spans = extract(text)
    for i, span in enumerate(spans):
        category = number_categories.get((span.row, span.col))
        if category is not None:
            spans[i] = replace(span, category=category)
    return (text, normalize(spans))


def statement_boundaries(source):
    tree = _parse(source)
    if tree is None:
        return 0
    count = 0
    for node in ast.walk(tree):
        for _, suite in ast.iter_fields(node):
            if (
                not isinstance(suite, list)
                or not suite
                or (not isinstance(suite[0], ast.stmt))
            ):
                continue
            for before, after in zip(suite, suite[1:]):
                decorators = getattr(after, "decorator_list", ())
                start = decorators[0].lineno if decorators else after.lineno
                count += before.end_lineno + 1 == start
    return count


def shadow_rows(source):
    return len({span.row for span in shadow(source)})


def blank_line_share(source, rng, count_rng, share):
    boundaries = statement_boundaries(source)
    if not boundaries:
        return source
    expected = share * boundaries
    lines = int(expected) + (count_rng.random() < expected - int(expected))
    for _ in range(max(1, lines)):
        source = blank_line(source, rng)
    return source


def type1_share(source, count_rng, share):
    lengths = sorted(
        (len(line) for line in source.splitlines() if line.strip()), reverse=True
    )
    if not lengths or lengths[0] <= MIN_LINE_LENGTH:
        return source
    expected = share * len(lengths)
    over = max(1, int(expected) + (count_rng.random() < expected - int(expected)))
    limit = lengths[min(over, len(lengths)) - 1] - 1
    return format_type1(source, max(limit, MIN_LINE_LENGTH))


def insertion_share(source, rng, share, insert, donors, receiver):
    original = shadow_rows(source)
    for _ in range(MAX_INSERTIONS):
        edited = insert(source, rng, donors, receiver)
        if edited == source:
            break
        source = edited
        if shadow_rows(source) - original >= share * original:
            break
    return source


DONOR_TRANSFORMS = {
    "type3_assignments": _type3_assignments,
    "type3_statements": _type3_statements,
}
