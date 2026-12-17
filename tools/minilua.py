"""A small Lua 5.1 interpreter, so that the mod scripts can be checked without starting the game.

It also understands the type annotations in Firaxis' scripts (local x:number = 1). Not supported: Firaxis'
"structure" declarations, coroutines, and the pattern items that no script here uses (%b, %f, back references).

  env = Lua()
  env.globals["print"] = ...            # plain Python functions; a list as result means several values
  env.run_file("script.lua")
  env.globals["SomeFunction"](1, "a")   # returns a list of results
"""
import re
import sys

sys.setrecursionlimit(20000)

KEYWORDS = {"and", "break", "do", "else", "elseif", "end", "false", "for", "function", "if", "in", "local", "nil",
            "not", "or", "repeat", "return", "then", "true", "until", "while"}
TOKEN = re.compile(r"""
    (?P<space>\s+|--\[(?P<c1>=*)\[.*?\](?P=c1)\]|--[^\n]*)
  | (?P<long>\[(?P<s1>=*)\[.*?\](?P=s1)\])
  | (?P<number>0[xX][0-9a-fA-F]+|(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)
  | (?P<name>[A-Za-z_]\w*)
  | (?P<string>"(?:[^"\\\n]|\\.|\\\n)*"|'(?:[^'\\\n]|\\.|\\\n)*')
  | (?P<op>\.\.\.|\.\.|==|~=|<=|>=|[-+*/%^\#<>=(){}\[\];:,.])
""", re.X | re.S)
ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "a": "\a", "b": "\b", "f": "\f", "v": "\v", "\n": "\n"}


class LuaError(Exception):
    def __init__(self, value, where=None):
        super().__init__(value)
        self.value = value
        self.where = where

    def __str__(self):
        return "%s%s" % (self.where + ": " if self.where else "", to_text(self.value))


class Table:
    __slots__ = ("data", "meta")

    def __init__(self, data=None):
        self.data = data if data is not None else {}
        self.meta = None

    def get(self, key):
        return self.data.get(normal_key(key))

    def set(self, key, value):
        if key is None:
            raise LuaError("table index is nil")
        key = normal_key(key)
        if value is None:
            self.data.pop(key, None)
        else:
            self.data[key] = value

    def length(self):
        n = 0
        while (n + 1) in self.data:
            n += 1
        return n

    def items_list(self):
        return [self.data[i + 1] for i in range(self.length())]


def normal_key(key):
    if isinstance(key, bool):
        return ("bool", key)  # Python treats True and 1 as the same key
    if isinstance(key, float) and key.is_integer():
        return int(key)
    return key


def lua_key(key):
    return key[1] if isinstance(key, tuple) else key


def table_from(value):
    """Python lists and dicts to Lua tables, recursively."""
    if isinstance(value, dict):
        return Table({normal_key(k): table_from(v) for k, v in value.items() if v is not None})
    if isinstance(value, (list, tuple)):
        return Table({i + 1: table_from(v) for i, v in enumerate(value)})
    return value


class Block(list):
    pass


class BreakLoop(Exception):
    pass


class ReturnValue(Exception):
    def __init__(self, values):
        self.values = values


class Scope:
    __slots__ = ("names", "parent")

    def __init__(self, parent=None):
        self.names = {}
        self.parent = parent

    def find(self, name):
        scope = self
        while scope is not None:
            if name in scope.names:
                return scope
            scope = scope.parent
        return None


def to_text(value):
    if value is None:
        return "nil"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, float):
        if value.is_integer() and abs(value) < 1e15:
            return str(int(value))
        return "%.14g" % value
    if isinstance(value, (int, str)):
        return str(value)
    return "%s: %08X" % (type_name(value), id(value) & 0xFFFFFFFF)


def type_name(value):
    if value is None:
        return "nil"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, Table):
        return "table"
    return "function" if callable(value) else "userdata"


def to_number(value, base=None):
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        text = value.strip()
        try:
            if base:
                return int(text, int(base))
            return int(text, 0) if re.fullmatch(r"[-+]?(0[xX][0-9a-fA-F]+|[1-9]\d*|0)", text) else float(text)
        except ValueError:
            return None
    return None


def truth(value):
    return value is not None and value is not False


class Parser:
    def __init__(self, text, name):
        self.name = name
        self.tokens = []
        line, position = 1, 0
        if text.startswith("#"):
            text = "--" + text
        while position < len(text):
            match = TOKEN.match(text, position)
            if not match:
                raise LuaError("unexpected character %r" % text[position], "%s:%d" % (name, line))
            kind = match.lastgroup if match.lastgroup not in ("c1", "s1") else None
            for group in ("space", "long", "number", "name", "string", "op"):
                if match.group(group) is not None:
                    kind = group
            value = match.group()
            if kind == "long":
                inner = value[value.index("[", 1) + 1:]
                value = inner[:inner.rindex("]", 0, len(inner) - 1)]
                kind, value = "string", value[1:] if value.startswith("\n") else value
            elif kind == "string":
                value = re.sub(r"\\(\d{1,3}|.|\n)", lambda m: chr(int(m[1])) if m[1].isdigit() else ESCAPES.get(m[1], m[1]), value[1:-1], flags=re.S)
            elif kind == "number":
                value = int(value, 16) if value[:2] in ("0x", "0X") else (int(value) if value.isdigit() else float(value))
            elif kind == "name" and value in KEYWORDS:
                kind = "op"
            if kind != "space":
                self.tokens.append((kind, value, line))
            line += match.group().count("\n")
            position = match.end()
        self.tokens.append(("end", "<end of file>", line))
        self.i = 0

    # -- helpers
    def peek(self, value):
        kind, text, _ = self.tokens[self.i]
        return kind == "op" and text == value

    def accept(self, value):
        if self.peek(value):
            self.i += 1
            return True
        return False

    def fail(self, message):
        raise LuaError("%s near '%s'" % (message, self.tokens[self.i][1]), "%s:%d" % (self.name, self.tokens[self.i][2]))

    def expect(self, value):
        if not self.accept(value):
            self.fail("'%s' expected" % value)

    def identifier(self):
        kind, text, _ = self.tokens[self.i]
        if kind != "name":
            self.fail("name expected")
        self.i += 1
        return text

    def line(self):
        return self.tokens[self.i][2]

    def annotation(self):
        """Skips a type annotation such as :number or :table."""
        if self.peek(":"):
            self.i += 1
            if not (self.accept("function") or self.accept("nil")):
                self.identifier()

    # -- statements
    def chunk(self):
        body = self.block()
        if self.tokens[self.i][0] != "end":
            self.fail("statement expected")
        return body

    def block(self):
        body = Block()
        while True:
            kind, text, line = self.tokens[self.i]
            if kind == "end" or (kind == "op" and text in ("end", "else", "elseif", "until")):
                return body
            if self.accept("return"):
                values = []
                kind, text, _ = self.tokens[self.i]
                if not (kind == "end" or (kind == "op" and text in ("end", "else", "elseif", "until", ";"))):
                    values = self.expressions()
                self.accept(";")
                body.append((line, "return", values))
                kind, text, _ = self.tokens[self.i]
                if not (kind == "end" or (kind == "op" and text in ("end", "else", "elseif", "until"))):
                    self.fail("'end' expected after return")
                return body
            if self.accept(";"):
                continue
            statement = self.statement(line)
            self.accept(";")
            if statement is not None:
                body.append((line,) + statement)

    def statement(self, line):
        if self.accept("break"):
            return ("break",)
        if self.accept("do"):
            body = self.block()
            self.expect("end")
            return ("do", body)
        if self.accept("while"):
            condition = self.expression()
            self.expect("do")
            body = self.block()
            self.expect("end")
            return ("while", condition, body)
        if self.accept("repeat"):
            body = self.block()
            self.expect("until")
            return ("repeat", body, self.expression())
        if self.accept("if"):
            branches = []
            condition = self.expression()
            self.expect("then")
            branches.append((condition, self.block()))
            while self.accept("elseif"):
                condition = self.expression()
                self.expect("then")
                branches.append((condition, self.block()))
            otherwise = self.block() if self.accept("else") else None
            self.expect("end")
            return ("if", branches, otherwise)
        if self.accept("for"):
            names = [self.identifier()]
            self.annotation()
            if self.accept("="):
                first = self.expression()
                self.expect(",")
                last = self.expression()
                step = self.expression() if self.accept(",") else ("value", 1)
                self.expect("do")
                body = self.block()
                self.expect("end")
                return ("fornum", names[0], first, last, step, body)
            while self.accept(","):
                names.append(self.identifier())
                self.annotation()
            self.expect("in")
            values = self.expressions()
            self.expect("do")
            body = self.block()
            self.expect("end")
            return ("forin", names, values, body)
        if self.accept("function"):
            target = ("name", self.identifier())
            method = False
            while self.peek(".") or self.peek(":"):
                method = self.tokens[self.i][1] == ":"
                self.i += 1
                target = ("index", target, ("value", self.identifier()))
                if method:
                    break
            return ("assign", [target], [self.function_body(method, line)])
        if self.accept("local"):
            if self.accept("function"):
                name = self.identifier()
                return ("localfunction", name, self.function_body(False, line))
            names = [self.identifier()]
            self.annotation()
            while self.accept(","):
                names.append(self.identifier())
                self.annotation()
            return ("local", names, self.expressions() if self.accept("=") else [])
        expression = self.suffixed()
        if self.peek("=") or self.peek(","):
            targets = [expression]
            while self.accept(","):
                targets.append(self.suffixed())
            self.expect("=")
            for target in targets:
                if target[0] not in ("name", "index"):
                    self.fail("cannot assign to this expression")
            return ("assign", targets, self.expressions())
        if expression[0] not in ("call", "method"):
            self.fail("syntax error")
        return ("expression", expression)

    # -- expressions
    def expressions(self):
        values = [self.expression()]
        while self.accept(","):
            values.append(self.expression())
        return values

    LEVELS = [("or",), ("and",), ("<", ">", "<=", ">=", "~=", "=="), ("..",), ("+", "-"), ("*", "/", "%")]

    def expression(self, level=0):
        if level == len(self.LEVELS):
            return self.unary()
        left = self.expression(level + 1)
        while True:
            kind, text, line = self.tokens[self.i]
            if kind != "op" or text not in self.LEVELS[level]:
                return left
            self.i += 1
            if text == "..":  # right associative
                return ("binary", "..", left, self.expression(level), line)
            left = ("binary", text, left, self.expression(level + 1), line)

    def unary(self):
        line = self.line()
        for operator in ("not", "-", "#"):
            if self.accept(operator):
                return ("unary", operator, self.unary(), line)
        base = self.simple()
        if self.accept("^"):
            return ("binary", "^", base, self.unary(), line)
        return base

    def simple(self):
        kind, text, line = self.tokens[self.i]
        if kind in ("string", "number"):
            self.i += 1
            return ("value", text)
        if kind == "op":
            for word, value in (("nil", None), ("true", True), ("false", False)):
                if text == word:
                    self.i += 1
                    return ("value", value)
            if text == "...":
                self.i += 1
                return ("varargs",)
            if text == "{":
                return self.constructor()
            if text == "function":
                self.i += 1
                return self.function_body(False, line)
        return self.suffixed()

    def suffixed(self):
        kind, text, line = self.tokens[self.i]
        if self.accept("("):
            result = ("single", self.expression())
            self.expect(")")
        elif kind == "name":
            result = ("name", self.identifier())
        else:
            self.fail("unexpected symbol")
        while True:
            kind, text, line = self.tokens[self.i]
            if self.accept("."):
                result = ("index", result, ("value", self.identifier()))
            elif self.accept("["):
                result = ("index", result, self.expression())
                self.expect("]")
            elif self.peek(":") and self.tokens[self.i + 1][0] == "name" and self.is_call(self.tokens[self.i + 2]):
                self.i += 1
                name = self.identifier()
                result = ("method", result, name, self.arguments(), line)
            elif self.is_call(self.tokens[self.i]):
                result = ("call", result, self.arguments(), line)
            else:
                return result

    @staticmethod
    def is_call(token):
        return token[0] == "string" or (token[0] == "op" and token[1] in ("(", "{"))

    def arguments(self):
        kind, text, _ = self.tokens[self.i]
        if kind == "string":
            self.i += 1
            return [("value", text)]
        if self.peek("{"):
            return [self.constructor()]
        self.expect("(")
        values = [] if self.peek(")") else self.expressions()
        self.expect(")")
        return values

    def constructor(self):
        self.expect("{")
        items = []
        while not self.peek("}"):
            kind, text, _ = self.tokens[self.i]
            following = self.tokens[self.i + 1]
            if self.accept("["):
                key = self.expression()
                self.expect("]")
                self.expect("=")
                items.append((key, self.expression()))
            elif kind == "name" and following[0] == "op" and following[1] == "=":
                self.i += 2
                items.append((("value", text), self.expression()))
            else:
                items.append((None, self.expression()))
            if not (self.accept(",") or self.accept(";")):
                break
        self.expect("}")
        return ("table", items)

    def function_body(self, method, line):
        self.expect("(")
        names = ["self"] if method else []
        varargs = False
        while not self.peek(")"):
            if self.accept("..."):
                varargs = True
            else:
                names.append(self.identifier())
                self.annotation()
            if not self.accept(","):
                break
        self.expect(")")
        self.annotation()
        body = self.block()
        self.expect("end")
        return ("function", names, varargs, body, line)


class Lua:
    def __init__(self):
        self.globals = {}
        self.name = "?"
        self.line = 0
        self.add_library()

    # -- running
    def run_file(self, path, encoding="utf-8-sig"):
        with open(path, encoding=encoding, errors="replace") as f:
            return self.run(f.read(), path.replace("\\", "/").rsplit("/", 1)[-1])

    def run(self, text, name="chunk"):
        tree = Parser(text, name).chunk()
        return self.make_function([], True, tree, None, name)()

    def make_function(self, names, varargs, body, scope, name):
        def function(*args):
            inner = Scope(scope)
            for i, parameter in enumerate(names):
                inner.names[parameter] = args[i] if i < len(args) else None
            if varargs:
                inner.names["..."] = list(args[len(names):])
            before = self.name, self.line
            self.name = name
            try:
                self.block(body, inner)
            except ReturnValue as result:
                return result.values
            except LuaError as error:
                if error.where is None:
                    error.where = "%s:%d" % (self.name, self.line)
                raise
            except (BreakLoop, RecursionError):
                raise
            except Exception as error:  # a mistake in a Python function of the test
                raise LuaError("%s: %s" % (type(error).__name__, error), "%s:%d" % (self.name, self.line)) from error
            finally:
                self.name, self.line = before
            return []
        return function

    def block(self, body, scope):
        for statement in body:
            self.line = statement[0]
            getattr(self, "do_" + statement[1])(scope, *statement[2:])

    def do_do(self, scope, body):
        self.block(body, Scope(scope))

    def do_break(self, scope):
        raise BreakLoop()

    def do_return(self, scope, values):
        raise ReturnValue(self.values(values, scope))

    def do_expression(self, scope, expression):
        self.multiple(expression, scope)

    def do_while(self, scope, condition, body):
        try:
            while truth(self.value(condition, scope)):
                self.block(body, Scope(scope))
        except BreakLoop:
            pass

    def do_repeat(self, scope, body, condition):
        try:
            while True:
                inner = Scope(scope)
                self.block(body, inner)
                if truth(self.value(condition, inner)):
                    break
        except BreakLoop:
            pass

    def do_if(self, scope, branches, otherwise):
        for condition, body in branches:
            if truth(self.value(condition, scope)):
                return self.block(body, Scope(scope))
        if otherwise is not None:
            self.block(otherwise, Scope(scope))

    def do_fornum(self, scope, name, first, last, step, body):
        i, end, by = (self.number(self.value(e, scope), "'for' value") for e in (first, last, step))
        try:
            while (i <= end) if by > 0 else (i >= end):
                inner = Scope(scope)
                inner.names[name] = i
                self.block(body, inner)
                i += by
        except BreakLoop:
            pass

    def do_forin(self, scope, names, values, body):
        function, state, control = (self.values(values, scope) + [None] * 3)[:3]
        try:
            while True:
                results = self.call(function, [state, control])
                control = results[0] if results else None
                if control is None:
                    return
                inner = Scope(scope)
                for i, name in enumerate(names):
                    inner.names[name] = results[i] if i < len(results) else None
                self.block(body, inner)
        except BreakLoop:
            pass

    def do_local(self, scope, names, values):
        results = self.values(values, scope)
        for i, name in enumerate(names):
            scope.names[name] = results[i] if i < len(results) else None

    def do_localfunction(self, scope, name, function):
        scope.names[name] = None
        scope.names[name] = self.value(function, scope)

    def do_assign(self, scope, targets, values):
        results = self.values(values, scope)
        places = []
        for target in targets:
            if target[0] == "index":
                places.append((self.value(target[1], scope), self.value(target[2], scope)))
            else:
                places.append(target[1])
        for i, place in enumerate(places):
            value = results[i] if i < len(results) else None
            if isinstance(place, tuple):
                self.set_index(place[0], place[1], value)
            else:
                found = scope.find(place)
                if found is not None:
                    found.names[place] = value
                elif value is None:
                    self.globals.pop(place, None)
                else:
                    self.globals[place] = value

    # -- values
    def values(self, expressions, scope):
        results = []
        for i, expression in enumerate(expressions):
            if i == len(expressions) - 1:
                results.extend(self.multiple(expression, scope))
            else:
                results.append(self.value(expression, scope))
        return results

    def multiple(self, expression, scope):
        kind = expression[0]
        if kind == "call":
            function = self.value(expression[1], scope)
            arguments = self.values(expression[2], scope)
            self.line = expression[3]
            return self.call(function, arguments, expression[1])
        if kind == "method":
            target = self.value(expression[1], scope)
            self.line = expression[4]
            function = self.index(target, expression[2])
            arguments = self.values(expression[3], scope)
            self.line = expression[4]
            return self.call(function, [target] + arguments, expression)
        if kind == "varargs":
            found = scope.find("...")
            return list(found.names["..."]) if found else []
        return [self.value(expression, scope)]

    def describe(self, expression):
        if expression is None:
            return "a value"
        if expression[0] == "name":
            return "'%s'" % expression[1]
        if expression[0] == "index" and expression[2][0] == "value":
            return "'%s.%s'" % (self.describe(expression[1]).strip("'"), expression[2][1])
        if expression[0] == "method":
            return "method '%s'" % expression[2]
        return "a value"

    def call(self, function, arguments, expression=None):
        if isinstance(function, Table) and function.meta is not None and function.meta.get("__call") is not None:
            return self.call(function.meta.get("__call"), [function] + arguments)
        if not callable(function):
            raise LuaError("attempt to call %s (a %s value)" % (self.describe(expression), type_name(function)))
        result = function(*arguments)
        return result if isinstance(result, list) else [] if result is None else [result]

    def value(self, expression, scope):
        kind = expression[0]
        if kind == "value":
            return expression[1]
        if kind == "name":
            found = scope.find(expression[1])
            return found.names[expression[1]] if found is not None else self.globals.get(expression[1])
        if kind == "index":
            target = self.value(expression[1], scope)
            if target is None:
                raise LuaError("attempt to index %s (a nil value)" % self.describe(expression[1]))
            return self.index(target, self.value(expression[2], scope))
        if kind in ("call", "method", "varargs"):
            results = self.multiple(expression, scope)
            return results[0] if results else None
        if kind == "single":
            return self.value(expression[1], scope)
        if kind == "function":
            return self.make_function(expression[1], expression[2], expression[3], scope, self.name)
        if kind == "table":
            table, n = Table(), 1
            for position, (key, item) in enumerate(expression[1]):
                if key is not None:
                    table.set(self.value(key, scope), self.value(item, scope))
                elif position == len(expression[1]) - 1:
                    for value in self.multiple(item, scope):
                        table.set(n, value)
                        n += 1
                else:
                    table.set(n, self.value(item, scope))
                    n += 1
            return table
        if kind == "unary":
            return self.unary(expression, scope)
        return self.binary(expression, scope)

    def unary(self, expression, scope):
        _, operator, operand, line = expression
        value = self.value(operand, scope)
        self.line = line
        if operator == "not":
            return not truth(value)
        if operator == "-":
            return -self.number(value, self.describe(operand))
        if isinstance(value, str):
            return len(value)
        if isinstance(value, Table):
            return value.length()
        raise LuaError("attempt to get length of %s (a %s value)" % (self.describe(operand), type_name(value)))

    def binary(self, expression, scope):
        _, operator, left, right, line = expression
        a = self.value(left, scope)
        if operator == "and":
            return self.value(right, scope) if truth(a) else a
        if operator == "or":
            return a if truth(a) else self.value(right, scope)
        b = self.value(right, scope)
        self.line = line
        if operator in ("==", "~="):
            same = type_name(a) == type_name(b) and (a == b if isinstance(a, (int, float, str)) or a is None else a is b)
            return same == (operator == "==")
        if operator == "..":
            for value, side in ((a, left), (b, right)):
                if isinstance(value, bool) or not isinstance(value, (str, int, float)):
                    raise LuaError("attempt to concatenate %s (a %s value)" % (self.describe(side), type_name(value)))
            return to_text(a) + to_text(b)
        if operator in ("<", ">", "<=", ">="):
            if not (type_name(a) == type_name(b) and type_name(a) in ("number", "string")):
                raise LuaError("attempt to compare %s with %s" % (type_name(a), type_name(b)))
            return {"<": a < b, ">": a > b, "<=": a <= b, ">=": a >= b}[operator]
        a, b = self.number(a, self.describe(left)), self.number(b, self.describe(right))
        if operator == "+":
            return a + b
        if operator == "-":
            return a - b
        if operator == "*":
            return a * b
        if operator == "^":
            return float(a) ** b
        if b == 0:
            return float("nan") if operator == "%" or a == 0 else float("inf") if a > 0 else float("-inf")
        return a % b if operator == "%" else (a // b if isinstance(a, int) and isinstance(b, int) and a % b == 0 else a / b)

    def number(self, value, what):
        result = to_number(value)
        if result is None:
            raise LuaError("attempt to perform arithmetic on %s (a %s value)" % (what, type_name(value)))
        return result

    def index(self, target, key):
        if isinstance(target, Table):
            value = target.get(key)
            if value is None and target.meta is not None:
                fallback = target.meta.get("__index")
                if isinstance(fallback, Table):
                    return self.index(fallback, key)
                if fallback is not None:
                    return (self.call(fallback, [target, key]) or [None])[0]
            return value
        if isinstance(target, str):
            return self.globals["string"].get(key)
        if hasattr(target, "lua_get"):
            return target.lua_get(key)
        raise LuaError("attempt to index a %s value (field '%s')" % (type_name(target), to_text(key)))

    def set_index(self, target, key, value):
        if isinstance(target, Table):
            handler = target.meta.get("__newindex") if target.meta is not None and target.get(key) is None else None
            if handler is not None:
                self.call(handler, [target, key, value])
            else:
                target.set(key, value)
        elif hasattr(target, "lua_set"):
            target.lua_set(key, value)
        else:
            raise LuaError("attempt to index a %s value (field '%s')" % (type_name(target), to_text(key)))

    # -- the standard library
    def add_library(self):
        def lua_next(table, key=None):
            keys = list(table.data)
            i = 0 if key is None else keys.index(normal_key(key)) + 1
            return [lua_key(keys[i]), table.data[keys[i]]] if i < len(keys) else [None]

        def lua_pairs(table):
            if not isinstance(table, Table):
                raise LuaError("bad argument #1 to 'pairs' (table expected, got %s)" % type_name(table))
            keys = iter(list(table.data))

            def step(_state, _control):
                for key in keys:
                    if key in table.data:
                        return [lua_key(key), table.data[key]]
                return [None]
            return [step, table, None]

        def lua_ipairs(table):
            if not isinstance(table, Table):
                raise LuaError("bad argument #1 to 'ipairs' (table expected, got %s)" % type_name(table))
            return [lambda t, i: [i + 1, t.get(i + 1)] if t.get(i + 1) is not None else [None], table, 0]

        def lua_pcall(function, *args):
            try:
                return [True] + self.call(function, list(args))
            except LuaError as error:
                return [False, str(error)]

        def lua_error(value=None, _level=1):
            raise LuaError(value)

        def lua_assert(value=None, message="assertion failed!", *rest):
            if not truth(value):
                raise LuaError(message)
            return [value, message] + list(rest)

        def lua_setmetatable(table, meta):
            table.meta = meta
            return table

        def lua_select(n, *args):
            return len(args) if n == "#" else list(args[int(n) - 1:])

        def insert(table, *args):
            if len(args) == 1:
                table.set(table.length() + 1, args[0])
            else:
                position, value = args
                for i in range(table.length(), int(position) - 1, -1):
                    table.set(i + 1, table.get(i))
                table.set(position, value)

        def remove(table, position=None):
            n = table.length()
            position = n if position is None else int(position)
            value = table.get(position)
            for i in range(position, n):
                table.set(i, table.get(i + 1))
            table.set(n, None) if n else None
            return value

        def sort(table, before=None):
            import functools
            less = (lambda a, b: truth((self.call(before, [a, b]) or [None])[0])) if before else (lambda a, b: a < b)
            for i, value in enumerate(sorted(table.items_list(), key=functools.cmp_to_key(
                    lambda a, b: -1 if less(a, b) else 1 if less(b, a) else 0))):
                table.set(i + 1, value)

        def concat(table, separator="", first=1, last=None):
            last = table.length() if last is None else last
            return separator.join(to_text(table.get(i)) for i in range(int(first), int(last) + 1))

        import math
        import os.path
        import random
        import time
        self.globals.update({
            "print": lambda *a: print(*[to_text(v) for v in a]), "type": type_name, "tostring": to_text, "tonumber": to_number,
            "pairs": lua_pairs, "ipairs": lua_ipairs, "next": lua_next, "pcall": lua_pcall, "error": lua_error,
            "assert": lua_assert, "select": lua_select, "unpack": lambda t: t.items_list(),
            "setmetatable": lua_setmetatable, "getmetatable": lambda t: t.meta if isinstance(t, Table) else None,
            "rawget": lambda t, k: t.get(k), "rawset": lambda t, k, v: t.set(k, v),
            "table": Table({"insert": insert, "remove": remove, "sort": sort, "concat": concat,
                            "count": lambda t: len(t.data)}),
            "math": Table({"floor": lambda v: math.floor(v), "ceil": lambda v: math.ceil(v), "abs": abs, "max": max, "min": min,
                           "sqrt": math.sqrt, "huge": float("inf"), "pi": math.pi, "sin": math.sin, "cos": math.cos,
                           "random": lambda a=None, b=None: random.random() if a is None else random.randint(1 if b is None else a, a if b is None else b),
                           "randomseed": lambda v: random.seed(v)}),
            "os": Table({"time": lambda: int(time.time()), "clock": time.perf_counter, "date": lambda *a: time.ctime()}),
            "string": Table(string_library(self)),
        })
        self.globals["_G"] = GlobalTable(self.globals)


class GlobalTable:
    def __init__(self, data):
        self.data = data

    def lua_get(self, key):
        return self.data.get(key)

    def lua_set(self, key, value):
        self.data[key] = value


# -- string patterns, translated to Python's regular expressions
CLASSES = {"a": "A-Za-z", "d": "0-9", "l": "a-z", "u": "A-Z", "s": r"\s", "w": "A-Za-z0-9", "x": "0-9A-Fa-f",
           "p": re.escape("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"), "c": r"\x00-\x1f"}


def to_regex(pattern):
    out, i = [], 0
    if pattern.startswith("^"):
        out.append(r"\A")
        i = 1
    while i < len(pattern):
        char = pattern[i]
        if char in "()":
            out.append(char)
            i += 1
            continue
        if char == "$" and i == len(pattern) - 1:
            out.append(r"\Z")
            break
        if char == "%":
            code = pattern[i + 1]
            if code.lower() in CLASSES:
                item = "[%s%s]" % ("^" if code.isupper() else "", CLASSES[code.lower()])
            elif code.isalnum():
                raise LuaError("pattern item %%%s is not supported" % code)
            else:
                item = re.escape(code)
            i += 2
        elif char == "[":
            i += 1
            item = "["
            if pattern[i] == "^":
                item += "^"
                i += 1
            first = True
            while first or pattern[i] != "]":
                first = False
                if pattern[i] == "%":
                    code = pattern[i + 1]
                    item += CLASSES.get(code, re.escape(code))
                    i += 2
                else:
                    item += "-" if pattern[i] == "-" and pattern[i + 1] != "]" and item[-1] not in "[^" else re.escape(pattern[i])
                    i += 1
            item += "]"
            i += 1
        else:
            item = "." if char == "." else re.escape(char)
            i += 1
        if i < len(pattern) and pattern[i] in "*+-?":
            item += {"-": "*?"}.get(pattern[i], pattern[i])
            i += 1
        out.append(item)
    return re.compile("".join(out), re.S)


def captures(match):
    return list(match.groups()) if match.re.groups else [match.group()]


def string_library(lua):
    def position(text, i):
        i = int(i)
        return max(i - 1, 0) if i > 0 else max(len(text) + i, 0) if i < 0 else 0

    def find(text, pattern, start=1, plain=None):
        start = position(text, start)
        if truth(plain):
            at = text.find(pattern, start)
            return [at + 1, at + len(pattern)] if at >= 0 else [None]
        match = to_regex(pattern).search(text, start)
        return [match.start() + 1, match.end()] + (captures(match) if match.re.groups else []) if match else [None]

    def lua_match(text, pattern, start=1):
        match = to_regex(pattern).search(text, position(text, start))
        return captures(match) if match else [None]

    def gmatch(text, pattern):
        matches = to_regex(pattern).finditer(text)
        return lambda *_: next((captures(m) for m in matches), [None])

    def gsub(text, pattern, replacement, limit=0):
        def replace(match):
            values = captures(match)
            if isinstance(replacement, Table):
                value = replacement.get(values[0])
            elif callable(replacement):
                value = (lua.call(replacement, values) or [None])[0]
            else:
                value = re.sub(r"%(.)", lambda m: match.group() if m[1] == "0" else to_text(values[int(m[1]) - 1]) if m[1].isdigit() else m[1],
                               to_text(replacement))
            return to_text(value) if truth(value) else match.group()
        result, count = to_regex(pattern).subn(replace, text, int(limit))
        return [result, count]

    def lua_format(form, *args):
        values = iter(args)

        def one(match):
            if match[0] == "%%":
                return "%"
            value = next(values)
            if match[0][-1] == "s":
                return match[0] % to_text(value)
            if match[0][-1] == "q":
                return '"%s"' % value
            return match[0].replace("i", "d") % (int(value) if match[0][-1] in "dixXc" else float(value))
        return re.sub(r"%[-+ #0]*\d*(?:\.\d+)?[a-zA-Z%]", one, form)

    def sub(text, first, last=-1):
        n = len(text)
        first = first if first > 0 else max(n + first + 1, 1) if first < 0 else 1
        last = last if last >= 0 else n + last + 1
        return text[int(first) - 1:int(last)]

    return {"find": find, "match": lua_match, "gmatch": gmatch, "gsub": gsub, "format": lua_format, "sub": sub,
            "lower": lambda s: s.lower(), "upper": lambda s: s.upper(), "len": lambda s: len(s), "rep": lambda s, n: s * int(n),
            "reverse": lambda s: s[::-1], "byte": lambda s, i=1: ord(s[int(i) - 1]), "char": lambda *c: "".join(chr(int(v)) for v in c)}


def main():
    """Checks the syntax of the given scripts."""
    failed = 0
    for path in sys.argv[1:]:
        try:
            with open(path, encoding="utf-8-sig", errors="replace") as f:
                Parser(f.read(), path).chunk()
        except LuaError as error:
            failed += 1
            print(error)
    print("%d of %d scripts are fine" % (len(sys.argv) - 1 - failed, len(sys.argv) - 1))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
