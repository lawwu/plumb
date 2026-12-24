"""dscern's Python session: one JSON request per line in, one JSON reply per line out.

    {"id": 1, "op": "run", "code": "x = 1"}
    {"id": 2, "op": "table", "name": "df", "offset": 0, "limit": 15}

Every reply has the request's id. Variables stay between requests, as in a console. Only the
standard library is imported here, so any project's Python can run it (3.9 or later).
"""

from __future__ import annotations

import ast
import base64
import contextlib
import io
import json
import linecache
import os
import signal
import sys
import traceback
import types
import warnings

MAX_OUTPUT = 20_000  # characters kept of what one run prints
MAX_COLUMNS = 40
MAX_CELL = 24
MAX_VARIABLES = 200
MAX_PNG = 1_400_000  # bytes; the app draws at most 2 MiB of pictures
HIDDEN = (types.ModuleType, types.FunctionType, types.BuiltinFunctionType, type)


def clean(text: str) -> str:
    """Without the control characters the app refuses to draw."""
    text = text.expandtabs(4).replace("\r\n", "\n").replace("\r", "\n")
    return "".join(c if c == "\n" or c.isprintable() else "\N{REPLACEMENT CHARACTER}" for c in text)


def shorten(text: str, width: int) -> str:
    text = clean(" ".join(text.split()))
    return text if len(text) <= width else text[: width - 1] + "…"


def trim(text: str) -> str:
    """Both ends of a long output: the start says what ran, the end has the error."""
    text = clean(text)
    if len(text) <= MAX_OUTPUT:
        return text
    half = MAX_OUTPUT // 2
    return f"{text[:half]}\n… {len(text) - 2 * half:,} characters left out …\n{text[-half:]}"


def is_table(value) -> bool:
    return type(value).__name__ == "DataFrame" and hasattr(value, "iloc")


def cell(value) -> str:
    return f"{value:.6g}" if isinstance(value, float) else shorten(str(value), MAX_CELL)


def describe(value) -> str:
    """One line on a variable, without a repr that could be slow or huge."""
    if is_table(value):
        rows, columns = value.shape
        return f"{rows:,} rows × {columns:,} columns"
    shape = getattr(value, "shape", None)
    if isinstance(shape, tuple):
        return f"shape {shape}"
    if isinstance(value, (bool, int, float, complex, type(None))):
        return shorten(repr(value), 60)
    if isinstance(value, (str, bytes)):
        return shorten(repr(value[:80]), 60)
    if isinstance(value, (list, tuple, dict, set, frozenset)):
        return f"{len(value):,} items"
    return ""


class Session:
    def __init__(self) -> None:
        self.space: dict = {"__name__": "__main__", "__builtins__": __builtins__}
        self.runs = 0

    # requests

    def run(self, code: str) -> dict:
        self.runs += 1
        name = f"<run {self.runs}>"
        # so that a traceback can quote the line
        linecache.cache[name] = (len(code), None, code.splitlines(True), name)
        out, error = io.StringIO(), None
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            try:
                tree = ast.parse(code, name)
                last = tree.body[-1] if tree.body else None
                if isinstance(last, ast.Expr):
                    tree.body.pop()
                # running the code it is given is what this file is for
                exec(compile(tree, name, "exec"), self.space)  # noqa: S102
                if isinstance(last, ast.Expr):
                    value = eval(compile(ast.Expression(last.value), name, "eval"), self.space)
                    if value is not None:
                        self.space["_"] = value
                        print(repr(value))
            except KeyboardInterrupt:
                error = "Stopped."
            except SystemExit as e:
                error = f"The code called exit({e.code!r}). The session is still running."
            except BaseException as e:
                own_frame = e.__traceback__
                error = "".join(traceback.format_exception(type(e), e,
                                                           own_frame and own_frame.tb_next))
            plots, plot_error = self.plots()
        notes = [n for n in (error, plot_error) if n]
        return {"output": trim(out.getvalue()), "error": trim("\n".join(notes)) or None,
                "plots": plots, "variables": self.variables()}

    def variables(self) -> list[dict]:
        found = []
        for name, value in self.space.items():
            if name.startswith("_") or isinstance(value, HIDDEN):
                continue
            try:
                detail = describe(value)
            except Exception:  # an object whose own properties fail
                detail = ""
            found.append({"name": name, "type": type(value).__name__, "detail": detail,
                          "isTable": is_table(value)})
        return found[-MAX_VARIABLES:]

    def table(self, name: str, offset: int = 0, limit: int = 15) -> dict:
        df = self.space.get(name)
        if df is None or not is_table(df):
            return {"error": f"{name} is not a table any more."}
        rows, columns = df.shape
        offset = max(0, min(offset, max(0, rows - 1)))
        page = df.iloc[offset: offset + limit, :MAX_COLUMNS]
        return {
            "name": name, "rows": rows, "columns": columns, "offset": offset,
            "head": [{"name": shorten(str(c), MAX_CELL), "type": str(page.dtypes.iloc[i]),
                      "missing": int(df.iloc[:, i].isna().sum())}
                     for i, c in enumerate(page.columns)],
            "body": [[cell(page.iat[r, c]) for c in range(page.shape[1])]
                     for r in range(page.shape[0])],
        }

    # plots

    def plots(self) -> tuple[list[dict], str | None]:
        """Every open matplotlib figure as a PNG; each is closed once taken."""
        plt = sys.modules.get("matplotlib.pyplot")
        if plt is None:
            return [], None
        taken, error = [], None
        for number in plt.get_fignums():
            fig = plt.figure(number)
            try:
                axes = fig.get_axes()
                title = fig.get_label() or next((a.get_title() for a in axes if a.get_title()), "")
                for dpi in (130, 80, 40):
                    png = io.BytesIO()
                    fig.savefig(png, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
                    if png.tell() <= MAX_PNG:
                        break
                else:
                    raise ValueError("the picture is too large to show")
                data = png.getvalue()
                taken.append({"title": shorten(title, 80) or f"Plot {number}",
                              "png": base64.b64encode(data).decode(),
                              "width": int.from_bytes(data[16:20], "big"),
                              "height": int.from_bytes(data[20:24], "big")})
            except Exception as e:
                error = f"A plot could not be drawn: {e}"
            finally:
                plt.close(fig)
        return taken, error


def main() -> None:
    # Keep the pipe for replies only: what user code or a subprocess writes to file
    # descriptor 1 goes to stderr, and nothing but this loop can read the requests.
    requests = os.fdopen(os.dup(0), encoding="utf-8")
    replies = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
    os.dup2(2, 1)
    os.environ["MPLBACKEND"] = "Agg"
    warnings.filterwarnings("ignore", message=".*non-interactive.*")
    sys.path.insert(0, os.getcwd())

    session = Session()
    while True:
        signal.signal(signal.SIGINT, signal.SIG_IGN)  # a late Stop must not end the session
        line = requests.readline()
        if not line:
            return
        request = json.loads(line)
        operation = getattr(session, {"run": "run", "table": "table"}[request.pop("op")])
        number = request.pop("id")
        try:
            signal.signal(signal.SIGINT, signal.default_int_handler)
            reply = operation(**request)
            signal.signal(signal.SIGINT, signal.SIG_IGN)
        except KeyboardInterrupt:
            reply = {"error": "Stopped."}
        except Exception as e:
            reply = {"error": f"{type(e).__name__}: {e}"}
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        replies.write(json.dumps({"id": number, **reply}) + "\n")
        replies.flush()


if __name__ == "__main__":
    main()
