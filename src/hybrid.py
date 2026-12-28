"""HYBRID (neuro-symbolic) pipeline:

    problem text --(LLM formalizer)--> IR --(validation)--> Z3 solver --(presentation)--> answer

Implemented hybrid pipeline with general formalization, validation and one retry.
Implementation stages:
    1. write FORMALIZER_PROMPT and get formalize() returning sensible IR for one simple problem;
    2. implement validate_ir();
    3. add ONE retry with feedback in solve();
    4. fix run_solver() so that "unique" and "multiple" can be told apart;
    5. present the solution using the baseline LLM presenter.

See docs/ir.md for the IR format.
"""
import ast
import json
import keyword
import re
from typing import Any, Optional

from pydantic import BaseModel, Field

import ir_solver
import llm
from answer import Answer


class HybridError(Exception):
    """Pipeline failure, not a proof of unsatisfiability."""

    def __init__(self, message: str, trace: Optional[dict] = None):
        super().__init__(message)
        self.trace = trace


class IRModel(BaseModel):
    """JSON schema the formalizer must follow. Keep it in sync with docs/ir.md."""
    variables: dict[str, Any]
    all_different: list[list[str]] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    objective: Optional[dict[str, str]] = None


# Compact IR description for the model. You may edit it, but keep it consistent with ir_solver.py.
IR_SPEC = """IR format (JSON):
{
  "variables": {"<name>": [lo, hi]  or  {"values": [v1, v2, ...]}},     integer variables and their domains
  "all_different": [["<name>", ...], ...],                                 groups whose values must all differ
  "constraints": ["<expression>", ...],                                    every expression must be true
  "objective": {"maximize": "<expression>"}  or  {"minimize": "<expression>"}   ONLY for optimisation problems
}
Expressions may use: integer numbers, variable names, + - * // %, == != < <= > >=, and, or, not, abs(), parentheses.
Inside arithmetic a comparison counts as 1 (true) or 0 (false), e.g. "(A == 1) + (B == 1) == 1".
Variable names must be identifiers: letters, digits and underscores only, no spaces."""

SYSTEM = "You translate logic puzzles into a formal constraint representation. You answer only with JSON."

# Generic few-shot examples, unrelated to the assigned problem set.
FORMALIZER_PROMPT = """Translate the puzzle into a constraint model, not an answer.
Return only a JSON object following this specification.

{ir_spec}

Rules:
- Use all entities and categories in the puzzle AND answer format. The answer format may
  supply names of entities not mentioned in individual clues.
- For a one-to-one ordering/grid, use one integer position variable per named attribute
  value, with a common range 1..N. Put all values of EACH category in a separate
  all_different group. Values from different categories may share a position.
- Same entity/position means equality; different means !=; earlier/left means <;
  immediately before means X + 1 == Y; adjacent means abs(X - Y) == 1.
  Strictly between means (X < Y and Y < Z) or (Z < Y and Y < X).
- For time slots use ordered integers (Monday=1, Tuesday=2, etc., where applicable).
  In scheduling, do not impose all_different unless every pair must differ.
- For each truth-teller/liar use 1 for truth-teller and 0 for liar. If X states S,
  encode X == (S); do not simply assert S.
- For selection use 0/1 variables; use sums for costs, counts and objectives.
  Encode exactly one as a sum equal to 1; at most as <=; at least as >=.
- Encode ordinary world knowledge only when required by the text; do not invent facts.
- Translate every clue, including implicit domain and distinctness rules. Do not add
  guessed assignments or choose a solution; let the solver detect contradictions.
- Use readable ASCII identifiers, replacing spaces with underscores. Use actual entity
  names rather than anonymous numbered variables whenever possible.
- Constraints are strings in the supported expression language, not prose, code,
  assignments, implications with arrows, or calls other than abs().
- Omit objective (or set it to null) unless the task explicitly optimizes something.
- Before returning, check that every name is declared and every clue is represented.

Example: Three parcels, Amber, Jade and Pearl, occupy different shelves 1..3.
Jade is immediately above Amber; Pearl is not on shelf 1.
IR:
{{"variables":{{"Amber":[1,3],"Jade":[1,3],"Pearl":[1,3]}},
 "all_different":[["Amber","Jade","Pearl"]],
 "constraints":["Amber + 1 == Jade","Pearl != 1"]}}

Example: Two lamps can be on (1) or off (0). At most one is on.
A sensor is true exactly when lamp L is on.
IR:
{{"variables":{{"L":[0,1],"R":[0,1],"Sensor":[0,1]}},
 "all_different":[],
 "constraints":["L + R <= 1","Sensor == (L == 1)"]}}

Puzzle:
{text}

Required answer format (use it to identify all entities):
{answer_format}
{feedback}
"""

def formalize(problem: dict, feedback: Optional[str] = None) -> dict:
    """Ask the model for an IR encoding of the problem. `feedback` = error messages from a previous attempt."""
    fb = f"\nYour previous encoding was rejected:\n{feedback}\nFix these problems.\n" if feedback else ""
    prompt = FORMALIZER_PROMPT.format(ir_spec=IR_SPEC, text=problem["text"], answer_format=problem.get("answer_format", ""), feedback=fb)
    parsed, raw = llm.ask_json(prompt, IRModel, system=SYSTEM)
    return parsed.model_dump(exclude_none=True)


def validate_ir(ir: dict) -> list:
    """Validate structure and compile every expression without solving."""
    errors = []
    if not isinstance(ir, dict):
        return ["IR must be a JSON object."]
    variables = ir.get("variables")
    if not isinstance(variables, dict) or not variables:
        return ["variables must be a non-empty object."]
    for name, domain in variables.items():
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) or keyword.iskeyword(name):
            errors.append(f"invalid variable name: {name!r}")
        if isinstance(domain, list):
            if len(domain) != 2 or any(type(v) is not int for v in domain):
                errors.append(f"{name}: domain must contain two integers [lo, hi]")
            elif domain[0] > domain[1]:
                errors.append(f"{name}: lower bound exceeds upper bound")
        elif isinstance(domain, dict):
            values = domain.get("values")
            if set(domain) != {"values"} or not isinstance(values, list) or not values or any(type(v) is not int for v in values):
                errors.append(f"{name}: explicit domain must be a non-empty integer values list")
        else:
            errors.append(f"{name}: unsupported domain format")

    groups = ir.get("all_different", [])
    if not isinstance(groups, list):
        errors.append("all_different must be a list of groups")
    else:
        for i, group in enumerate(groups):
            if not isinstance(group, list) or len(group) < 2 or any(not isinstance(v, str) for v in group):
                errors.append(f"all_different[{i}]: expected at least two variable names")
                continue
            if len(set(group)) != len(group):
                errors.append(f"all_different[{i}]: duplicate variable")
            for name in group:
                if name not in variables:
                    errors.append(f"all_different[{i}]: unknown variable {name}")

    constraints = ir.get("constraints", [])
    if not isinstance(constraints, list) or any(not isinstance(c, str) or not c.strip() for c in constraints):
        errors.append("constraints must be a list of non-empty expression strings")

    objective = ir.get("objective")
    if objective is not None:
        if (not isinstance(objective, dict) or len(objective) != 1
                or next(iter(objective), None) not in ("maximize", "minimize")
                or any(not isinstance(v, str) or not v.strip() for v in objective.values())):
            errors.append("objective must contain exactly one maximize/minimize expression")
    if errors:
        return errors

    # Build only the variable domains, then validate each expression separately
    # so the retry receives all syntax/unknown-name errors at once.
    try:
        _, _, conv = ir_solver.build({"variables": variables, "all_different": groups})
    except Exception as exc:
        return [f"IR build failed: {exc}"]

    expressions = [(f"constraints[{i}]", expr) for i, expr in enumerate(constraints)]
    if objective:
        expressions.extend((f"objective.{sense}", expr) for sense, expr in objective.items())
    for label, expr in expressions:
        try:
            tree = ast.parse(expr, mode="eval")
            # Reference converter ignores keyword arguments to abs; disallow them explicitly.
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and node.keywords:
                    raise ValueError("keyword arguments are not allowed")
                if isinstance(node, ast.Constant) and type(node.value) is not int:
                    raise ValueError("only integer constants are allowed")
            conv(tree)
        except Exception as exc:
            errors.append(f"{label}: {exc}")
    if not errors:
        try:
            ir_solver.build(ir)
        except Exception as exc:
            errors.append(f"IR build failed: {exc}")
    return errors


def run_solver(ir: dict) -> dict:
    """Two witnesses suffice to distinguish unique from multiple."""
    return ir_solver.solve(ir, limit=2)


PRESENT_PROMPT = """A puzzle has been solved by a constraint solver. Rewrite the solver's result in the required
answer format. Do NOT solve the puzzle again - only translate the solver's assignment.
Use exactly the requested output keys and values. Do not change any assigned value.
For a grid, invert the entity-to-position assignment to produce rows by position;
for categorical integer codes, translate back to the requested text labels.

Puzzle:
{text}

Encoding used by the solver:
{ir}

Solver assignment (variable -> value):
{assignment}

{answer_format}"""


def present(problem: dict, ir: dict, result: dict) -> dict:
    """Turn the solver result into the required answer format.

    Provided baseline: the model translates the assignment. This is a weak point - the model can
    introduce errors AFTER the solver. Status and objective are always taken from the solver, never
    from the model. Extension: write deterministic code for problem types where the mapping is obvious.
    """
    status = result["status"]
    if status == "none":
        return Answer(status="none").model_dump()
    prompt = PRESENT_PROMPT.format(text=problem["text"], ir=json.dumps(ir, ensure_ascii=False),
                                   assignment=json.dumps(result["solutions"][0], ensure_ascii=False),
                                   answer_format=problem["answer_format"])
    parsed, raw = llm.ask_json(prompt, Answer)
    return Answer(status=status, solution=parsed.solution, objective=result.get("objective")).model_dump()


def solve(problem: dict) -> dict:
    """Formalize, validate, retry once if needed, solve and present."""
    trace = {"attempts": []}
    feedback = None
    for _ in range(2):
        try:
            ir = formalize(problem, feedback)
            errors = validate_ir(ir)
            trace["attempts"].append({"ir": ir, "errors": errors})
        except llm.LLMError as exc:
            ir = None
            errors = [str(exc)]
            trace["attempts"].append({"ir": None, "errors": errors,
                                      "raw_model_output": exc.raw})
        if not errors:
            break
        feedback = "\n".join(errors)
    else:
        raise HybridError("invalid IR after two attempts: " + "; ".join(errors), trace)

    try:
        result = run_solver(ir)
    except Exception as exc:
        raise HybridError(f"solver rejected the IR: {exc}", trace) from exc

    trace["solver"] = {"status": result["status"],
                       "n_solutions": len(result["solutions"]),
                       "objective": result.get("objective"),
                       "first_solution": result["solutions"][0] if result["solutions"] else None}
    try:
        answer = present(problem, ir, result)
    except llm.LLMError as exc:
        trace["presentation_error"] = {"message": str(exc), "raw_model_output": exc.raw}
        raise HybridError(f"presentation failed: {exc}", trace) from exc
    return {"answer": answer, "trace": trace}
