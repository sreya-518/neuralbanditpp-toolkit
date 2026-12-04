import re
import json
import string
import math
import subprocess
import sys
import tempfile


def extract_math_answer(response):
  """
  Extract the final numerical answer from an LLM response.
  """

  response = response.replace(",", "")

  # Look for LaTeX boxed answers
  boxed = re.findall(
    r"\\boxed\{([^{}]+)\}", response
  )

  if boxed:
    response = boxed[-1]

  # Look for GSM8K-style final answers
  elif "####" in response:
    response = response.split("####")[-1]

  # Extract the last number
  numbers = re.findall(
    r"-?\d+(?:\.\d+)?", response
  )

  if not numbers:
    return None

  return float(numbers[-1])


def math_reward(response, reference):
  """
  Return 1 if the numerical answer is correct.
  Otherwise return 0.
  """

  predicted = extract_math_answer(response)
  expected = float(reference["answer"])

  if predicted is None:
    return 0

  return int(
    math.isclose(
      predicted,
      expected,
      rel_tol=0,
      abs_tol=1e-6
    )
  )


def normalize_answer(text):
  """
  Normalize factual answers before comparison.
  """

  text = text.lower()

  text = "".join(
    c for c in text
    if c not in string.punctuation
  )

  text = re.sub(r"\b(a|an|the)\b", " ", text)

  return " ".join(text.split())


def qa_reward(response, reference):
  """
  Return 1 if the response matches an accepted answer.
  """

  predicted = normalize_answer(response)

  accepted_answers = (
    [reference["value"]]
    + reference["aliases"]
    + reference["normalized_aliases"]
  )

  accepted_answers = {
    normalize_answer(answer)
    for answer in accepted_answers
  }

  return int(predicted in accepted_answers)


CODE_HEADER = (
  "from typing import *\n"
  "import math, re, string, itertools, collections, heapq, functools\n\n"
)


def extract_code(response):
  """
  Pull the Python code out of a response.
  Prefers a ``` code block that defines a function.
  """

  blocks = re.findall(
    r"```[ \t]*(?:python|py)?[ \t]*\n(.*?)```", response, re.DOTALL
  )

  for block in blocks:
    if "def " in block:
      return block

  if blocks:
    return blocks[0]

  # Code block cut off by the token limit (no closing ```)
  unclosed = re.search(
    r"```[ \t]*(?:python|py)?[ \t]*\n(.*)", response, re.DOTALL
  )

  if unclosed:
    return unclosed.group(1)

  return response


def coding_reward(response, reference, prompt=None, timeout=10):
  """
  Return 1 if the generated code passes every unit test.
  Otherwise return 0 (wrong answer, crash, or time-out).

  The code runs in a separate Python process. For HumanEval,
  the original prompt is placed first so helper functions and
  imports it defines are available.
  """

  tests = reference["tests"]
  code = extract_code(response)

  if prompt is not None and "def check(candidate)" in tests:
    code = prompt + "\n" + code

  program = CODE_HEADER + code + "\n\n" + tests

  with tempfile.TemporaryDirectory() as folder:
    try:
      result = subprocess.run(
        [sys.executable, "-c", program],
        cwd=folder,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=timeout
      )
    except subprocess.TimeoutExpired:
      return 0

  return int(result.returncode == 0)


def compute_reward(domain, response, reference, prompt=None):
  """
  Main reward function for all three domains.
  `prompt` is only used for coding (HumanEval).
  """

  if isinstance(reference, str):
    reference = json.loads(reference)

  if domain == "math":
    return math_reward(response, reference)

  elif domain == "qa":
    return qa_reward(response, reference)

  elif domain == "coding":
    return coding_reward(response, reference, prompt)

  else:
    raise ValueError(f"Unknown domain: {domain}")


if __name__ == "__main__":

  # Correct math answer
  print(compute_reward(
    "math",
    r"The final answer is \boxed{96}",
    {"answer": "96"}
  ))

  # Incorrect math answer
  print(compute_reward(
    "math",
    "The answer is 100.",
    {"answer": "96"}
  ))

  # Correct factual answer
  print(compute_reward(
    "qa",
    "Canberra.",
    {
      "value": "Canberra",
      "aliases": ["Canberra"],
      "normalized_aliases": ["canberra"]
    }
  ))

  # Incorrect factual answer
  print(compute_reward(
    "qa",
    "Sydney.",
    {
      "value": "Canberra",
      "aliases": ["Canberra"],
      "normalized_aliases": ["canberra"]
    }
  ))
