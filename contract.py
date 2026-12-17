
import json


# One contract definition for both prompt generation and validation
CONTRACT = {
    "reasoning": {
        "type": "string",
        "description": "One sentence explaining the issue and urgency"
    },
    "customer_name": {
        "type": ["string", "null"]
    },
    "product": {
        "type": ["string", "null"]
    },
    "issue_type": {
        "type": "string",
        "allowed": ["billing", "technical", "cancellation", "other"]
    },
    "urgency": {
        "type": "string",
        "allowed": ["urgent", "normal", "low"]
    },
    "refund_requested": {
        "type": "boolean"
    },
    "amount_inr": {
        "type": ["number", "null"]
    }
}


def clean_for_prompt(text):
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):

    contract_text = json.dumps(
        CONTRACT,
        indent=2
    )

    prompt = (
        "Extract the customer information.\n"
        "Write only valid JSON following this contract.\n"
        "CONTRACT:\n"
        + contract_text
        + "\n"
    )

    if feedback:
        prompt += feedback.strip() + "\n"

    prompt += "MESSAGE: " + clean_for_prompt(text)

    return prompt


def parse(raw):

    try:
        result = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError("parse: response is not valid JSON") from exc

    if not isinstance(result, dict):
        raise ValueError("parse: response must be a JSON object")

    return result


def check(result):

    problems = []

    for key, rule in CONTRACT.items():

        if key not in result:
            problems.append(f"Missing key: {key}")
            continue

        value = result[key]
        expected = rule["type"]

        if expected == "string":

            if not isinstance(value, str):
                problems.append(f"{key} must be a string")

        elif expected == "boolean":

            if not isinstance(value, bool):
                problems.append(f"{key} must be a boolean")

        elif expected == "number":

            if isinstance(value, bool) or not isinstance(value, (int, float)):
                problems.append(f"{key} must be a number")

        elif expected == ["string", "null"]:

            if value is not None and not isinstance(value, str):
                problems.append(f"{key} must be a string or null")

        elif expected == ["number", "null"]:

            if value is not None:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    problems.append(f"{key} must be a number or null")

        if "allowed" in rule and value not in rule["allowed"]:
            problems.append(
                f"{key} must be one of {rule['allowed']}"
            )

    return problems
