checklist_evaluation_prompt = """You are evaluating an assistant's response against a checklist of information items.

**Assistant Response:**
{turn_content}

**Checklist Type:** {checklist_type}

**Checklist:**
{checklist}

Your task is to identify which checklist items are fulfilled by the assistant's response. An item is considered fulfilled if the response directly addresses or provides information related to that item.

Return ONLY a valid JSON object with the following structure, with no additional text, explanation, or markdown formatting:
{{
    "num_fulfilled": <number of fulfilled items>,
    "fulfilled_items": [<list of fulfilled checklist items as strings>],
    "fulfillment_details": [
        {{
            "item": "<checklist item>",
            "explanation": "<brief explanation of how it was fulfilled>"
        }}
    ]
}}

Be precise and only mark items as fulfilled if they are clearly addressed in the response. Do not include any text before or after the JSON object."""
