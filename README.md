# Zero-shot support ticket classification

Task 9 compares three system prompts on the same 10 synthetic tickets. Each request contains one ticket and one system prompt. Reference labels are used solely for scoring.

| Prompt | Change |
| --- | --- |
| `prompts/v1.txt` | Role, task, tone, constraints, and JSON output format |
| `prompts/v2.txt` | Removes the output format from v1 |
| `prompts/v3.txt` | Removes the constraints from v2 |

## Run in VS Code

Open this folder and use **Python: Select Interpreter** to select an installed Python interpreter. Run these commands in the integrated terminal:

```powershell
python -m pip install -r requirements.txt
python Task9.py
```

On Windows, if `python` opens the Microsoft Store, use the installed interpreter's full executable path in PowerShell with the call operator `&`.

The first run downloads the pinned Qwen2.5-0.5B-Instruct model from Hugging Face. The model runs on CPU and requires no API key. The script holds the model, greedy decoding settings, inputs, and extraction rules fixed across all three versions.

## Results

The script prints accuracy and saves [the summary](task9-summary.txt) and [all 30 predictions](task9-results.csv), including the raw replies. A prediction is correct only if both category and priority match. Missing or ambiguous labels count as incorrect. JSON compliance is recorded separately from accuracy.
