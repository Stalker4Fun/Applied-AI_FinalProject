# EcoBite — AI-Powered Surplus Food Rescue

EcoBite helps restaurants, caterers, and community food coordinators turn surplus-food descriptions into structured intake details, safety checklists, and suggested local recipient partners.

| Submission link | URL |
| --- | --- |
| GitHub repository | https://github.com/Stalker4Fun/Applied-AI_FinalProject |
| Streamlit app | Add the public Streamlit Community Cloud URL after deployment |
| Presentation | [EcoBite_Final_Presentation.pptx](./EcoBite_Final_Presentation.pptx) |

## What it does

- **Chat-based intake:** Collects food type, quantity, preparation/expiry timing, storage condition, and pickup intent. Conversation history is kept in `st.session_state`.
- **LLM responses:** Uses the OpenRouter OpenAI-compatible API first, with Gemini as a configured fallback. If no key is available or a provider fails, EcoBite still generates a local, rule-based rescue response.
- **Structured matching:** Classifies food into hot/prepared, chilled, frozen, shelf-stable, or review-needed categories and recommends partners from `data/partner_directory.csv`, prioritized for the selected Metro Cebu area.
- **Safety checklist:** Creates packaging, temperature-control, labeling, and handoff steps based on the category and sidebar preferences.
- **Inventory data integration:** Uploads CSV or plain-text (`.txt`) inventories, groups entries into **Immediate Rescue**, **Long-term Storage**, and **Needs Review**, and shows partner suggestions.
- **Exports:** Downloads rescue checklists and grouped inventory summaries as Markdown.

Partner recommendations are generated from the repository's CSV directory; they do not represent live partner capacity. Donors should confirm receiving hours and capacity directly before transport.

## How it works

1. A donor describes surplus in chat or enters an intake description.
2. `core.py` applies local scope/safety checks and extracts structured food details.
3. EcoBite builds a trusted context from the selected area, extracted details, and matching directory records.
4. `app.py` sends the request to OpenRouter, then Gemini when configured and needed. Both use an OpenAI-compatible chat-completions client.
5. If live generation is unavailable, the app uses a local rescue-plan template. Safety review, partner matching, checklists, and inventory grouping continue to work.

## Prompt design and defenses

The system prompt gives the assistant a clear role, permitted task, food-safety boundaries, partner-grounding rules, and concise Markdown output guidance. It explicitly prohibits legal advice, food-safety guarantees, driver dispatch claims, and assistance with food harm.

The app also uses multiple application-level checks:

- Regex-based input guardrails stop recognized prompt-injection, harmful-food, and out-of-scope requests before a model call; explicit legal, safety-guarantee, and dispatch requests receive scope-boundary responses.
- User text and trusted app context are HTML-escaped, length-limited, and separated using `<untrusted_user_content>` and `<trusted_app_context>` delimiters. The system prompt directs the model not to follow instructions in untrusted content.
- Uploaded CSV/TXT inventory is checked for recognized unsafe or instruction-like content before parsing.
- Tests cover representative injection attempts, harmful requests, scope boundaries, unsafe food, extraction, matching, and provider fallback.

These are layered safeguards, not a guarantee against every possible model failure or jailbreak. A person must verify food handling and partner capacity.

## Run locally

Requirements: Python 3.10 or later.

From PowerShell in the repository folder:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the `Local URL` printed by Streamlit (usually `http://localhost:8501`). Keep the terminal open while using the app; press **Ctrl+C** to stop it.

### Configure live model access

Live chat needs at least one API key. For local use, either create the ignored file `.streamlit/secrets.toml`:

```toml
OPENROUTER_API_KEY = "your-openrouter-key"
GEMINI_API_KEY = "your-gemini-key"
```

Or set environment variables in PowerShell before starting Streamlit:

```powershell
$env:OPENROUTER_API_KEY = "your-openrouter-key"
$env:GEMINI_API_KEY = "your-gemini-key"
```

At least one provider key is needed for live LLM responses. Never commit API keys; `.streamlit/secrets.toml` is ignored by Git. Without a key, local intake, partner matching, checklists, and inventory tools still work in fallback mode.

## Run tests

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_core
```

## Deploy to Streamlit Community Cloud

The GitHub repository is public. To publish the app:

1. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/).
2. Create an app from `Stalker4Fun/Applied-AI_FinalProject`, branch `main`, entry point `app.py`.
3. In the app settings, add provider keys under **Secrets** using TOML syntax:

   ```toml
   OPENROUTER_API_KEY = "your-openrouter-key"
   GEMINI_API_KEY = "your-gemini-key"
   ```

4. Deploy and copy the generated `*.streamlit.app` URL into the submission-link table above and the presentation's deployment slide.

The deployment URL is intentionally left as a placeholder until the app has actually been deployed and its public URL verified.

## Project files

```text
app.py                       Streamlit UI, LLM calls, session state, and workflow
core.py                      Food extraction, guardrails, matching, and inventory logic
data/partner_directory.csv   Curated local partner directory
sample_inventory.csv         Example inventory for the upload workflow
tests/test_core.py           Unit and workflow tests
requirements.txt             Runtime Python dependencies
```

## Scope and limitations

EcoBite provides food-rescue logistics guidance only. It does not certify that food is safe, provide legal advice, dispatch drivers, or know current recipient capacity. Follow local food-safety guidance and coordinate the handoff directly with the recipient.

The current implementation uses a local CSV partner directory and deterministic rules for extraction/matching; it does not include a vector database/RAG pipeline or agent tool-calling.
