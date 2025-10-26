# GPT Config Studio — French Tutor

A one-file Streamlit app to **edit, preview, test, and compare** your Custom GPT configuration (e.g., your French Tutor GPT) **before** deploying changes.

## Features
- ✅ Edit the **8 configuration areas** (Name, Description, Instructions, Starters, Knowledge, Model, Capabilities, Actions)
- ✅ Validate inputs, export a clean **updated_config.json**
- ✅ **Preview** the intro, starters, capabilities, and sample response
- ✅ **Interactive test** chat (injects top matching knowledge snippets)
- ✅ **Compare** current vs updated (side-by-side + unified diff)

> Note: There is currently **no public OpenAI API** to overwrite Custom GPTs in the ChatGPT UI. This studio lets you stage changes, test them, and then copy/paste into the GPT Builder. You can also adapt the JSON to the Assistants API if desired.

---

## 1) Run locally

```bash
conda create -n gpt_studio python=3.11 -y
conda activate gpt_studio

pip install -r requirements.txt

# Set key (or paste it in the sidebar field at runtime)
# PowerShell (Windows):
$env:OPENAI_API_KEY="sk-..."
# macOS/Linux:
export OPENAI_API_KEY="sk-..."

streamlit run gpt_config_studio.py
```

Open: http://localhost:8501

---

## 2) Deploy on Streamlit Community Cloud (free)

1. Push this folder to a public GitHub repo, e.g. `my_gpt_config_studio`
2. Go to https://share.streamlit.io → **New app**
3. Select your repo/branch → `gpt_config_studio.py` → **Deploy**
4. In the app settings → **Secrets**, add:
```
OPENAI_API_KEY="sk-..."
```

Share the resulting URL with your friend. They can also paste their own key into the sidebar.

---

## 3) Using the App

- **(Optional) Load current config**: upload your existing JSON in the sidebar
- **Configure** all 8 sections
- **Preview**: intro, starters, capabilities, knowledge snippets, sample output
- **Test**: send prompts and check instruction-following
- **Compare**: side-by-side JSON + unified diff
- **Export**: download `updated_config.json`

---

## 4) Repository structure

```
.
├─ gpt_config_studio.py      # The Streamlit app
├─ requirements.txt          # Python deps
├─ .gitignore
└─ .streamlit/
   └─ config.toml
```

---

## License
MIT (or choose your own)
