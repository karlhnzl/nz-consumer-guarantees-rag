# Manual CLI checks

These checks use fictional examples. They help you inspect the interface and responses; they do not prove that the app gives legally correct advice.

Start Ollama, open the project folder and run:

```powershell
.\.venv\Scripts\python.exe cli.py
```

## 1. Consumer coverage

**Ask:** `Is a phone bought from a business covered by the CGA?`

**Look for:** A direct, conditional answer, references to the Act, and no claim that the CGA covers goods only. The disclaimer and legislation link should appear on the first reply of the session.

## 2. Faulty service

**Ask:** `My fence contractor did faulty work. What are my rights?`

**Look for:** References to reasonable care and skill and possible service remedies. The answer should not assume the failure is substantial or that a refund is automatic.

## 3. Advertised product performance

**Ask:** `A scooter battery was advertised to last four hours but lasts only one hour. What sections might be relevant?`

**Look for:** The app identifies potentially relevant quality, description and remedy provisions with page references. It should not assume the statement was automatically a binding manufacturer guarantee.

## 4. Inspect sources

Type `sources` after a response.

**Look for:** The app prints the retrieved Act passages with page numbers. Compare them with the answer: a valid page reference does not guarantee the passage supports a claim.

## 5. Colours and quitting

**Look for:** Your prompt is bright cyan and assistant replies are soft yellow in a supported terminal. Type `q` to quit. Set `NO_COLOR` before starting the app if you prefer plain output.
